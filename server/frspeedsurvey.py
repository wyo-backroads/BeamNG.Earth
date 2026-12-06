"""Corroborate surveyed French B14 signs against the current directed road data."""

from functools import lru_cache
import gzip
import hashlib
import io
from pathlib import Path

import numpy as np

import dnp
import exitsigns
import geotiles


DATA = Path(__file__).with_name('data') / 'fr_speed_survey.npy.gz'
SCALE = 10_000
ROW = np.dtype([('lat', '<i4'), ('lon', '<i4'), ('speed', '<i2')])
HALO_M = 96.
SIGN_GAP_M = 70.
# Estimated source points are rounded to four decimals, with up to about 7 m
# error from rounding alone. Direction must come from a unique one-way road.
MIN_MATCH_MARGIN_M = 8.
SIDE_REACH_M = 18.
ROAD_CLASSES = frozenset(('motorway', 'trunk', 'primary', 'secondary', 'tertiary', 'unclassified', 'residential'))
# DSR reports both 110 RAPPEL faces at the northbound Millau bridgehead.
# The photograph identifies one outside shoulder and one median face.
# https://images.trvl-media.com/place/6160043/20347f7e-0428-40b7-aab4-10485f048d1c.jpg
REVIEWED_MEDIAN_REPEATS = frozenset(((440685, 30248, -110), (440685, 30249, -110)))


@lru_cache(maxsize=1)
def _load():
    try:
        data = DATA.read_bytes()
        rows = np.load(io.BytesIO(gzip.decompress(data)), allow_pickle=False)
        if rows.ndim != 1 or rows.dtype != ROW or np.any(rows['lat'][1:] < rows['lat'][:-1]):
            raise ValueError('Invalid survey index')
        return 'fr-speed-survey-2:' + hashlib.sha256(data).hexdigest()[:16], rows
    except (OSError, ValueError, EOFError):
        return None, np.zeros(0, dtype=ROW)


def version():
    return _load()[0]


def halo(box):
    return tuple(np.asarray(box) + [-HALO_M, -HALO_M, HALO_M, HALO_M])


def records(frame, box):
    """One coarse latitude lookup per local tile, then filter by longitude."""
    empty = np.zeros(0, dtype=ROW)
    x0, y0, x1, y1 = halo(box)
    la, lo, _ = frame.enu_to_geodetic(np.array([x0, x1, x0, x1]), np.array([y0, y0, y1, y1]), 0.)
    south, north, west, east = min(la), max(la), min(lo), max(lo)
    if north < 41.2 or south > 51.25 or east < -5.4 or west > 9.7:
        return empty
    _, rows = _load()
    if not len(rows):
        return empty
    a = rows['lat'].searchsorted(south*SCALE, side='left')
    b = rows['lat'].searchsorted(north*SCALE, side='right')
    nearby = rows[a:b]
    return nearby[(nearby['lon'] >= west*SCALE) & (nearby['lon'] <= east*SCALE)]


def _match(pavements, point):
    # Each surviving source path must be distinct from every other plausible
    # road in survey uncertainty. A two-way road is a valid competitor.
    nearest = {}
    for index in exitsigns._near_rows(pavements, point, SIDE_REACH_M):
        pavement = pavements[index]
        near = exitsigns._nearest(point, [pavement])
        if near is None:
            continue
        distance, fid, spec = near[:3]
        if spec.cls not in ROAD_CLASSES or spec.kind != 'paved' or distance > pavement[3]/2 + SIDE_REACH_M:
            continue
        if fid not in nearest or distance < nearest[fid][0]:
            nearest[fid] = (distance, near, pavement[3])
    ordered = sorted(nearest.values(), key=lambda row: (row[0], row[1][1]))
    if not ordered:
        return None
    distance, near, width = ordered[0]
    if len(ordered) > 1 and ordered[1][0] < distance + MIN_MATCH_MARGIN_M:
        return None
    _, _, spec, *_ = near
    if not spec.oneway or not spec.dir or spec.link or distance > width/2 + 9.:
        return None
    return distance, near[1], near, near[7] * spec.dir, width


def _same_approach(point, travel, other, direction, distance):
    q = np.asarray(other) - point
    return (dnp.dot(direction, travel) > .89 and dnp.dot(q, q) < distance*distance
            and abs(q[0]*travel[1] - q[1]*travel[0]) < 6.)


def _verified_speed(frame, feats, road_id, station, travel, value, repeat):
    from frrappel import _live_limit

    # A normal sign can introduce its limit. Check the downstream road too,
    # whereas RAPPEL requires the established limit around the sign itself.
    if repeat:
        return _live_limit(frame, feats, road_id, station, value)
    return any(_live_limit(frame, feats, road_id, station + ahead*travel, value) for ahead in (0., 24.))


def placements(frame, box, context, elev, decks, source, native, other, rows):
    """Land one survey face on a clear shoulder for each verified station."""
    import euguardrails
    import frmotorway_layout
    import frregulatory
    import frsignshoulder

    if source is None or 'max_speed_kmh' not in source.rules or not len(rows):
        return []
    ll = np.column_stack((rows['lon'], rows['lat'])) / SCALE
    points = exitsigns._xy(frame, ll)
    pavements = context.pavements(frame, ll, False)
    outlines = exitsigns._outlines(pavements)
    candidates = []
    for (x, y), point, (lat, lon, signed) in zip(ll, points, rows):
        match = _match(pavements, point)
        if match is None:
            continue
        distance, road_id, near, travel, road_width = match
        station = near[6]
        kmh = abs(int(signed))
        repeat = signed < 0
        if (exitsigns._on_deck(station, decks, 3.)
                or not _verified_speed(frame, source, road_id, station, travel, kmh, repeat)):
            continue
        if any(_same_approach(station, travel, row[6:8], row[2:4], SIGN_GAP_M) for row in native):
            continue
        if any(_same_approach(station, travel, row['road_point'], row['travel'], SIGN_GAP_M) for row in other):
            continue
        right = np.array([travel[1], -travel[0]])
        edge = frmotorway_layout.lane_edge(near, road_width, right)
        width = frregulatory.WIDTH if repeat else frregulatory.DIAMETER
        radius = width/2 + .32
        mapped_offset = dnp.dot(point - station, right)
        # A post on the far side can be the opposite carriageway's sign.
        # Use the right verge of the direction verified by the road mapping.
        if mapped_offset < -MIN_MATCH_MARGIN_M:
            continue
        offset = max(1.35, min(3., float(mapped_offset) - edge))
        for verge in (offset, 2.5, 3.8):
            centre = station + right * (edge + verge + radius)
            if (not exitsigns._clear(centre, radius, outlines) or exitsigns._on_deck(centre, decks, radius+.5)
                    or euguardrails.country_at(frame, centre) != 'FR'):
                continue
            support = frsignshoulder.supports(frame, elev, station, centre, travel, width, (0.,),
                                              clearance=1.52, road_clearance=1.52)
            if support is None:
                continue
            datum, _, bottom = support
            height = frregulatory.HEIGHT if repeat else frregulatory.DIAMETER
            sign = dict(kind='rappel' if repeat else 'speed', centre=[*centre, datum], travel=travel, bottom=bottom,
                        width=width, height=height, kmh=kmh, road_point=station, road_id=road_id,
                        source='DSR VMA 2025-11')
            if ((lat, lon, signed) in REVIEWED_MEDIAN_REPEATS and near[2].cls == 'motorway'
                    and travel[1] > .90):
                sign['reviewed_median'] = True
            candidates.append((not repeat, round(distance, 2), x, y, sign))
            break
    selected = []
    for _, _, _, _, sign in sorted(candidates, key=lambda record: record[:4]):
        if not any(_same_approach(sign['road_point'], sign['travel'], other['road_point'], other['travel'], SIGN_GAP_M)
                   for other in selected):
            selected.append(sign)
    return [s for s in selected if geotiles.box_owns(box, *s['centre'][:2])]
