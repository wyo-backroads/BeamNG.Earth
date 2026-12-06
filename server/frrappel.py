"""French RAPPEL plates on verified motorway, rural and town corridors."""
from functools import lru_cache
from collections import defaultdict
from itertools import chain
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

import dnp
import exitsigns
import frdistanceboards
import signlayout


DATA = Path(__file__).with_name('data') / 'fr_rappel.json.gz'
CADENCE_M = 2000
HALO_M = 64.
SHOULDER_STEPS = (0., -23., 23.)
VERGES_M = (1.5, 2., 2.6, 3.4, 4.4)
LOCAL_CLASSES = {3: 'tertiary', 4: 'secondary', 5: 'primary', 6: 'trunk'}
LOCAL_STABLE_M = 55.
URBAN_CADENCE_M = 450.
URBAN_SIGN_GAP_M = 145.
URBAN_STABLE_M = 18.
URBAN_CLASSES = {rank: LOCAL_CLASSES[rank] for rank in (3, 4, 5)}


@lru_cache(maxsize=1)
def _load():
    try:
        raw = DATA.read_bytes()
        payload = json.loads(gzip.decompress(raw))
        if payload['format'] == 1 and payload['cadence_m'] == CADENCE_M and payload['stations']:
            covered = defaultdict(set)
            for limit, way in payload['coverage']:
                covered[limit].add(way)
            for row in payload['stations']:
                covered[row['kmh']].update(row['main_ids'])
            return ('fr-rappel3:' + hashlib.sha256(raw).hexdigest()[:16], frdistanceboards.Index(payload['stations']),
                    dict(covered))
    except (OSError, ValueError, TypeError, KeyError, EOFError):
        pass
    return None, frdistanceboards.Index(()), {}


def version():
    return _load()[0]


def records(frame, box):
    x0, y0, x1, y1 = box
    h = HALO_M
    lat, lon, _ = frame.enu_to_geodetic(np.array([x0-h, x0-h, x1+h, x1+h]),
                                        np.array([y0-h, y1+h, y0-h, y1+h]), 0.)
    return _load()[1].query(float(lon.min()), float(lat.min()), float(lon.max()), float(lat.max()))


def _live_limit(frame, feats, fid, point, kmh, stable_m=0., *, town=False):
    """Require explicit matching live data at the station, with no nearby speed break on its road piece."""
    if feats is None:
        return False
    speed = feats.rules.get('max_speed_kmh')
    if speed is None:
        return False
    raw_id = fid.split(':', 2)[-1] if fid.startswith('osm:w') else fid
    hits = np.flatnonzero(feats.ids == raw_id)
    if len(hits) != 1:
        return False
    i = int(hits[0])
    if town:
        import roads

        if roads.is_ring(feats, i) or roads.ring_radius(feats, i) is not None:
            return False
    parts = feats.parts(i)
    if not parts or not parts[0] or len(parts[0][0]) < 2:
        return False
    line = exitsigns._xy(frame, np.asarray(parts[0][0])[:, :2])
    near = exitsigns._nearest(point, [(fid, None, line, 0.)])
    lengths = dnp.norm(np.diff(line, axis=0), axis=1)
    total = float(lengths.sum())
    if near is None or near[0] > 4. or total < 1.:
        return False
    k, t = near[4:6]
    station = float(lengths[:k].sum()+t*lengths[k])
    if stable_m and min(station, total-station) < stable_m:
        return False
    window = max(12., stable_m)
    lo, hi = max(0., station-window)/total, min(total, station+window)/total
    intervals = []
    for r in speed.rows(i):
        a, b = float(speed.start[r]), float(speed.end[r])
        if b <= lo or a >= hi:
            continue
        if not np.isfinite(speed.value[r]) or abs(speed.value[r]-kmh) > .20:
            return False
        intervals.append((a, b))
    cursor = lo
    for a, b in sorted(intervals):
        if a > cursor+1.e-6:
            return False
        cursor = max(cursor, b)
    return cursor >= hi-1.e-6


def _near_initial(nearby, at, travel):
    for sign in nearby:
        if len(sign) <= 9 or sign[9] == 3 or dnp.dot(sign[2:4], travel) < .85:
            continue
        along = sign[6:8]-at
        if dnp.dot(along, along) < 115.*115. and abs(along[0]*travel[1]-along[1]*travel[0]) < 12.:
            return True
    return False


def _place(frame, row, context, elev, decks, source_roads, native_signs, left_hand):
    import frmotorway_layout
    import frregulatory
    import frsignshoulder

    approach = exitsigns._xy(frame, row['approach'])
    q, = exitsigns._xy(frame, [row['point']])
    near = exitsigns._nearest(q, [('', None, approach, 0.)])
    if near is None:
        return None
    pavements = context.pavements(frame, row['approach'], left_hand)
    outlines = exitsigns._outlines(pavements)
    for metres in SHOULDER_STEPS:
        station = q + near[7]*metres
        trace = exitsigns._nearest(station, [('', None, approach, 0.)]) if metres else near
        if trace is None or trace[0] > 4.:
            continue
        found = frdistanceboards._match(pavements, row, trace[6], approach, trace)
        if found is None:
            continue
        _, fid, matched, travel, road_width = found
        at = matched[6]
        if (row['class'] != 'motorway' and not frmotorway_layout.divided_expressway(
                pavements, found, mapped=row['class'] in exitsigns.EXPRESSWAY_CLASSES)):
            continue
        if (exitsigns._on_deck(at, decks, 3.) or _near_initial(native_signs, at, travel)
                or not _live_limit(frame, source_roads, fid, at, row['kmh'])):
            continue
        right = np.array([travel[1], -travel[0]])
        edge = frmotorway_layout.lane_edge(matched, road_width, right)
        side = -1. if left_hand else 1.
        width = frregulatory.WIDTH
        radius = width/2+.32
        for verge in VERGES_M:
            centre = at + side*right*(edge+radius+verge)
            if not exitsigns._clear(centre, radius, outlines) or exitsigns._on_deck(centre, decks, radius+.5):
                continue
            support = frsignshoulder.supports(frame, elev, at, centre, travel, width, (0.,),
                                              clearance=1.52, road_clearance=1.52)
            if support is not None:
                datum, _, bottom = support
                return dict(kind='rappel', centre=[*centre, datum], travel=travel, bottom=bottom, width=width,
                            height=frregulatory.HEIGHT, kmh=row['kmh'], since_initial_m=row['since_initial_m'],
                            road_point=at, road_id=fid)
    return None


def placements(frame, box, context, elev, decks, source_roads, native_signs, left_hand=False):
    import euguardrails

    out = []
    for row in records(frame, box):
        sign = _place(frame, row, context, elev, decks, source_roads, native_signs, left_hand)
        if sign is not None and signlayout.owns(box, sign) and euguardrails.country_at(frame, sign['centre']) == 'FR':
            out.append(sign)
    return out


def native_repeats(frame, box, rows, context, source_roads, left_hand):
    """Remove grid reminders only on verified source ways getting a RAPPEL run."""
    import euguardrails
    import throughsigns

    if rows.shape[1] < 12:
        return rows
    coverage = _load()[2]
    candidates = np.flatnonzero((rows[:, 9] == 3) & (rows[:, 11] >= 4) & np.isin(rows[:, 4], tuple(coverage)))
    if not len(candidates):
        return rows
    x0, y0, x1, y1 = box
    lat, lon, _ = frame.enu_to_geodetic(np.array([x0, x1, x0, x1]), np.array([y0, y0, y1, y1]), 0.)
    paved = context.pavements(frame, np.column_stack((lon, lat)), left_hand)
    drop = np.zeros(len(rows), bool)
    classes = (*exitsigns.MAIN_CLASSES, *exitsigns.EXPRESSWAY_CLASSES)
    for i in candidates:
        vals = rows[i]
        ways = coverage[int(vals[4])]
        match = throughsigns._candidate(paved, vals[6:8], vals[2:4], ways, exact=True, classes=classes)
        drop[i] = (match is not None and match[0] <= 1.5 and euguardrails.country_at(frame, vals[:2]) == 'FR'
                   and _live_limit(frame, source_roads, match[1], match[2][6], vals[4]))
    return rows[~drop]


def _local_road(pavements, at, travel, cls, *, allow_oneway=False):
    matches = {}
    for i in exitsigns._near_rows(pavements, at, 1.5):
        fid, spec, _, _ = pavement = pavements[i]
        near = exitsigns._nearest(at, [pavement])
        if near is None or near[0] > 1.5:
            continue
        alignment = dnp.dot(near[7], travel)
        if (alignment*(spec.dir or 1) if spec.oneway else abs(alignment)) < .94:
            continue
        if fid not in matches or near[0] < matches[fid][0]:
            matches[fid] = near
    ordered = sorted(matches.values(), key=lambda near: (near[0], near[1]))
    if not ordered or (len(ordered) > 1 and ordered[1][0] < ordered[0][0]+.85):
        return None
    best = ordered[0]
    spec = best[2]
    return best if (spec.cls == cls and (allow_oneway or not spec.oneway)
                    and not spec.link and spec.kind == 'paved') else None


def urban_available(context, source_roads, frame=None, box=None):
    if getattr(context, 'urban', None) is None or source_roads is None:
        return False
    limits = source_roads.rules.get('max_speed_kmh')
    if limits is None:
        return False
    speed_rows = limits.feature[abs(limits.value-50.) <= .20]
    classes = source_roads.attrs.get('class')
    if classes is not None:
        speed_rows = speed_rows[np.isin(classes[speed_rows], tuple(URBAN_CLASSES.values()))]
    if box is not None and len(speed_rows):
        bounds = source_roads.boxes(frame)[speed_rows]
        return bool(((bounds[:, 0] < box[2]+20.) & (bounds[:, 1] < box[3]+20.)
                     & (bounds[:, 2] >= box[0]-20.) & (bounds[:, 3] >= box[1]-20.)).any())
    return bool(len(speed_rows))


def _urban_rows(rows, first_kind):
    return (rows[:, 8] == 1) & (rows[:, 4] == 50.) & (rows[:, 9] >= first_kind) & np.isin(rows[:, 11], tuple(URBAN_CLASSES))


def urban_repeats(frame, box, rows, nearby, dense, surveyed, context, elev, decks, source_roads, obstacles=None):
    """Upgrade existing steady 50s and fill longer gaps on signed town through roads."""
    import euguardrails
    import frregulatory
    import frsignshoulder
    import geotiles
    from frspeedsurvey import _same_approach

    upgrade = np.flatnonzero(_urban_rows(rows, 2))
    infill = dense[_urban_rows(dense, 3)]
    if not len(upgrade) and not len(infill):
        return rows, []
    x0, y0, x1, y1 = box
    lat, lon, _ = frame.enu_to_geodetic(np.array([x0, x1, x0, x1]), np.array([y0, y0, y1, y1]), 0.)
    pavements = context.pavements(frame, np.column_stack((lon, lat)), False)
    outlines = exitsigns._outlines(pavements)
    width = frregulatory.URBAN_RAPPEL_WIDTH
    radius = width/2 + .25
    starts = nearby[nearby[:, 9] < 2]
    drop = np.zeros(len(rows), bool)
    placed = []
    for i, row in chain(((i, rows[i]) for i in upgrade), ((None, row) for row in infill)):
        centre, travel, road = row[:2], row[2:4], row[6:8]
        existing = nearby if i is None else starts
        if (any(_same_approach(road, travel, old[6:8], old[2:4], URBAN_SIGN_GAP_M) for old in existing)
                or any(_same_approach(road, travel, old['road_point'], old['travel'], URBAN_SIGN_GAP_M)
                       for old in (*surveyed, *placed))):
            continue
        found = _local_road(pavements, road, travel, URBAN_CLASSES[row[11]], allow_oneway=True)
        if (found is None or exitsigns._on_deck(road, decks, 3.)
                or not _live_limit(frame, source_roads, found[1], road, 50., URBAN_STABLE_M, town=True)):
            continue
        right = np.array([travel[1], -travel[0]])
        if dnp.dot(centre-road, right) <= 0.:
            continue
        for outset in (0., .28, .56, .84):
            q = centre + outset*right
            if (not geotiles.box_owns(box, *q) or not exitsigns._clear(q, radius, outlines)
                    or exitsigns._on_deck(q, decks, radius+.5) or euguardrails.country_at(frame, q) != 'FR'
                    or (obstacles is not None and not obstacles.clear(q, radius))):
                continue
            mount = frsignshoulder.supports(frame, elev, road, q, travel, width, (0.,), clearance=2., road_clearance=2.)
            if mount is None:
                continue
            datum, _, bottom = mount
            placed.append(dict(kind='rappel', town_plate=True, centre=[*q, datum], travel=travel, bottom=bottom,
                               width=width, height=frregulatory.URBAN_RAPPEL_HEIGHT, kmh=50, road_point=road,
                               road_id=found[1]))
            if i is not None:
                drop[i] = True
            break
    return rows[~drop] if drop.any() else rows, placed


def local_repeats(frame, box, rows, context, elev, decks, source_roads, left_hand):
    """Upgrade existing rural grid repeaters where the live signed limit is stable."""
    import euguardrails
    import frregulatory
    import frsignshoulder

    if source_roads is None or rows.shape[1] < 12 or 'max_speed_kmh' not in source_roads.rules:
        return rows, []
    eligible = np.flatnonzero((rows[:, 9] == 3) & (rows[:, 8] == 0) & (rows[:, 4] >= 50.) & (rows[:, 4] <= 110.)
                               & (rows[:, 11] >= 3) & (rows[:, 11] <= 6))
    if not len(eligible):
        return rows, []
    x0, y0, x1, y1 = box
    lat, lon, _ = frame.enu_to_geodetic(np.array([x0, x1, x0, x1]), np.array([y0, y0, y1, y1]), 0.)
    pavements = context.pavements(frame, np.column_stack((lon, lat)), left_hand)
    outlines = exitsigns._outlines(pavements)
    width = frregulatory.WIDTH
    radius = width/2+.32
    drop = np.zeros(len(rows), bool)
    placed = []
    for i in eligible:
        row = rows[i]
        centre, travel, road = row[:2], row[2:4], row[6:8]
        found = _local_road(pavements, road, travel, LOCAL_CLASSES[row[11]])
        if (found is None or exitsigns._on_deck(road, decks, 3.) or exitsigns._on_deck(centre, decks, radius+.5)
                or not exitsigns._clear(centre, radius, outlines)
                or euguardrails.country_at(frame, centre) != 'FR'
                or not _live_limit(frame, source_roads, found[1], road, row[4], LOCAL_STABLE_M)):
            continue
        mount = frsignshoulder.supports(frame, elev, road, centre, travel, width, (0.,), clearance=1.52,
                                        road_clearance=2. if row[5] >= 2 else 1.52)
        if mount is not None:
            datum, _, bottom = mount
            placed.append(dict(kind='rappel', centre=[*centre, datum], travel=travel, bottom=bottom, width=width,
                               height=frregulatory.HEIGHT, kmh=row[4], road_point=road, road_id=found[1]))
            drop[i] = True
    return rows[~drop] if placed else rows, placed
