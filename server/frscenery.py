"""Occasional French motorway boards anchored to documented features and directed roads."""
from collections import defaultdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np

import dnp
import exitsigns
import signlayout
import signplacement
import signroads
import signshards


DATA = Path(__file__).with_name('data') / 'fr_scenery_sites.json'
HALO_M = 155.
RELOCATION_M = (0., -18., 18., -36., 36., -54., 54.)
ROAD_CLASSES = (*exitsigns.MAIN_CLASSES, *exitsigns.EXPRESSWAY_CLASSES)
NAMED = {'tourist', 'river', 'viaduct', 'regional_welcome'}
FACILITIES = {'escape_ramp', 'truck_inspection', 'pull_over'}
KINDS = NAMED | FACILITIES | {'crosswind'}


@lru_cache(maxsize=1)
def _catalogue():
    tiles = defaultdict(list)
    try:
        content = DATA.read_bytes()
        data = json.loads(content)
        if data['format'] != 1:
            return None, {}
        for row in data['sites']:
            lon, lat = row['point']
            if row['kind'] in KINDS and row.get('source'):
                tiles[signshards.tile(lat, lon)].append(row)
    except (OSError, ValueError, TypeError, KeyError):
        return None, {}
    return hashlib.sha256(b'fr-scenery-v1\0' + content).hexdigest()[:16], dict(tiles)


def version():
    return _catalogue()[0]


def records(frame, box):
    """Fetch only nearby entries from the bundled catalogue."""
    tiles = _catalogue()[1]
    if not tiles:
        return []
    x0, y0, x1, y1 = box
    h = HALO_M
    lat, lon, _ = frame.enu_to_geodetic(np.array([x0-h, x0-h, x1+h, x1+h]),
                                        np.array([y0-h, y1+h, y0-h, y1+h]), 0.)
    west, east, south, north = float(min(lon)), float(max(lon)), float(min(lat)), float(max(lat))
    xa, ya = signshards.tile(north, west)
    xb, yb = signshards.tile(south, east)
    return [row for x in range(xa, xb + 1) for y in range(ya, yb + 1)
            for row in tiles.get((x, y), ()) if west <= row['point'][0] <= east and south <= row['point'][1] <= north]


def _road(frame, site, point, axis, pavements):
    """Match the indexed way, or a single replacement ribbon along the surveyed approach."""
    ways = set(site.get('road_ids', ()))
    trace = exitsigns._xy(frame, site['approach']) if len(site.get('approach', ())) >= 3 else None
    exact, aligned = [], []
    for i in exitsigns._near_rows(pavements, point, 22.):
        row = pavements[i]
        fid, spec, _, _ = row
        if spec.link or spec.cls not in ROAD_CLASSES:
            continue
        matched = exitsigns._way_id(fid) in ways
        if not spec.oneway and (not matched or spec.cls == 'motorway'):
            continue
        near = exitsigns._nearest(point, [row])
        if near is None or near[0] > 16.:
            continue
        direction = near[7] * spec.dir if spec.oneway else exitsigns._travel(near, axis)
        if dnp.dot(direction, axis) < .87:
            continue
        candidate = near, direction, row[3]
        if matched:
            exact.append(candidate)
        elif trace is not None and near[0] <= 2.5 and all(exitsigns._nearest(p, [row])[0] <= 2.5 for p in trace):
            aligned.append(candidate)
    if exact:
        return min(exact, key=lambda item: (item[0][0], str(item[0][1])))
    if len(aligned) == 1:
        return aligned[0]
    return None


def _facility_matches(frame, site, near, axis, left_hand):
    """A directional facility belongs on the driver's signed side, close to its recorded approach."""
    if site['kind'] not in FACILITIES:
        return True
    if site['kind'] == 'pull_over' and not any(
            source.get('tags', {}).get('highway') == 'emergency_bay' for source in site['source']):
        return False
    feature = site.get('feature_point')
    if feature is None:
        return False
    q, = exitsigns._xy(frame, [feature])
    if site['kind'] == 'escape_ramp':
        import furniture

        _, fid, spec, line, k, t, _, tangent = near
        junction = exitsigns._nearest(q, [(fid, spec, line, 0.)])
        if junction is None or junction[0] > 4.:
            return False
        j, u = junction[4:6]
        arc = furniture._arclen(line)
        start = arc[k] + t*(arc[k+1] - arc[k])
        end = arc[j] + u*(arc[j+1] - arc[j])
        # The surveyed feature is the shared split node. Compare road stations so a curve
        # before the ramp cannot put that node on the wrong side of the sign's tangent.
        return 0. < (end-start)*np.sign(dnp.dot(axis, tangent)) <= 900.
    delta = q - near[6]
    forward = dnp.dot(delta, axis)
    right = np.array([axis[1], -axis[0]]) * (-1. if left_hand else 1.)
    lateral = dnp.dot(delta, right)
    return 0. <= forward <= 900. and -2. <= lateral <= 180.


def _position(frame, site, box, elev, chunks, left_hand, occupied, pavement, barriers, match):
    import euguardrails
    import frmotorway_layout
    import frscenery_signs as art
    import furniture

    near, travel, road_width = match
    _, _, _, line, segment, t, _, tangent = near
    kind, legend = site['kind'], site.get('name', '')
    detail, distance = site.get('detail', ''), site.get('distance_m')
    width, height = art.size(kind, legend, detail=detail, distance_m=distance)
    if width <= 0. or height <= 0.:
        return None
    post_offsets = (0.,) if width <= 2. else (-.30, .30)
    polyline = line[:, :2]
    arc = furniture._arclen(line)
    seed = arc[segment] + t * (arc[segment + 1] - arc[segment])
    sign_dir = 1 if dnp.dot(travel, tangent) > 0 else -1
    offsets = (0.,) if distance is not None else RELOCATION_M
    if kind == 'regional_welcome':
        offsets = tuple(d for d in offsets if d >= 0.)
    elif kind in FACILITIES:
        offsets = tuple(d for d in offsets if d <= 0.)
    side = -1 if left_hand else 1
    radius = width / 2. + .48
    for offset in offsets:
        at = seed + sign_dir * offset
        if not 0. <= at <= arc[-1]:
            continue
        points, tangents = furniture._at(polyline, np.array([at]))
        road, direction = points[0], tangents[0] * sign_dir
        if dnp.dot(travel, direction) < .82 or exitsigns._on_deck(road, chunks, 2.):
            continue
        across = np.array([direction[1], -direction[0]])
        edge = frmotorway_layout.lane_edge(near, road_width, across * side)
        for verge in (2.25, 3.5, 5.25, 7.25):
            centre = road + across * side * (edge + width / 2. + verge)
            if not (box[0] <= centre[0] < box[2] and box[1] <= centre[1] < box[3]):
                continue
            if not pavement.clear(centre, radius) or exitsigns._on_deck(centre, chunks, radius):
                continue
            feet = [centre + across * width * fraction for fraction in post_offsets]
            if not all(barriers.clear(foot, .30) for foot in feet):
                continue
            road_z, ground = (exitsigns._ground_z(frame, elev, p) for p in (road, centre))
            bases = tuple(exitsigns._ground_z(frame, elev, foot) for foot in feet)
            if not np.isfinite((road_z, ground, *bases)).all() or abs(ground-road_z) > 3.5:
                continue
            if max(bases) - min(bases) > max(.8, width * .33):
                continue
            bottom = max(max(bases) + 1.45, road_z + 1.25)
            sign = dict(id=site['id'], kind=kind, legend=legend, detail=detail, distance_m=distance,
                        centre=(*map(float, centre), ground), travel=direction, road_point=road,
                        width=width, height=height, bottom=bottom, post_offsets=post_offsets, bases=bases)
            if euguardrails.country_at(frame, sign['centre']) == 'FR' and not any(
                    signlayout.overlap(sign, other, clearance=3.) for other in occupied):
                return sign
    return None


def placements(frame, context, box, elev, chunks=(), left_hand=False, occupied=(), md=None, *, sites=None):
    """Share clearance decisions with neighboring tiles, then give each sign one owner."""
    from dem import DemUnavailable
    from frtollsites import _mapped_barriers, local_decks
    import revisit

    sites = records(frame, box) if sites is None else sites
    if not sites:
        return []
    selected, seen = [], set()
    extra = np.array([-1., -1., 1., 1.])
    area = np.asarray(box) + extra * HALO_M
    for site in sorted(sites, key=lambda row: (row['kind'] not in FACILITIES, str(row['id']))):
        kind = site['kind']
        if (kind not in KINDS or site['id'] in seen or not site.get('source')
                or kind in NAMED and not site.get('name')):
            continue
        seen.add(site['id'])
        point, = exitsigns._xy(frame, [site['point']])
        axis = np.asarray(site['travel'], float)
        norm = float(dnp.norm(axis))
        if not .98 <= norm <= 1.02 or np.any(point < area[:2]) or np.any(point >= area[2:]):
            continue
        axis /= norm
        lon_lat = np.asarray([site['point']])
        pavements = context.pavements(frame, lon_lat, left_hand)
        match = _road(frame, site, point, axis, pavements)
        if match is None or not _facility_matches(frame, site, match[0], match[1], left_hand):
            continue
        nearby = (*chunks, *local_decks(frame, context, lon_lat))
        pavement = signplacement.Context(exitsigns._outlines(pavements))
        local_area = (*point, *point)
        barriers = _mapped_barriers(md, frame, [point], search_box=np.asarray(local_area) + extra * 90.)
        try:
            sign = _position(frame, site, area, elev, nearby, left_hand, (*occupied, *selected), pavement, barriers, match)
        except DemUnavailable:
            revisit.fault(here=True)
            continue
        if sign is not None:
            selected.append(sign)
    return [sign for sign in selected if signlayout.owns(box, sign)]


def mesh(placed, origin):
    import frscenery_signs as art
    import signmesh as sm

    shape = sm.Mesh(origin)
    for sign in placed:
        art.draw(shape, sign['kind'], sign['centre'], sign['travel'], legend=sign['legend'], detail=sign['detail'],
                 distance_m=sign['distance_m'], bottom=sign['bottom'], post_z=sign['bases'],
                 post_offsets=sign['post_offsets'])
    if not shape.t:
        return None
    return (np.asarray(shape.p), np.asarray(shape.t), np.asarray(shape.uv),
            getattr(shape, 'materials', sm.MATERIALS), np.asarray(shape.tm))
