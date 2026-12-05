"""French motorway message displays from traffic-management roles and scenery stations."""

import hashlib
import math

import numpy as np

import dnp
import exitsigns
import frhighwaysigns
import frmotorway_layout
import frsigndecks
import lanesections
import roads
import signroads
import throughsigns


# DIR Atlantique's ALIENOR 2 programme covers the Bordeaux ring road's major approaches.
BORDEAUX = (-.76, 44.69, -.37, 45.02)
BORDEAUX_RING = frozenset(('A630', 'N230'))
BORDEAUX_FEEDERS = frozenset(('A10', 'A62', 'A63', 'A89', 'A631', 'N89'))
BORDEAUX_SOURCE = 'DIR Atlantique ALIENOR 2, inferred ahead of a mapped Bordeaux motorway junction'
BORDEAUX_URL = 'https://www.dir.atlantique.developpement-durable.gouv.fr/alienor-2-mise-en-service-des-13-premiers-pmv-a700.html'
# OSM ramp w156542746, from the Bordeaux ring toward the A62. The cached
# approach station is 480 m upstream and is still checked on the live road.
BORDEAUX_STATIONS = ((156542746, 'A630', (-.5676914237, 44.7784745511), (.9694537494, -.2452741891),
                     (172359375, 382754319, 1367638369)),)
ROW_MARGIN_M = 240.
ADVANCE_M = 480.
MAX_MATCH_M = 5.
SCENERY_SPACING_M = {'motorway': 2500., 'trunk': 3500.}
# Fixed geographic stations survive road tiles and moving ENU origins.
GATE_SCALE = np.array((76_500., 111_100.))
GATE_PHASE = ((1, .22), (-1, .69))
SCENERY_STRAIGHT_M = 40.
SAFETY_MESSAGES = (('GARDEZ VOS', 'DISTANCES'), ('ATTACHEZ VOS', 'CEINTURES'),
                   ('RESTEZ VIGILANTS',), ('PENSEZ A FAIRE', 'UNE PAUSE'))


def _ring_connection(extra):
    """Identify a directed split between the ring and a regional motorway or expressway."""
    tags = extra.get('main_tags', {})
    if tags.get('highway') not in exitsigns.MAIN_CLASSES or not exitsigns._direction(tags):
        return None
    ramp = extra.get('ramp_tags', {})
    if (ramp.get('highway') not in ('motorway_link', 'trunk_link') or ramp.get('access') in ('private', 'no')
            or not exitsigns._direction(ramp) or extra.get('fr_inferred_destination')):
        return None
    source = exitsigns._refs(tags)
    target = set(frhighwaysigns.refs(extra.get('label', {})))
    target |= exitsigns._refs({'ref': ramp.get('destination:ref')})
    if target & BORDEAUX_RING and (incoming := source & BORDEAUX_FEEDERS):
        return min(incoming)
    if target & BORDEAUX_FEEDERS and (incoming := source & BORDEAUX_RING):
        return min(incoming)
    return None


def _approach_stations(frame, objects):
    west, south, east, north = BORDEAUX
    for obj in objects:
        extra = obj.get('exit')
        if (not extra or not west <= obj['lon'] <= east or not south <= obj['lat'] <= north
                or extra.get('fr_advance_only_m') is not None):
            continue
        route = _ring_connection(extra)
        approach = extra.get('approach', ())
        ids = tuple(extra.get('main_ids', ()))
        rid = extra.get('ramp_id')
        if route is None or len(approach) < 2 or not ids or not isinstance(rid, int) or rid <= 0:
            continue
        path = exitsigns._xy(frame, approach)
        geometry = exitsigns._station_data(path)
        length = geometry[2][-1]
        if length < ADVANCE_M + 30.:
            continue
        point, heading, _ = exitsigns._station(path, length-ADVANCE_M, geometry)
        yield rid, route, point, heading, ids


def _roadside(frame, context, box, objects):
    stations = list(_approach_stations(frame, objects))
    stations.extend((rid, route, exitsigns._xy(frame, [point])[0], heading, ways)
                    for rid, route, point, heading, ways in BORDEAUX_STATIONS)
    seen = set()
    for rid, route, point, heading, ids in stations:
        if rid in seen:
            continue
        x, y = point
        if not (box[0]-ROW_MARGIN_M <= x <= box[2]+ROW_MARGIN_M and
                box[1]-ROW_MARGIN_M <= y <= box[3]+ROW_MARGIN_M):
            continue
        lat, lon, _ = frame.enu_to_geodetic(x, y, 0.)
        pavements = context.pavements(frame, [[lon, lat]], False)
        match = throughsigns._candidate(pavements, point, heading, ids, exact=True)
        if match is None or match[0] > MAX_MATCH_M:
            continue
        _, fid, (_, _, spec, line, i, t, near, _), travel, _ = match
        if (not spec.dir or spec.deck or spec.kind != 'paved' or not spec.lanes or spec.lanes < 2
                or dnp.dot(heading, travel) < .90):
            continue
        _, lengths, arc = exitsigns._station_data(line)
        station = arc[i] + t*lengths[i]
        if min(station, arc[-1]-station) < 18.:
            continue
        ways = set(ids) & spec.way_ids
        if way := exitsigns._way_id(fid):
            ways.add(way)
        ways = sorted(ways)
        lat, lon, _ = frame.enu_to_geodetic(*near, 0.)
        seen.add(rid)
        yield dict(id=-(1 << 57)-rid, point=[float(lon), float(lat)], travel=travel.tolist(),
                   way=ways[0], ways=ways, route=f'{route[0]} {route[1:]}', support='roadside',
                   kind='vms', display=True, message=[], heads=0, inferred=True,
                   source=BORDEAUX_SOURCE, url=BORDEAUX_URL, source_ramp=rid)


def _gate_crossings(line, bounds, spacing):
    """Cross the fixed grid on the more perpendicular axis, with staggered travel directions."""
    xy = np.asarray(line)[:, :2]*GATE_SCALE
    vectors = np.diff(xy, axis=0)
    smaller, larger = np.minimum(xy[:-1], xy[1:]), np.maximum(xy[:-1], xy[1:])
    in_area = np.all(larger >= bounds[:2], axis=1) & np.all(smaller <= bounds[2:], axis=1)
    north_south = np.abs(vectors[:, 1]) > np.abs(vectors[:, 0])
    for axis in (0, 1):
        side = 1-axis
        lo, hi, near, far = bounds[axis], bounds[axis+2], bounds[side], bounds[side+2]
        for i in np.flatnonzero(in_area & (north_south == bool(axis))):
            delta = vectors[i, axis]
            if abs(delta) < 1.e-6:
                continue
            a = xy[i]
            first, last = max(lo, smaller[i, axis]), min(hi, larger[i, axis])
            for direction, phase in GATE_PHASE:
                for k in range(math.ceil(first/spacing-phase), math.floor(last/spacing-phase)+1):
                    t = ((k+phase)*spacing-a[axis])/delta
                    q = a+t*vectors[i]
                    if 0. <= t < 1. and near <= q[side] <= far:
                        yield q/GATE_SCALE, line[i:i+2], direction*(1 if delta > 0. else -1), (axis, k, direction)


def _scenery_station(frame, context, chunks, query, source, sign, gate, ways, cls):
    point, = exitsigns._xy(frame, [query])
    segment = exitsigns._xy(frame, source)
    tangent = segment[1]-segment[0]
    tangent *= sign / max(1.e-6, float(dnp.norm(tangent)))
    pavement = frsigndecks.pavements(context.pavements(frame, [query], False), chunks)
    match = throughsigns._candidate(pavement, point, tangent, ways, exact=True, classes=(cls,))
    if match is None or match[0] > MAX_MATCH_M:
        return None
    _, fid, (_, _, spec, line, i, t, near, _), travel, _ = match
    if (not spec.dir or spec.kind != 'paved' or not 2 <= (spec.lanes or 0) <= 6 or spec.sides
            or dnp.dot(tangent, travel) < .93):
        return None
    geometry = exitsigns._station_data(line)
    _, lengths, stations = geometry
    station = stations[i]+t*lengths[i]
    if min(station, stations[-1]-station) < SCENERY_STRAIGHT_M:
        return None
    for offset in (-SCENERY_STRAIGHT_M, SCENERY_STRAIGHT_M):
        _, axis, _ = exitsigns._station(line, station+offset, geometry)
        if dnp.dot(axis[:2]*spec.dir, travel) < .95:
            return None
    if cls == 'trunk' and not frmotorway_layout.divided_expressway(pavement, match):
        return None

    matched_way = exitsigns._way_id(fid)
    ids = set(ways) & spec.way_ids
    if matched_way is not None:
        ids.add(matched_way)
    ids = sorted(ids)
    # A far-away return across the same line gets its own ID. Nearby candidates
    # remain subject to the traffic equipment planner's directed spacing rule.
    cross_strip = math.floor(query[1-gate[0]]*GATE_SCALE[1-gate[0]]/320.)
    key = hashlib.blake2b(f'fr-vms:{ids[0]}:{gate}:{cross_strip}'.encode(), digest_size=7).digest()
    value = int.from_bytes(key, 'big')
    lat, lon, _ = frame.enu_to_geodetic(*near, 0.)
    return dict(id=-(1 << 58)-value, point=[float(lon), float(lat)], travel=travel.tolist(),
                way=ids[0], ways=ids, kind='vms', display=True, heads=0,
                support='hoop' if spec.deck else 'auto' if value & 1 else 'roadside',
                message=list(SAFETY_MESSAGES[(value // 5) % len(SAFETY_MESSAGES)]) if value % 5 == 0 else [],
                inferred=True, inference_priority=-10, source='French motorway scenery by directed road spacing')


def _scenery(frame, context, box, features, chunks):
    classes = features.attrs.get('class')
    if classes is None:
        return
    indices = np.flatnonzero(np.isin(classes, tuple(SCENERY_SPACING_M)))
    if not len(indices):
        return
    x0, y0, x1, y1 = box
    margin = ROW_MARGIN_M+MAX_MATCH_M
    lat, lon, _ = frame.enu_to_geodetic(np.array((x0-margin, x1+margin, x0-margin, x1+margin)),
                                        np.array((y0-margin, y0-margin, y1+margin, y1+margin)), 0.)
    bounds = np.array((lon.min(), lat.min(), lon.max(), lat.max()))*np.tile(GATE_SCALE, 2)
    replaced = lanesections.replaced_roads([features])
    decks = {chunk.get('bridge_id') for chunk in chunks if 'sign_road' in chunk}
    seen = set()
    for i in indices:
        if features.ids[i] in replaced or signroads.is_link(features, i):
            continue
        fid = signroads.feature_id(features, i)
        ways = signroads.way_ids(features, i)
        if way := exitsigns._way_id(fid):
            ways = ways | {way}
        if not ways:
            continue
        parts = roads.quick_ground_parts(features, i)
        if fid in decks:
            parts = [*parts, *roads.bridge_parts(features, i)]
        cls = classes[i]
        for line in parts:
            for point, source, sign, gate in _gate_crossings(line, bounds, SCENERY_SPACING_M[cls]):
                row = _scenery_station(frame, context, chunks, point, source, sign, gate, ways, cls)
                if row is not None and row['id'] not in seen:
                    seen.add(row['id'])
                    yield row


def rows(frame, context, box, left_hand=False, *, tunnel_rows=(), objects=(), road_features=None, chunks=()):
    """Build approach displays first, then add lower-priority motorway scenery."""
    if left_hand:
        return []
    # Keep the lane-control positions on one shared overhead structure at a tunnel entry.
    tunnels = [dict(row, kind='vms', display=True, message=[],
                    source='Inferred from mapped twin-tube motorway tunnel entrance') for row in tunnel_rows]
    placed = tunnels + list(_roadside(frame, context, box, objects))
    if road_features is not None:
        placed.extend(_scenery(frame, context, box, road_features, chunks))
    return placed
