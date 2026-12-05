"""Inactive motorway message displays suggested by French traffic-management roles."""

import dnp
import exitsigns
import frhighwaysigns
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
        _, lengths, stations = exitsigns._station_data(line)
        station = stations[i] + t*lengths[i]
        if min(station, stations[-1]-station) < 18.:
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


def rows(frame, context, box, left_hand=False, *, tunnel_rows=(), objects=()):
    """Return roadside seeds and replacements for the supplied tunnel gantry seeds."""
    if left_hand:
        return []
    # Keep the lane-control positions on one shared overhead structure at a tunnel entry.
    tunnels = [dict(row, kind='vms', display=True, message=[],
                    source='Inferred from mapped twin-tube motorway tunnel entrance') for row in tunnel_rows]
    return tunnels + list(_roadside(frame, context, box, objects))
