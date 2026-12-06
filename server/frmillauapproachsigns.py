"""Directional, photographed A75 speed sign pairs at the Millau approaches."""

import numpy as np

import dnp
import exitsigns
import geotiles

VERSION = 'fr-millau-approach-signs-1'

# The DSR VMA 2025-11 survey locates both 110 RAPPEL sets. The B33 stations
# follow the mapped 110-to-130 speed breaks on the outgoing carriageways.
STATIONS = (
    ('millau-south-entry', 'rappel', (3.0248042, 44.0685000), (-.1732610, .9848759), (361682131, 4296811)),
    ('millau-north-entry', 'rappel', (3.0208450, 44.0956000), (.0117978, -.9999304), (854870986, 472304184, 472304187)),
    ('millau-south-exit', 'end_speed', (3.0246426, 44.0684667), (.1790010, -.9838489), (4296810, 472304180)),
    ('millau-north-exit', 'end_speed', (3.0209818, 44.0959631), (-.0007477, .9999997), (16413555, 854870985, 244042680)),
)
MATCH_MARGIN_M = 72.
STATION_RETRY_M = (0., 6., -6., 12., -12., 20., -20.)


def _pair(frame, spec, context, elev, decks):
    import euguardrails
    import frmotorway_layout
    import frregulatory
    import frscenery
    import frsignshoulder
    import frspeedmedian

    ident, kind, point, direction, ways = spec
    here, = exitsigns._xy(frame, [point])
    axis = np.asarray(direction)
    trace = here + np.array([-22., 0., 22.])[:, None] * axis
    lat, lon, _ = frame.enu_to_geodetic(*trace.T, 0.)
    approach = np.column_stack((lon, lat))
    pavement = context.pavements(frame, approach, False)
    site = {'point': point, 'travel': direction, 'road_ids': ways, 'approach': approach}
    match = frscenery._road(frame, site, here, axis, pavement)
    if match is None:
        return None
    source, travel, width = match
    _, fid, road, line, *_ = source
    if road.cls != 'motorway' or source[0] > 4. or not road.oneway or not road.dir:
        return None
    outlines = exitsigns._outlines(pavement)
    face_width = frregulatory.WIDTH if kind == 'rappel' else frregulatory.DIAMETER
    radius = face_width/2. + .28
    outer_only = None
    for offset in STATION_RETRY_M:
        near = exitsigns._nearest(here + offset*travel, [(fid, road, line, width)])
        if near is None or near[0] > 2. or exitsigns._on_deck(near[6], decks, 2.):
            continue
        at = near[6]
        travel_here = near[7] * road.dir
        if dnp.dot(travel_here, axis) < .94:
            continue
        inside = frspeedmedian._support(frame, elev, pavement, (near[0], fid, near, travel_here, width),
                                        face_width, decks, own_face=True)
        right = np.array([travel_here[1], -travel_here[0]])
        edge = frmotorway_layout.lane_edge(near, width, right)
        for verge in (1.31, 1.75, 2.35, 3.10, 4.0):
            outside = at + right*(edge+radius+verge)
            if (not exitsigns._clear(outside, radius, outlines) or exitsigns._on_deck(outside, decks, radius+.45)
                    or euguardrails.country_at(frame, outside) != 'FR'):
                continue
            support = frsignshoulder.supports(frame, elev, at, outside, travel_here, face_width, (0.,),
                                              clearance=1.52, road_clearance=1.52)
            if support is None:
                continue
            ground, _, bottom = support
            shared = {'id': ident, 'kind': kind, 'kmh': 110, 'travel': travel_here, 'road_point': at, 'road_id': fid}
            outer = dict(shared, centre=[*outside, ground], bottom=bottom, side=1)
            if inside is not None and euguardrails.country_at(frame, inside[0]) == 'FR':
                inner = dict(shared, centre=inside[0], bottom=inside[1], post_offset=inside[2], side=-1)
                return outer, inner
            if outer_only is None:
                outer_only = (outer,)
            break
    return outer_only


def placements(frame, box, context, elev, decks=()):
    """Plan whole sets near a tile; its outer shoulder owns both faces."""
    if not (44.05 <= frame.lat0 <= 44.12 and 2.97 <= frame.lon0 <= 3.08):
        return []
    x0, y0, x1, y1 = box
    margin = MATCH_MARGIN_M + 28.
    pairs = []
    for spec in STATIONS:
        q, = exitsigns._xy(frame, [spec[2]])
        if x0-margin <= q[0] < x1+margin and y0-margin <= q[1] < y1+margin:
            pair = _pair(frame, spec, context, elev, decks)
            if pair is not None:
                pairs.append(pair)
    return pairs


def _matches(point, travel, kind, limit, pair):
    if kind == 'end_speed' or limit not in (110, 130) or (pair['kind'] == 'rappel' and limit != 110):
        return False
    delta = point - pair['road_point']
    axis = pair['travel']
    return (dnp.dot(travel, axis) > .91 and dnp.dot(delta, delta) <= MATCH_MARGIN_M**2
            and abs(delta[0]*axis[1]-delta[1]*axis[0]) <= 5.)


def native(rows, pairs):
    if not pairs:
        return rows
    return rows[[i for i, row in enumerate(rows)
                 if not any(_matches(row[6:8], row[2:4], 'speed', row[4], pair[0]) for pair in pairs)]]


def extras(rows, pairs):
    if not pairs:
        return rows
    return [row for row in rows if not any(_matches(row['road_point'], row['travel'], row['kind'], row['kmh'], pair[0])
                                          for pair in pairs)]


def owned(box, pairs):
    return [face for pair in pairs if geotiles.box_owns(box, *pair[0]['centre'][:2]) for face in pair]
