"""Steel guardrails fitted to the free parapet edges of French road bridges."""

import math

import numpy as np

import dnp
import exitsigns
import geotiles


POST_M = 2.35
RAIL_TOP_M = 1.12
RAIL_INNER_M = .255
RAIL_OUTER_M = .125
RAIL_MIDDLE_M = .61
RAIL_HEIGHT_M = .125
RAIL_STEEL = 'bne_truss_steel'
RAIL_DARK = 'bne_guide_black'


def _profile(parts, run):
    middle = len(run['mid']) // 2
    q = np.asarray(run['mid'][middle])
    out = run['out'][middle]
    choices = []
    run_id = run.get('fid')
    for fid, xy, z, arc, low, high, reach in parts:
        if run_id is not None and run_id != fid:
            continue
        # A match by feature id also covers shifted, tapered and sidewalk-widened decks.
        # The anonymous road-system edge runs need a close, parallel geometric match.
        if run_id is None and (np.any(q < low) or np.any(q > high)):
            continue
        near = exitsigns._nearest(q, [(fid, None, xy, 0.)])
        d, _, _, _, k, t, at, tangent = near
        if run_id is None and (d > reach or abs(run['z'][middle] - (z[k] + (z[k+1]-z[k])*t)) > 1.4
                               or abs(float(dnp.dot(tangent, out))) > .5 or dnp.dot(at-q, out) > .7):
            continue
        choices.append((d, str(fid), xy, arc))
    if not choices:
        return None
    _, fid, xy, arc = min(choices, key=lambda r: r[:2])
    return fid, xy, arc


def plan(frame, box, parapets, bridge_parts):
    """Give each French deck edge a post phase from its complete road bridge."""
    import euguardrails

    if not parapets or not bridge_parts or not euguardrails.enabled() or not euguardrails.near_france(frame, box):
        return
    parts = []
    for fid, spec, xy, z, _ in bridge_parts:
        if len(xy) >= 2:
            arc = np.r_[0., np.cumsum(dnp.norm(np.diff(xy, axis=0), axis=1))]
            reach = spec.width / 2 + 6.
            parts.append((fid, xy, z, arc, xy.min(0) - reach, xy.max(0) + reach, reach))
    for run in parapets:
        if run.get('nose') or len(run['edge']) < 2:
            continue
        mid = run['edge'][len(run['edge']) // 2]
        if euguardrails.country_at(frame, np.r_[mid, 0.]) != 'FR':
            continue
        found = _profile(parts, run)
        if found is None:
            continue
        fid, xy, arc = found
        a, b = (exitsigns._nearest(p, [(fid, None, xy, 0.)]) for p in run['mid'][[0, -1]])
        stations = [arc[j] + t*(arc[j+1]-arc[j]) for j, t in (a[4:6], b[4:6])]
        if abs(stations[1] - stations[0]) < .1:
            continue
        run['fr_rail'] = tuple(stations)
        run['fr_rail_box'] = box


def _closed_boxes(bottom, top, along, outside, length, depth):
    """Vertically ruled tapered boxes, wound outward in their local frames."""
    corners = np.array([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]])
    quad = along[:, None, :]*corners[:, 0, None]*length/2 + outside[:, None, :]*corners[:, 1, None]*depth/2
    quad = np.concatenate((quad, np.zeros((*quad.shape[:2], 1))), axis=2)
    points = np.concatenate((bottom[:, None, :] + quad, top[:, None, :] + quad), axis=1)
    faces = np.array([(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7),
                      (0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6),
                      (3, 0, 4), (3, 4, 7)], np.int64)
    tri = (faces[None] + 8*np.arange(len(points))[:, None, None]).reshape(-1, 3)
    p = points.reshape(-1, 3)
    v = p[tri]
    normal = np.cross(v[:, 1]-v[:, 0], v[:, 2]-v[:, 0])
    outward = v.mean(axis=1) - np.repeat(points.mean(axis=1), len(faces), axis=0)
    wrong = (normal*outward).sum(axis=1) < 0.
    tri[wrong] = tri[wrong, ::-1]
    return p, tri, p[:, (0, 2)] * .25


def _plates(centre, a, b, face):
    """Small bolt heads and slots are flush plates on the supporting steel."""
    corners = np.stack((centre-a-b, centre+a-b, centre+a+b, centre-a+b), axis=1)
    tri = np.broadcast_to(((0, 1, 2), (0, 2, 3)), (len(centre), 2, 3)).copy()
    wrong = (np.cross(a, b)*face).sum(axis=1) < 0.
    tri[wrong] = tri[wrong, :, ::-1]
    t = (tri + 4*np.arange(len(centre))[:, None, None]).reshape(-1, 3)
    p = corners.reshape(-1, 3)
    return p, t, p[:, (0, 2)] * .25


def _post_rows(run, z, curb):
    edge, out = np.asarray(run['edge']), np.asarray(run['out'])
    distance = np.r_[0., np.cumsum(dnp.norm(np.diff(edge, axis=0), axis=1))]
    start, stop = run['fr_rail']
    lo, hi = sorted((start, stop))
    wanted = np.arange(math.ceil(lo / POST_M), math.floor(hi / POST_M)+1, dtype=float) * POST_M
    arc = ((wanted-start) / (stop-start)) * distance[-1]
    j = np.clip(np.searchsorted(distance, arc, side='right')-1, 0, len(edge)-2)
    t = (arc-distance[j]) / np.maximum(distance[j+1]-distance[j], 1e-8)
    xy = edge[j] + (edge[j+1]-edge[j])*t[:, None]
    # On a tile cut one tile owns the post centre. The two boxes can share the steel rail end face.
    keep = geotiles.box_owns(run['fr_rail_box'], xy[:, 0], xy[:, 1])
    if not np.any(keep):
        return None
    j, t, xy = j[keep], t[keep], xy[keep]
    outside = out[j] + (out[j+1]-out[j])*t[:, None]
    outside /= np.maximum(dnp.norm(outside, axis=1)[:, None], 1e-9)
    along = np.c_[-outside[:, 1], outside[:, 0]]
    level = z[j] + (z[j+1]-z[j])*t
    crown = curb[j] + (curb[j+1]-curb[j])*t
    return xy, along, outside, level, crown


def geometry(run, z, curb):
    """Continuous closed box rails, angled supports and bolted feet on the same deck mesh."""
    from roadmesh import barrier_solid

    edge, out = np.asarray(run['edge']), np.asarray(run['out'])
    profile = ((RAIL_OUTER_M, 0.), (RAIL_OUTER_M, 1.), (RAIL_INNER_M, 1.), (RAIL_INNER_M, 0.))
    for height in (RAIL_MIDDLE_M-RAIL_HEIGHT_M/2, RAIL_TOP_M-RAIL_HEIGHT_M):
        yield RAIL_STEEL, barrier_solid(edge, -out, z+height, np.full(len(z), RAIL_HEIGHT_M), section=profile)
    posts = _post_rows(run, z, curb)
    if posts is None:
        return
    xy, along, outside, level, crown = posts
    centre = xy - outside * .10
    plate = np.c_[centre, level+crown-.008]
    yield RAIL_STEEL, _closed_boxes(plate, plate+[0., 0., .033], along, outside, .27, .18)
    heel = np.c_[centre - outside*.10, level+crown+.011]
    head = np.c_[centre - outside*.04, level+RAIL_TOP_M-.015]
    yield RAIL_STEEL, _closed_boxes(heel, head, along, outside, .14, .110)
    for sign in (-1, 1):
        bolt = np.c_[centre + along*(sign*.095), level+crown+.027]
        yield RAIL_DARK, _plates(bolt, np.c_[along, np.zeros(len(xy))]*.016,
                                 np.c_[outside, np.zeros(len(xy))]*.015, np.array([0., 0., 1.]))
    for height in (RAIL_MIDDLE_M, RAIL_TOP_M-RAIL_HEIGHT_M/2):
        slot = np.c_[xy - outside*(RAIL_INNER_M+.001) + along*.21, level+height]
        yield RAIL_DARK, _plates(slot, np.c_[along, np.zeros(len(xy))]*.095,
                                 np.array([0., 0., .010]), -np.c_[outside, np.zeros(len(xy))])
