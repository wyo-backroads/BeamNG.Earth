"""Shared overhead frames for nearby opposite directions of a French motorway."""
import re

import numpy as np
import frsignsurface
import dnp

import exitsigns
import signroads
import throughsigns

BEAM_DEPTH = .56
MAX_STATION_GAP = 25.
MAX_SPAN = 60.
ROAD_CLEARANCE = 6.
POLE_GAP = .70
POLE_SEARCH_M = 6.
FOOT_HALF_M = .35
FOOT_MAX_RELIEF_M = .38
FOOT_MAX_ROAD_OFFSET_M = 1.6
ARM_MAX_M = 14.
SHARED_LEVEL_MAX_M = 1.5
# Ground signs stream independently of the road tile. Keep foundation plates
# out of both the central concrete strip and the two possible inner rails.
# Deck columns remain on their profiled parapet brackets (frsigndecks).
MEDIAN_EDGE_M = 1.50
MEDIAN_HALF_M = .95


def _median_free(offset, edge, limit):
    if limit == float("inf"):
        return True
    return (edge + MEDIAN_EDGE_M <= offset <= limit - MEDIAN_EDGE_M
            and abs(offset - (edge + limit) * .5) > MEDIAN_HALF_M)


def _opposing(pavements, i, at, travel):
    row = pavements[i]
    sp = row[1]
    if not (sp.oneway and sp.dir and not getattr(sp, 'deck', False)
            and sp.cls in ('motorway', 'trunk', 'primary')):
        return False
    near = exitsigns._nearest(at, [row])
    return near is not None and dnp.dot(near[7], travel) * sp.dir < -.87


def _ground(frame, elev, points):
    x, y = points.reshape(-1, 2).T
    lat, lon, _ = frame.enu_to_geodetic(x, y, 0.)
    return np.asarray(frame.geodetic_to_enu(lat, lon, elev(lat, lon))[2]).reshape(points.shape[:-1])


def _footings(frame, elev, points, right, travel, road_z):
    """Check the actual area of the foundation plate against the finished ground."""
    corners = np.array([np.zeros(2), right+travel, right-travel, -right+travel, -right-travel])
    heights = _ground(frame, elev, points[:, None, :] + FOOT_HALF_M*corners)
    base = heights[:, 0]
    ok = (np.isfinite(heights).all(axis=1) & (np.ptp(heights, axis=1) <= FOOT_MAX_RELIEF_M)
          & (abs(base-road_z) <= FOOT_MAX_ROAD_OFFSET_M))
    return base, ok


def _outer_frame(frame, elev, at, axis, travel, across, road_z, outlines, chunks,
                 edges, opposing, reaches, welded):
    """A narrow median and an added lane can leave no safe single arm. In this
    case try a two-column gantry from the outside of the opposing carriageway,
    keeping both signs and lane arrows over their own direction."""
    left, right = edges
    twins = [(lo, hi) for lo, hi in opposing if lo < left and left - 6. <= hi < 0.]
    if not twins:
        return None
    left = min(twins, key=lambda span: abs(span[1] - left))[0]
    for lo, hi in sorted(welded):
        if lo < left <= hi + 2 * POLE_GAP:
            left = lo
        if lo - 2 * POLE_GAP <= right < hi:
            right = hi
    starts = (-max(-left+POLE_GAP, reaches[0]+.5), max(right+POLE_GAP, reaches[1]+.5))
    if starts[1] - starts[0] > MAX_SPAN:
        return None
    feet = _exterior_poles(axis, across, starts, outlines, chunks, face=at)
    if not feet:
        return None
    offsets, points = zip(*feet)
    bases, stable = _footings(frame, elev, np.asarray(points), across, travel, road_z)
    return list(zip(offsets, bases)) if stable.all() else None


def fit_ground(frame, pavements, match, elev, chunks, faces, *, arm=False, fallback=True, depth=BEAM_DEPTH,
               _source_only=False):
    """Mount a French guide on stable verges of its directed carriageway."""
    _, fid, near, travel, width = match
    at = near[6]
    across = np.array([travel[1], -travel[0]])
    axis = at + depth*travel
    outlines = exitsigns._outlines(pavements) if _source_only else frsignsurface.outlines(pavements, at)
    reaches = (-faces[0], faces[1])
    cap = max(32., max(width / 2., *reaches) + POLE_SEARCH_M + 2.)
    adjacent, opposing = [], []
    edges = (-width/2., width/2.)
    parent = fid.split('~lanes', 1)[0]
    for i in exitsigns._near_rows(pavements, at, cap):
        other, spec, _, _ = pavements[i]
        spans = exitsigns._spans(outlines[i], at, travel, across)
        if other.split('~lanes', 1)[0] == parent:
            for lo, hi in spans:
                if lo <= 0. <= hi:
                    edges = min(edges[0], lo), max(edges[1], hi)
            continue
        if spans and _opposing(pavements, i, at, travel):
            opposing.extend(spans)
        if not spec.link and spec.cls in (*exitsigns.MAIN_CLASSES, *exitsigns.EXPRESSWAY_CLASSES):
            # An access lane can pass beneath the beam when its clearance and
            # both foundations fit. A separate main carriageway sets the limit.
            adjacent.extend(spans)
    # A painted auxiliary lane can be wider than its source centreline. Start
    # outside the solved edge while retaining the original lane and median tests.
    original_edges = edges
    welded = []
    for poly in outlines[len(pavements):]:
        for lo, hi in exitsigns._spans(poly, at, travel, across):
            welded.append((lo, hi))
            if lo <= 0. <= hi:
                edges = min(edges[0], lo), max(edges[1], hi)
    footings, limits = [], []
    road_z = exitsigns._ground_z(frame, elev, at)
    if not np.isfinite(road_z):
        return None
    for side, edge, reach in zip((-1., 1.), (-edges[0], edges[1]), reaches):
        spans = adjacent if side > 0. else [(-hi, -lo) for lo, hi in adjacent]
        limit = min((lo for lo, _hi in spans if lo >= edge-.25), default=float('inf'))
        limits.append(limit)
        median = min((-hi for _lo, hi in opposing if -hi >= edge-.25), default=float('inf')) if side < 0 else float('inf')
        if median > limit:
            median = float('inf')  # intervening pavement
        # A cantilever has no median footing. Its arm can overhang an
        # adjacent ramp if _span_road_z verifies the entire underside.
        first = max(edge+POLE_GAP, reach+.50)
        stop = min(first+POLE_SEARCH_M, min(limit, median)-POLE_GAP)
        candidates = side*np.arange(first, stop+1e-6, .25)
        candidates = [(off, point) for off in candidates if _median_free(abs(off), edge, median)
                      and exitsigns._clear(point := axis+across*off, POLE_GAP, outlines)
                      and exitsigns._clear(at+across*off, POLE_GAP, outlines)
                      and not exitsigns._on_deck(point, chunks, 1.)]
        if candidates:
            offsets, points = zip(*candidates)
            bases, good = _footings(frame, elev, np.asarray(points), across, travel, road_z)
            if good.any():
                i = int(np.flatnonzero(good)[0])
                footings.append((offsets[i], float(bases[i])))
                continue
        footings.append(None)
    if edges != original_edges and not arm and (footings[1] is None or
            (footings[0] is None and (not fallback or footings[1][0]-faces[0]+.35 > ARM_MAX_M))):
        # Recovery only. A crossing rejected even on the source carriageway
        # must not displace an independently qualified direction at the fork.
        # With the source outlines there are no welded spans, so this is one
        # additional fit at most and its old footings are never emitted.
        if fit_ground(frame, pavements, match, elev, chunks, faces, fallback=fallback,
                      depth=depth, _source_only=True) is not None:
            outer = _outer_frame(frame, elev, at, axis, travel, across, road_z, outlines, chunks,
                                 edges, opposing, reaches, welded)
            if outer:
                footings = outer
    cantilever = arm or footings[0] is None
    if footings[1] is None or (cantilever and not (fallback or arm)):
        return None
    if cantilever:
        right, base = footings[1]
        left = faces[0] - .35
        if right-left > ARM_MAX_M or -left > limits[0]-.25:
            return None
        footings[0] = left, base
    offsets, bases = map(list, zip(*footings))
    if offsets[1] - offsets[0] > MAX_SPAN:
        return None
    pavement_z = throughsigns._span_road_z(frame, pavements, axis, travel, offsets, elev, chunks,
                                           extra=outlines[len(pavements):])
    if pavement_z is None or not np.isfinite(pavement_z):
        return None
    return offsets, bases, road_z, max(pavement_z, road_z)+ROAD_CLEARANCE, cantilever


def _motorway_refs(source, sign):
    ref = source.get('main_tags', {}).get('ref', '')
    if ref:
        values = ref.split(';')
    else:
        values = [value for panel in sign['panels'] if not panel['exit']
                  for value in panel['label'].get('routes', ())]
    return {value for ref in values if re.fullmatch(r'A\d{1,4}[A-Z]?', value := ref.upper().replace(' ', ''))}


def _match(source, pavements, at, travel):
    found = throughsigns._candidate(pavements, at, travel, source['main_ids'], exact=True)
    if (found and found[2][2].cls == 'motorway' and found[2][2].oneway
            and found[0] < 1.5 and dnp.matmul(found[3], travel) > .985):
        return found


def _side_extent(sign, side):
    return max(side * panel['offset'] + panel['width'] / 2 for panel in sign['panels'])


def _exterior_poles(at, right, starts, polygons, chunks, *, face=None):
    poles = []
    for side, start in zip((-1, 1), starts):
        for step in (range(6) if face is None else np.arange(0., POLE_SEARCH_M+.01, .25)):
            offset = start + step * side
            point = at + offset * right
            if (exitsigns._clear(point, .65 if face is None else POLE_GAP, polygons)
                    and (face is None or exitsigns._clear(face+offset*right, POLE_GAP, polygons))
                    and not exitsigns._on_deck(point, chunks, 1.)):
                poles.append((offset, point))
                break
        else:
            return None
    return poles if poles[1][0] - poles[0][0] <= MAX_SPAN else None


def _join(frame, front, back, primary, secondary, first_rows, second_rows, elev, chunks):
    if not _motorway_refs(primary, front) & _motorway_refs(secondary, back):
        return None
    if set(primary['main_ids']) & set(secondary['main_ids']):
        return None
    xy = np.asarray(front['centre'][:2])
    travel = np.asarray(front['travel'])
    right = np.array([travel[1], -travel[0]])
    initial_lateral = dnp.matmul(np.asarray(back['centre'][:2]) - xy, right)
    first = _match(primary, first_rows, xy, travel)
    second = _match(secondary, second_rows, xy + initial_lateral * right, -travel)
    if first is None or second is None or (first[4] + second[4]) / 2 > abs(initial_lateral):
        return None
    if front.get('fr_deck') or back.get('fr_deck'):
        return None
    levels = _ground(frame, elev, np.array([first[2][6], second[2][6]]))
    if not np.isfinite(levels).all() or abs(levels[0]-levels[1]) > SHARED_LEVEL_MAX_M:
        return None
    lateral = float(dnp.matmul(second[2][6] - xy, right))
    # Offset the opposite board to the same cross-section while the road has
    # a matching, straight pavement within the lane-position tolerance above.
    starts = (min(front['poles'][0], lateral - back['poles'][1],
                  -_side_extent(front, -1) - 1., lateral - _side_extent(back, 1) - 1.),
              max(front['poles'][1], lateral - back['poles'][0],
                  _side_extent(front, 1) + 1., lateral + _side_extent(back, -1) + 1.))
    rows = first_rows if first_rows is second_rows else signroads.Pavements(
        [rows[i] for rows in (first_rows, second_rows) for i in exitsigns._near_rows(rows, xy, MAX_SPAN)])
    if rows is not first_rows:
        rows.welded = getattr(first_rows, 'welded', None)
    outlines = frsignsurface.outlines(rows, xy)
    poles = _exterior_poles(xy, right, starts, outlines, chunks)
    if not poles:
        return None
    offsets, points = zip(*poles)
    road_z = throughsigns._span_road_z(frame, rows, xy, travel, offsets, elev, chunks,
                                       extra=outlines[len(rows):])
    if road_z is None:
        return None
    bases, stable = _footings(frame, elev, np.asarray(points), right, travel, road_z)
    if not stable.all():
        return None
    bottom = max(front['bottom'], back['bottom'], road_z + 6., max(bases) + .6)
    # The same physical beam is behind both faces. Put each one on its own
    # side of that plane so the renderer can use its original pointing direction.
    front_xy = xy - BEAM_DEPTH * travel
    back_xy = xy + lateral * right + BEAM_DEPTH * travel
    reverse = dict(back, centre=[*back_xy, back['centre'][2]], travel=(-travel).tolist(), bottom=bottom)
    return dict(front, centre=[*front_xy, front['centre'][2]], bottom=bottom, poles=list(offsets),
                bases=bases.tolist(), fr_reverse=reverse)


def share_opposite(frame, signs, objects, contexts, elev, chunks):
    """Pair independently valid, close structures that can use both outer verges."""
    candidates = [s for s in signs if not s.get('distance') and not s.get('fr_support')
                  and all(p.get('fr_plan') and not p.get('fr_advance_plan') for p in s['panels'])]
    merged, used = {}, set()
    for i, front in enumerate(candidates):
        if id(front) in used:
            continue
        direction = np.asarray(front['travel'])
        at = np.asarray(front['centre'][:2])
        for back in candidates[i + 1:]:
            if id(back) in used or dnp.dot(direction, back['travel']) > -.985:
                continue
            delta = np.asarray(back['centre'][:2]) - at
            if not (-40. <= dnp.matmul(delta, np.array([direction[1], -direction[0]])) <= -8.
                    and abs(dnp.matmul(delta, direction)) <= MAX_STATION_GAP):
                continue
            primary = objects[front['id']]
            secondary = objects[back['id']]
            joined = _join(frame, front, back, primary.get('through', primary.get('exit')),
                           secondary.get('through', secondary.get('exit')), contexts[front['id']],
                           contexts[back['id']], elev, chunks)
            if joined is None:
                continue
            merged[id(front)] = joined
            used.add(id(back))
            break
    return [merged.get(id(sign), sign) for sign in signs if id(sign) not in used]
