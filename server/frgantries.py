"""Shared overhead frames for nearby opposite directions of a French motorway."""
import re

import numpy as np
import dnp

import exitsigns
import signroads
import throughsigns

BEAM_DEPTH = .56
MAX_STATION_GAP = 25.
MAX_SPAN = 60.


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


def _exterior_poles(at, right, starts, polygons, chunks):
    poles = []
    for side, start in zip((-1, 1), starts):
        for step in range(6):
            offset = start + step * side
            point = at + offset * right
            if exitsigns._clear(point, .65, polygons) and not exitsigns._on_deck(point, chunks, 1.):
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
    lateral = float(dnp.matmul(second[2][6] - xy, right))
    # Offset the opposite board to the same cross-section while the road has
    # a matching, straight pavement within the lane-position tolerance above.
    starts = (min(front['poles'][0], lateral - back['poles'][1],
                  -_side_extent(front, -1) - 1., lateral - _side_extent(back, 1) - 1.),
              max(front['poles'][1], lateral - back['poles'][0],
                  _side_extent(front, 1) + 1., lateral + _side_extent(back, -1) + 1.))
    rows = first_rows if first_rows is second_rows else signroads.Pavements(
        [rows[i] for rows in (first_rows, second_rows) for i in exitsigns._near_rows(rows, xy, MAX_SPAN)])
    poles = _exterior_poles(xy, right, starts, exitsigns._outlines(rows), chunks)
    if not poles:
        return None
    offsets, points = zip(*poles)
    road_z = throughsigns._span_road_z(frame, rows, xy, travel, offsets, elev, chunks)
    if road_z is None:
        return None
    bases = [exitsigns._ground_z(frame, elev, p) for p in points]
    bottom = max(front['bottom'], back['bottom'], road_z + 6., max(bases) + .6)
    # The same physical beam is behind both faces. Put each one on its own
    # side of that plane so the renderer can use its original pointing direction.
    front_xy = xy - BEAM_DEPTH * travel
    back_xy = xy + lateral * right + BEAM_DEPTH * travel
    reverse = dict(back, centre=[*back_xy, back['centre'][2]], travel=(-travel).tolist(), bottom=bottom)
    return dict(front, centre=[*front_xy, front['centre'][2]], bottom=bottom, poles=list(offsets),
                bases=bases, fr_reverse=reverse)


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
