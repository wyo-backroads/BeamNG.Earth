"""Resolve guide-sign records and panel conflicts before assigning tile ownership."""
import numpy as np
import dnp

import exitsigns

MARGIN = 100.                 # contains neighbouring panels, supports and fallback moves


def label_key(label):
    norm = lambda s: ' '.join(str(s).upper().split())
    return (norm(label.get('ref', '')), tuple(sorted(norm(s) for s in label.get('names', ()))),
            tuple(sorted(norm(s) for s in label.get('routes', ()))), norm(label.get('direction', '')))


def groups(frame, objects):
    """Separate junctions/carriageways; collapse repeated records for the same branch.

    A common exit number alone is insufficient. The junction, incoming direction
    and incoming pavement must agree, including on opposite carriageways.
    """
    candidates = []
    for obj in objects:
        if not obj.get('exit'):
            continue
        path = exitsigns._xy(frame, obj['exit']['approach'])
        end = exitsigns._station(path, 1e12)
        if end is None:
            continue
        before = exitsigns._station(path, max(0., end[2]-50.))[0]
        candidates.append((obj, end[0], end[1], before, end[2]))
    # The longest source approach retains every available advance station.
    candidates.sort(key=lambda row: (-row[4], row[0]['id']))
    clusters = []
    def related(a, b):
        return (dnp.matmul(a[2], b[2]) > .98 and dnp.norm(a[1]-b[1]) < 25. and
                abs(float(dnp.matmul(a[3]-b[3], np.array([a[2][1], -a[2][0]])))) < 3.)
    for row in candidates:
        cluster = next((c for c in clusters if all(related(row, other) for other in c)), None)
        if cluster is None:
            clusters.append([row])
        else:
            cluster.append(row)
    out = []
    for cluster in clusters:
        seen, unique = set(), []
        for obj, *_ in cluster:
            extra = obj['exit']
            key = label_key(extra['label']), extra['side']
            if key not in seen:
                seen.add(key)
                unique.append(obj)
        out.append(unique)
    return out


def owns(box, sign):
    x, y = sign.get('fr_spacing_owner', sign['centre'])[:2]
    return box[0] <= x < box[2] and box[1] <= y < box[3]


def overlap(a, b, clearance=.5):
    """Panel envelopes, including exit tabs; use both local axes on a bend."""
    def extent(s):
        if 'panels' in s:
            return max(abs(p['offset'])+p['width']/2 for p in s['panels']), max(p['height'] for p in s['panels'])
        return s['width']/2, s['height']
    wa, ha = extent(a)
    wb, hb = extent(b)
    if a['bottom'] > b['bottom']+hb+.8 or b['bottom'] > a['bottom']+ha+.8:
        return False
    da, db = np.asarray(a['travel']), np.asarray(b['travel'])
    ra, rb = np.array([da[1], -da[0]]), np.array([db[1], -db[0]])
    delta = np.asarray(a['centre'][:2])-b['centre'][:2]
    for axis in (da, db, ra, rb):
        reach = wa*abs(dnp.matmul(ra, axis))+wb*abs(dnp.matmul(rb, axis))+.25*(abs(dnp.matmul(da, axis))+abs(dnp.matmul(db, axis)))+clearance
        if abs(dnp.matmul(delta, axis)) > reach:
            return False
    return True


def reading_conflict(a, b):
    """Two directional faces in the same view corridor, including across a tile edge.

    The anchor is the station on the approach, not the post. A road id may
    change at a lane split. Do not reserve the opposing carriageway, another
    level or a second road alongside it. Physical overlap is tested separately.
    """
    for s in (a, b):
        if (s.get('kind') not in ('decision', 'through', 'advance') or
                not ('panels' in s or 'interchange' in s or 'label' in s)
                or 'travel' not in s or 'centre' not in s):
            return False
    if dnp.dot(a['travel'], b['travel']) < .94:
        return False
    if abs(a['centre'][2] - b['centre'][2]) > 4.5:
        return False
    delta = np.asarray(a['centre'][:2]) - b['centre'][:2]
    road = (np.asarray(a.get('road_point', a['centre'])[:2]) -
            b.get('road_point', b['centre'])[:2])
    # Two seconds at 65 km/h. The full approach lead is handled by
    # the station planner. This is the minimum for separate assemblies.
    for s in (a, b):
        x, y = s['travel']
        if (abs(dnp.dot(road, (x, y))) >= 36. or abs(dnp.dot(road, (y, -x))) > 3.5
                or abs(dnp.dot(delta, (y, -x))) > 12.):
            return False
    return True


def _blocked(sign, others):
    # Advance boards can still be paired by advance_cantilevers. A pair
    # of separate unassigned final panels has no subsequent layout pass.
    final = sign.get('kind') == 'decision' and sign.get('french_shoulder')
    return any(overlap(sign, other) or (final and reading_conflict(sign, other)) for other in others)


def _compatible_branch_lanes(a, b):
    branches = {(label_key(panel['label']), panel.get('side', sign.get('side', 1)), panel['fr_plan']['branch_lanes'])
                for sign in (a, b) for panel in sign['panels'] if panel['exit']}
    # Independent arrow groups require separately known lane assignments.
    return len(branches) < 2 or not any(lanes for _, _, lanes in branches)


def _nearby_fork(a, b, forks):
    """A common decision can share a support before its faces overlap."""
    if (a['id'] not in forks or forks[a['id']] != forks.get(b['id'])
            or not a.get('fr_pavement') or a['fr_pavement'] != b.get('fr_pavement')
            or any(s.get('fr_support') == 'cantilever' for s in (a, b))):
        return False
    travel = np.asarray(a['travel'])
    lateral = np.array([travel[1], -travel[0]])
    delta = np.asarray(a['centre'][:2])-b['centre'][:2]
    if (dnp.dot(b['travel'], travel) <= .98 or abs(dnp.matmul(delta, lateral)) >= 3.
            or abs(dnp.matmul(delta, travel)) > 25.):
        return False
    return _compatible_branch_lanes(a, b)


def arrange(frame, roadside, overheads, contexts, objects, elev, chunks, *, forks=None):
    """One assembly per station; stagger residual roadside conflicts on clear ground.

    Input covers the tile plus MARGIN; ownership is deliberately tested afterwards.
    No labels are inferred. A panel with no safe position is omitted.
    """
    from frhighwaysigns import itinerary_refs
    import throughsigns
    overheads = sorted(overheads, key=lambda s: (s['centre'], s['id']))
    def board_key(panel, sign):
        itineraries = tuple(sorted(itinerary_refs(panel['label']))) if panel.get('fr_plan') and not panel['exit'] else ()
        return (label_key(panel['label']), panel.get('side', sign.get('side', 1)) if panel['exit'] else 0,
                panel.get('kind', 'advance'), itineraries)
    gantries = []
    for sign in overheads:
        signature = sign['distance'], tuple(board_key(p, sign) for p in sign['panels'])
        if any(signature == key and dnp.norm(np.asarray(sign['centre'])-other['centre']) < 25.
               and dnp.dot(sign['travel'], other['travel']) > .98
               and sign.get('fr_pavement') == other.get('fr_pavement') for key, other in gantries):
            continue
        collided = next((i for i, (_, other) in enumerate(gantries) if overlap(sign, other)), None)
        close = False
        if collided is None and forks:
            collided = next((i for i, (_, other) in enumerate(gantries) if _nearby_fork(sign, other, forks)), None)
            close = collided is not None
        if collided is not None:
            _, other = gantries[collided]
            travel = np.asarray(other['travel'])
            lateral = np.array([travel[1], -travel[0]])
            delta = np.asarray(sign['centre'][:2])-other['centre'][:2]
            panels, keys = [], set()
            compatible_distance = (sign['distance'] == other['distance'] or
                not any(p['exit'] for p in sign['panels']) or not any(p['exit'] for p in other['panels']))
            distance = other['distance'] if any(p['exit'] for p in other['panels']) else sign['distance']
            french_boards = bool(sign.get('fr_pavement') and other.get('fr_pavement'))
            same_pavement = (not french_boards or (sign['fr_pavement'] == other['fr_pavement']
                             and _compatible_branch_lanes(sign, other)))
            if (dnp.dot(sign['travel'], travel) > .98 and abs(dnp.matmul(delta, lateral)) < 3.
                    and compatible_distance and same_pavement):
                for assembly in (other, sign):
                    for p in assembly['panels']:
                        key = board_key(p, assembly)
                        if key not in keys:
                            keys.add(key)
                            panels.append(dict(p, side=p.get('side', assembly.get('side', 1))))
                panels.sort(key=lambda p: (p['offset'], board_key(p, other)))
            # Try combining compatible boards; otherwise move the assembly along
            # its approach and recheck both support locations and height.
            result = None
            shifts = [] if close else list(np.arange(8., 65., 8.))
            for shift in ([0.] if panels else []) + shifts:
                base = other if shift == 0 else sign
                q = np.asarray(base['centre'][:2])-np.asarray(base['travel'])*shift
                result = throughsigns._assembly(frame, objects[base['id']], contexts[base['id']], q,
                    np.asarray(base['travel']), (0., 0., 0., 0.), elev, chunks, None,
                    side=base.get('side', 1), distance=distance if shift == 0 else base['distance'], allow_outside=True,
                    branch_panels=panels if shift == 0 else [dict(p, side=p.get('side', sign.get('side', 1)))
                                                          for p in sign['panels']], check_span=french_boards and shift == 0)
                if result and not any(overlap(result, existing) for i, (_, existing) in enumerate(gantries)
                                      if not (shift == 0 and i == collided)):
                    if shift == 0:
                        gantries.pop(collided)
                    break
                result = None
            if result is None:
                if not close:
                    continue
            else:
                sign = result
                signature = sign['distance'], tuple(board_key(p, sign) for p in sign['panels'])
        gantries.append((signature, sign))
    fixed = [s for _, s in gantries]
    out = []
    for sign in sorted(roadside, key=lambda s: (s['id'], s['kind'], s['advance_m'])):
        # Small gore panels display only EXIT/ref and the arrow, not destination names.
        key = (sign['label']['ref'], sign['side']) if sign['kind'] == 'ramp' else label_key(sign['label'])
        if any(key == k and sign['kind'] == other['kind'] and sign['distance'] == other['distance']
               and sign['side'] == other['side'] and dnp.dot(sign['travel'], other['travel']) > .98
               and dnp.norm(np.asarray(sign['centre'])-other['centre']) < 25. for k, other in out):
            continue
        trial = sign
        if _blocked(trial, fixed):
            pavements = contexts[sign['id']]
            for shift in np.arange(8., 65., 8.):
                centre = np.asarray(sign['centre'][:2])-np.asarray(sign['travel'])*shift
                if (not exitsigns._clear(centre, sign['width']/2.+.5, exitsigns._outlines(pavements))
                        or exitsigns._on_deck(centre, chunks, sign['width']/2.+1.)):
                    continue
                source = objects[sign['id']]
                if sign['kind'] == 'confirmation':
                    source = dict(source, exit=dict(label=sign['label']))
                road_point = centre
                french = sign.get('french_shoulder', False)
                if 'ground_clearance' in sign or french:
                    # The French shoulder can climb a bank: moving a sign must
                    # still compare its face with road height, not bank height.
                    road_point = np.asarray(sign['road_point'])-np.asarray(sign['travel'])*shift
                if french:
                    near = exitsigns._nearest(road_point, [pavements[i] for i in
                        exitsigns._near_rows(pavements, road_point, 4.) if not pavements[i][1].link])
                    if near is None or near[0] > 4. or abs(dnp.dot(near[7], sign['travel'])) < .80:
                        continue
                    road_point = near[6]
                distance, metres = sign['distance'], sign['advance_m']
                if french and sign['kind'] == 'advance' and metres:
                    path = exitsigns._xy(frame, source['exit']['approach'])
                    at = exitsigns._nearest(road_point, [('', None, path, 0.)])
                    if at is None or at[0] > 5. or dnp.dot(at[7], sign['travel']) < .85:
                        continue
                    _, lengths, arc = exitsigns._station_data(path)
                    measured = round(float(arc[-1]-arc[at[4]]-at[5]*lengths[at[4]]))
                    distance = f'{measured:g} m'
                trial = exitsigns._make_sign(source, sign['kind'], centre,
                    np.asarray(sign['travel']), np.r_[road_point, 0. if french else exitsigns._ground_z(frame, elev, road_point)],
                    frame, elev, sign['side'], sign['width'], sign['height'],
                    distance, metres, sign['state'],
                    ground_clearance=sign.get('ground_clearance', 2.4), french_shoulder=french)
                if trial is None:
                    continue
                if french and sign['kind'] == 'advance' and metres:
                    trial['fr_nominal_m'] = metres
                    trial['advance_m'] = measured
                if 'mount_side' in sign:
                    trial['mount_side'] = sign['mount_side']
                if not _blocked(trial, fixed):
                    break
            else:
                continue
        out.append((key, trial))
        fixed.append(trial)
    return [s for _, s in out], [s for _, s in gantries]
