"""Single-post French direction stacks in the median of divided roads."""
import re

import numpy as np

import dnp
import euguardrails
import exitsigns
import frdistanceboards
import frhighwaysigns as signs
import frmotorway_layout as layout
import medians
import signlayout
import signmesh as sm
import throughsigns


EXIT_STATIONS_M = (190., 230., 150., 270.)
THROUGH_OFFSETS_M = (-65., 65., -45., 45.)
SAME_DIRECTION_M = 95.
SUPPORT_CLEARANCE_M = 2.
PANEL_BOTTOM_M = 3.35
SEARCH_PAD_M = SAME_DIRECTION_M + 40.
MOTORWAY = re.compile(r'A\s*\d{1,4}[A-Z]?$')


def _records(objects, frame, box):
    x0, y0, x1, y1 = box
    for obj in objects:
        through = obj.get('through')
        extra = through or obj.get('exit')
        if not extra or extra.get('fr_advance_only_m') is not None or not extra.get('main_ids'):
            continue
        label = extra['label'] if through else (extra.get('fr_through_label') or layout.through_content(extra))
        if not layout._has_destinations(label) or label.get('distances') or label.get('fr_full_distances'):
            continue
        path = np.asarray(extra.get('approach', ()), float)
        if len(path) < 2:
            continue
        point = through.get('point') if through else path[-1]
        if point is None:
            continue
        q = exitsigns._xy(frame, [point])[0]
        reach = SEARCH_PAD_M + (max(map(abs, THROUGH_OFFSETS_M)) if through else max(EXIT_STATIONS_M))
        if not (x0-reach <= q[0] <= x1+reach and y0-reach <= q[1] <= y1+reach):
            continue
        reviewed = bool(through and label.get('fr_median') is True)
        priority = 0 if reviewed else 1 if not through else 2
        yield priority, obj['id'], extra, path, q, signs.full_label(label)


def _stations(path, reference, priority):
    end = exitsigns._station(path, float('inf'))
    if end is None:
        return
    length = end[2]
    near = exitsigns._nearest(reference, [('', None, path, 0.)])
    if near is None or near[0] > 5.:
        return
    if priority == 0:
        yield near[6], near[7]
        return
    if priority == 1:
        offsets = [length-distance for distance in EXIT_STATIONS_M]
    else:
        k, t = near[4:6]
        arc = dnp.norm(np.diff(path[:k+2], axis=0), axis=1)
        here = float(arc[:-1].sum() + arc[-1]*t)
        offsets = [here+shift for shift in THROUGH_OFFSETS_M]
    for at in offsets:
        if 8. <= at <= length-8.:
            point, travel, _ = exitsigns._station(path, at)
            yield point, travel


def _match(pavements, extra, path, point, travel):
    tags = extra.get('main_tags', {})
    cls = tags.get('highway')
    mapped = exitsigns.is_expressway(tags)
    eligible = ('motorway', 'trunk')
    if mapped and cls in exitsigns.EXPRESSWAY_CLASSES:
        eligible += (cls,)
    if cls is not None and cls not in eligible:
        return None
    classes = (cls,) if cls else eligible
    found = throughsigns._candidate(pavements, point, travel, extra['main_ids'], exact=True, classes=classes)
    if found is not None and found[0] <= 6.:
        return found
    near = exitsigns._nearest(point, [('', None, path, 0.)])
    for kind in classes:
        found = frdistanceboards._match(pavements, {'class': kind, 'main_ids': extra['main_ids']}, point, path, near)
        if found is not None:
            return found
    return None


def _registers(label, spec):
    if label.get('fr_median') is True and label.get('fr_blocks'):
        return label
    supplied = bool(label.get('fr_blocks'))
    mixed = spec.cls != 'motorway' and not supplied and not label.get('colour')
    source = signs.registers(dict(label, fr_expressway=mixed or label.get('fr_expressway', False)),
                             directional=mixed)
    boards = []
    for block in source:
        names = block['names']
        symbols = block.get('symbols', ['']*len(names))
        badges = block.get('route_badges', ['']*len(names))
        lines = []
        for name, symbol, badge in zip(names, symbols, badges):
            if mixed and MOTORWAY.fullmatch(name):
                boards.append(dict(colour='blue', names=[name], symbols=[symbol]))
            else:
                lines.append((name, symbol, badge))
        for start in range(0, len(lines), 2):
            group = lines[start:start+2]
            names, symbols, badges = map(list, zip(*group))
            boards.append(dict(colour=block['colour'], names=names, symbols=symbols, route_badge=badges,
                               italic=block.get('italic', False), toll=block.get('toll', False)))
    # Sort route/major/local faces and retain the mapped order within each colour.
    rank = {'blue': 0, 'green': 1, 'white': 2, 'yellow': 3, 'brown': 4}
    return dict(label, fr_blocks=boards if supplied else sorted(boards, key=lambda b: rank[b['colour']]))


def _median(frame, pavements, found, width, elev, chunks, mapped):
    _, main_id, near, travel, road_width = found
    other = layout.opposing_carriageway(pavements, found)
    if other is None:
        return None
    separation, opposite_id, opposite, opposite_width = other
    specs = (near[2], opposite[2])
    if (not near[2].dir or min(road_width, opposite_width) < 7. or any(spec.sides for spec in specs)
            or (not mapped and near[2].cls != 'motorway' and any((spec.kmh or 90.) < 70. for spec in specs))):
        return None
    right = np.array([travel[1], -travel[0]])
    gap = separation-layout.lane_edge(near, road_width, right)-layout.lane_edge(opposite, opposite_width, right)
    if not 1.10 <= gap <= medians.MAX_GAP_M:
        return None
    result = layout.median_position(frame, pavements, near, other, road_width, right, width, elev, chunks)
    if result is None:
        return None
    centre, headroom = result
    # Crossovers and ramps cause openings in the guardrail. A pole belongs
    # behind a continuous median, even when it clears those pavements itself.
    outlines = exitsigns._outlines(pavements)
    for i in exitsigns._near_rows(pavements, centre, medians.OPENING_M):
        if pavements[i][0] not in (main_id, opposite_id) and not exitsigns._clear(
                centre, medians.OPENING_M, [outlines[i]]):
            return None
    base = exitsigns._ground_z(frame, elev, centre)
    road = max(exitsigns._ground_z(frame, elev, near[6]), exitsigns._ground_z(frame, elev, opposite[6]))
    if not np.isfinite([base, road]).all() or abs(road-base) > 2.:
        return None
    bottom = max(base, road)+PANEL_BOTTOM_M
    return centre, base, max(bottom, headroom) if headroom is not None else bottom


def _too_close(sign, other, same_direction):
    delta = np.asarray(sign['centre'][:2])-other['centre'][:2]
    distance = dnp.norm(delta)
    if other.get('kind') == 'median_direction':
        if distance < SUPPORT_CLEARANCE_M:
            return True
        travel = np.asarray(sign['travel'])
        right = np.array([travel[1], -travel[0]])
        if (same_direction and distance < SAME_DIRECTION_M and dnp.dot(travel, other['travel']) > .95
                and abs(dnp.dot(delta, right)) < 8.):
            return True
    if distance > 45.:
        return False
    travel = np.asarray(other['travel'])
    across = np.array([travel[1], -travel[0]])
    if 'poles' in other:
        posts = other['poles'] if other.get('fr_support') != 'cantilever' else other['poles'][-1:]
    elif arm := other.get('fr_advance_arm'):
        posts = [arm[k] for k in ('post', 'left_post') if k in arm]
    else:
        posts = [o*other['width'] for o in other.get('post_offsets', ())]
    if any(dnp.norm(delta-across*offset) < SUPPORT_CLEARANCE_M for offset in posts):
        return True
    return signlayout.overlap(sign, other)


def placements(frame, objects, context, box, elev, chunks=(), left_hand=False, occupied=()):
    """Add independent mainline direction faces and retain the normal exit assemblies."""
    if left_hand:
        return []
    x0, y0, x1, y1 = box
    area = (x0-SEARCH_PAD_M, y0-SEARCH_PAD_M, x1+SEARCH_PAD_M, y1+SEARCH_PAD_M)
    plans = []
    seen = set()
    for priority, oid, extra, path, reference, label in sorted(_records(objects, frame, box), key=lambda r: r[:2]):
        if oid in seen:
            continue
        seen.add(oid)
        xy = exitsigns._xy(frame, path)
        stations = list(_stations(xy, reference, priority))
        if not any(area[0] <= point[0] < area[2] and area[1] <= point[1] < area[3] for point, _ in stations):
            continue
        local = context.pavements(frame, path, left_hand)
        tags = extra.get('main_tags', {})
        for point, travel in stations:
            found = _match(local, extra, xy, point, travel)
            if found is None:
                continue
            face_label = _registers(label, found[2][2])
            face = signs.compose(face_label, roadside=True, confirmation=True)
            if face is None:
                continue
            located = _median(frame, local, found, face['width'], elev, chunks,
                              priority == 0 or exitsigns.is_expressway(tags))
            if located is None:
                continue
            centre, ground, bottom = located
            sign = dict(id=oid, kind='median_direction', centre=[*centre, ground], travel=found[3].tolist(),
                        bottom=bottom, width=face['width'], height=face['height'], label=face_label, plan=face,
                        post_offsets=(0.,), bases=(ground,), side=-1, road_point=found[2][6].tolist())
            if euguardrails.country_at(frame, sign['centre']) != 'FR':
                continue
            if any(_too_close(sign, o, True) for o in plans):
                break
            if any(_too_close(sign, o, False) for o in occupied):
                continue
            plans.append(sign)
            break
    return [sign for sign in plans if signlayout.owns(box, sign)]


def mesh(placements, origin):
    batch = sm.Mesh(origin)
    batch.materials = signs.MATERIALS
    for sign in placements:
        batch.transform(sign['centre'], sign['travel'])
        plan = sign['plan']
        bottom = sign['bottom']-sign['centre'][2]
        signs.draw(batch, plan, bottom=bottom)
        top = bottom+plan['body_height']-.08
        # Buried end and horizontal mounting straps keep every plate on one mast.
        batch.box(sm.METAL, (0., .19, (top-.28)/2), (.10, .095, (top+.28)/2))
        for plate in plan['panels']:
            z = bottom+(plate['bottom']+plate['top'])/2
            batch.box(sm.METAL, (0., .067, z), (min(.56, plan['width']*.24), .048, .042))
    if not batch.t:
        return None
    return np.asarray(batch.p), np.asarray(batch.t), np.asarray(batch.uv), signs.MATERIALS, np.asarray(batch.tm)
