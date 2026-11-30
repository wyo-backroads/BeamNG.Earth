"""French motorway interchange notices and schematic advance diagrams."""
import re

import numpy as np

import dnp
import exitsigns
import frhighwaysigns
import frmotorway_layout
import frroadmesh
import frservices
import signlayout
import signmesh as sm
import signroads
import throughsigns


NOTICE_M = 3000
DIAGRAM_M = (2000, 1500, 1250)
QUERY_MARGIN_M = 3250.
ADJACENT_BRANCH_M = 320.
MAX_SEGMENTS = 16
EXIT_REF = re.compile(r'\d{1,3}(?:\s*(?:[a-z]|bis|ter))?', re.I)


def _label(content):
    content = frhighwaysigns.full_label(content)
    number = sm.clean(content.get('ref') or '', False)
    names = tuple(dict.fromkeys(name for raw in content.get('names', ()) if (name := sm.clean(raw))))
    return (tuple(frhighwaysigns.refs(content)), names, number if EXIT_REF.fullmatch(number) else '')


def _road_refs(extra):
    tags = extra.get('main_tags', {})
    return tuple(frhighwaysigns.refs({'routes': throughsigns.values(tags.get('ref')) +
                                                   throughsigns.values(tags.get('int_ref'))}))


def _motorway_branch(obj):
    extra = obj['exit']
    mapped = set(_road_refs(extra))
    return bool(any(ref.startswith('A') for ref in mapped)
                and any(ref.startswith('A') and ref not in mapped for ref in _label(extra['label'])[0]))


def _eligible(obj):
    extra = obj.get('exit')
    if not extra or extra.get('fr_advance_only_m') is not None:
        return False
    tags = extra.get('main_tags', {})
    return (bool(extra.get('ramp_id') and extra.get('main_ids') and len(extra.get('ramp', ())) >= 2
                 and len(extra.get('approach', ())) >= 2 and extra.get('side') in (-1, 1))
            and not frservices.names(extra['label'])
            and any(_label(extra['label']))
            and (not tags.get('highway') or tags['highway'] in exitsigns.MAIN_CLASSES
                 or exitsigns.is_expressway(tags)))


def _following(frame, first, second):
    a, b = first['exit'], second['exit']
    if not set(a['main_ids']).intersection(b['main_ids']):
        return None
    routes = set(_road_refs(a)), set(_road_refs(b))
    if all(routes) and not routes[0].intersection(routes[1]):
        return None
    path = exitsigns._xy(frame, b['approach'])
    point, travel, _ = exitsigns._station(exitsigns._xy(frame, a['approach']), 1e12)
    near = exitsigns._nearest(point, [('', None, path, 0.)])
    if near is None or near[0] > 6. or dnp.dot(travel, near[7]) < .93:
        return None
    remaining = float(dnp.norm(path[near[4]+1:] - np.vstack([near[6], path[near[4]+1:-1]]), axis=1).sum())
    return remaining if 25. < remaining <= ADJACENT_BRANCH_M else None


def _groups(frame, objects):
    groups = signlayout.groups(frame, [obj for obj in objects if _eligible(obj)])
    primary = {i for i, group in enumerate(groups) if any(_motorway_branch(obj) for obj in group)}
    consumed = set()
    for i in sorted(primary):
        group = groups[i]
        first = next(obj for obj in group if _motorway_branch(obj))
        later = [(gap, j) for j, other in enumerate(groups) if j not in primary and j not in consumed
                 and _label(other[0]['exit']['label'])[2]
                 and (gap := _following(frame, first, other[0])) is not None]
        if later:
            _, j = min(later)
            consumed.add(j)
            group = [*group, *groups[j]]
        yield first, group, True
    for i, group in enumerate(groups):
        if i not in primary and i not in consumed:
            yield group[0], group, False


def _lonlat(frame, points):
    lat, lon, _ = frame.enu_to_geodetic(*np.asarray(points)[:, :2].T, 0.)
    return np.column_stack((lon, lat))


def _local(frame, context, points, left_hand):
    return context.pavements(frame, _lonlat(frame, points), left_hand)


def _bridges(frame, context, point, left_hand, classes):
    """Bridge ribbons preserve approach mileage when they join two ground roads."""
    import roads

    if not hasattr(context, 'around'):
        return []
    data = context.around(_lonlat(frame, [point]))
    return [(signroads.feature_id(data, i), signroads.spec(spec, False, left_hand),
             np.column_stack((exitsigns._xy(frame, line), np.zeros(len(line)))), spec.width)
            for i, spec in enumerate(roads.bridge_specs(data))
            if spec is not None and spec.cls in classes and spec.oneway and spec.dir and not signroads.is_link(data, i)
            for line in roads.bridge_parts(data, i) if len(line) >= 2]


def _may_own(box, path, length, distances):
    for distance in distances:
        point, _, _ = exitsigns._station(path, length-distance)
        radius = max(0., distance-length) + 55.
        if box[0]-radius <= point[0] <= box[2]+radius and box[1]-radius <= point[1] <= box[3]+radius:
            return True
    return False


def _corridor_match(pavements, path, station, ids, classes=None, *, link=False):
    """Prefer exact ways and reconcile stale map IDs only along a unique matching path."""
    point, travel, length = exitsigns._station(path, station)
    candidates = []
    for i in exitsigns._near_rows(pavements, point, 12.):
        row = pavements[i]
        fid, spec, _, width = row
        if spec.link != link or not (spec.oneway and spec.dir) or (classes is not None and spec.cls not in classes):
            continue
        near = exitsigns._nearest(point, [row])
        if near is None or near[0] > 8. or dnp.dot(near[7]*spec.dir, travel) < .84:
            continue
        candidates.append((row, (near[0], fid, near, near[7]*spec.dir, width)))
    exact = [found for _, found in candidates if exitsigns._way_id(found[1]) in ids]
    if exact:
        return min(exact, key=lambda found: (found[0], found[1]))
    if length < 24.:
        return None
    at = min(length, max(0., station))
    samples = [exitsigns._station(path, s)[0] for s in np.linspace(max(0., at-27.), min(length, at+27.), 5)]
    fitted = [found for row, found in candidates if found[0] <= 2. and dnp.dot(found[3], travel) >= .96
              and all(exitsigns._nearest(p, [row])[0] <= 2. for p in samples)]
    return fitted[0] if len(fitted) == 1 else None


def _ramp_is_directed(frame, extra, pavements):
    path = exitsigns._xy(frame, extra['ramp'])
    end = exitsigns._station(path, 1e12)
    if end is None or end[2] < 15.:
        return False
    return bool(_corridor_match(pavements, path, min(43., end[2]*.65), (extra['ramp_id'],), link=True))


def _extend(frame, path, current_ids, classes, context, left_hand, target):
    """Walk unambiguous upstream rendered road ends from the indexed carriageway."""
    start, _, length = exitsigns._station(path, 0.)
    if length >= target + 20.:
        return path, current_ids
    rows = _local(frame, context, [start], left_hand)
    match = _corridor_match(rows, path, 0., current_ids, classes)
    if match is None:
        match = _corridor_match(_bridges(frame, context, start, left_hand, classes), path, 0., current_ids, classes)
    if match is None:
        return path, current_ids
    _, fid, (_, _, spec, line, i, _, foot, _), travel, _ = match
    previous = line[:i+1][::-1, :2] if spec.dir > 0 else line[i+1:, :2]
    upstream = [start]
    identity = lambda name, points: (name, *points[0, :2], *points[-1, :2])
    used = {identity(fid, line)}
    ids = set(current_ids)
    if wid := exitsigns._way_id(fid):
        ids.add(wid)
    reach = target + 35.

    def append(points):
        nonlocal length
        for point in points:
            delta = point - upstream[-1]
            run = float(dnp.norm(delta))
            if run < .02:
                continue
            step = min(run, reach-length)
            upstream.append(upstream[-1] + delta*(step/run))
            length += step
            if length >= reach - .001:
                break

    def connected(rows, end, heading):
        choices = []
        for candidate, spec, line, _ in rows:
            wid = exitsigns._way_id(candidate)
            if (wid is None or spec.cls not in classes or spec.link or not spec.oneway or not spec.dir
                    or len(line) < 2 or identity(candidate, line) in used):
                continue
            next_path = line[::-spec.dir, :2]
            join = float(dnp.norm(next_path[0]-end))
            if join > 2.:
                continue
            direction = next_path[1] - next_path[0]
            align = dnp.dot(direction, heading)/max(dnp.norm(direction), 1e-9)
            if align >= .82:
                choices.append((float(align), join, candidate, wid, line, next_path))
        return choices

    append(np.vstack((foot, previous)))
    heading = -travel
    for _ in range(MAX_SEGMENTS):
        if length >= reach - .001:
            break
        end = upstream[-1]
        if len(upstream) > 1:
            step = end - upstream[-2]
            if (distance := dnp.norm(step)) > .15:
                heading = step/distance
        candidates = connected(_local(frame, context, [end], left_hand), end, heading)
        if not candidates:
            candidates = connected(_bridges(frame, context, end, left_hand, classes), end, heading)
        candidates.sort(key=lambda row: (-row[0], row[1], row[2]))
        if not candidates or len(candidates) > 1 and candidates[0][0]-candidates[1][0] < .10:
            break
        _, _, fid, wid, line, next_path = candidates[0]
        used.add(identity(fid, line))
        ids.add(wid)
        append(next_path[1:])
    return np.vstack((upstream[:0:-1], path)) if len(upstream) > 1 else path, ids


def _station_sign(frame, obj, distance, dimensions, classes, context, left_hand, elev):
    from frtollsites import local_decks

    path = exitsigns._xy(frame, obj['exit']['approach'])
    _, _, length = exitsigns._station(path, 1e12)
    if length < distance + 20.:
        return None
    point, _, _ = exitsigns._station(path, length-distance)
    lon_lat = _lonlat(frame, [point])
    rows = context.pavements(frame, lon_lat, left_hand)
    match = _corridor_match(rows, path, length-distance, obj['exit']['main_ids'], classes)
    if match is None or (wid := exitsigns._way_id(match[1])) is None:
        return None
    obj = dict(obj, exit=dict(obj['exit'], main_ids=[wid]))
    decks = local_decks(frame, context, lon_lat)
    x, y = point
    signs = exitsigns.place(frame, [obj], (), (x-85., y-85., x+85., y+85.), elev, decks,
                            left_hand, False, pavements=rows, advance_only=True,
                            advance_stations=((distance, f'{distance} m'),), roadside_side=1,
                            profile=lambda *_: dimensions, ground_clearance=1.1, main_classes=classes)
    return signs[0] if signs else None


def _through(frame, extra, rows, terminal, travel, classes, labels):
    direct = extra.get('fr_through_label') or frmotorway_layout.through_content(extra)
    if direct and not direct.get('route_only'):
        routes, names, _ = _label(direct)
        return routes or _road_refs(extra), names
    ids = set(extra['main_ids'])
    if extra.get('fr_continuation_id'):
        ids.add(extra['fr_continuation_id'])
    match = throughsigns._candidate(rows, terminal, travel, ids, exact=True, classes=classes)
    posted = frmotorway_layout.mapped_through_label(frame, rows, match, labels) if match else None
    routes, names, _ = _label(posted) if posted else ((), (), '')
    return routes or _road_refs(extra), names


def placements(frame, objects, context, box, elev, chunks=(), left_hand=False, occupied=()):
    """Choose one 3000 m notice and one topology board on each eligible approach."""
    import euguardrails

    objects = tuple(objects)
    through_labels = frmotorway_layout.index_through_labels(objects)
    result = []
    for first, group, motorway in _groups(frame, objects):
        extra = first['exit']
        path = exitsigns._xy(frame, extra['approach'])
        terminal, travel, length = exitsigns._station(path, 1e12)
        stations = (NOTICE_M, *DIAGRAM_M) if motorway else DIAGRAM_M
        if not _may_own(box, path, length, stations):
            continue
        classes = (*exitsigns.MAIN_CLASSES, *exitsigns.EXPRESSWAY_CLASSES) if exitsigns.is_expressway(
            extra.get('main_tags', {})) else exitsigns.MAIN_CLASSES
        branches = []
        seen = set()
        rows = _local(frame, context, [*path[-2:], *(p for obj in group
                      for p in exitsigns._xy(frame, obj['exit']['ramp'])[:3])], left_hand)
        match = _corridor_match(rows, path, length, extra['main_ids'], classes)
        if match is None or motorway and match[2][2].cls != 'motorway':
            continue
        for obj in group:
            branch = obj['exit']
            rid = branch['ramp_id']
            if rid in seen or not _ramp_is_directed(frame, branch, rows):
                continue
            seen.add(rid)
            routes, names, number = _label(branch['label'])
            branches.append(dict(side=branch['side'], routes=routes, names=names, number=number, ramp_id=rid))
        if extra['ramp_id'] not in seen or len(branches) > 3:
            continue
        path, ways = _extend(frame, path, extra['main_ids'], classes, context, left_hand, max(stations))
        extended = dict(first, exit=dict(extra, approach=_lonlat(frame, path), main_ids=sorted(ways), fr_bundled=True))
        through = _through(frame, extra, rows, terminal, travel, classes, through_labels)
        for style, distances in (('D51', (NOTICE_M,) if motorway else ()), ('D42', DIAGRAM_M)):
            dimensions = _size(style, branches, through)
            for distance in distances:
                if sign := _station_sign(frame, extended, distance, dimensions, classes, context, left_hand, elev):
                    # Ownership follows the chosen full approach, including when the first viable sign is in another tile.
                    if (signlayout.owns(box, sign) and euguardrails.country_at(frame, sign['centre']) == 'FR'
                            and not exitsigns._on_deck(np.asarray(sign['road_point']), chunks, 2.)
                            and not exitsigns._on_deck(np.asarray(sign['centre'][:2]), chunks, sign['width']/2.+1.)
                            and not any(signlayout.overlap(sign, other) for other in (*occupied, *result))):
                        result.append(dict(sign, interchange=style, branches=branches, through=through))
                    break
    return result


def _row_height(branch):
    return .71 + .29 * min(3, len(branch['names'])) + (.34 if branch['number'] and branch['routes'] else 0.)


def _size(style, branches, through):
    if style == 'D51':
        return 3.95, 2.04
    columns = len({branch['side'] for branch in branches})
    names = [name for branch in branches for name in branch['names'][:3]]
    measured = max((sm.measure(name, 'fr_motorway')[0]*.25 for name in names), default=2.)
    width = min(6.8, max(4.5, (measured+.35)*(3.35 if columns == 2 else 1.85)))
    height = 1.42 + .26 * min(2, len(through[1])) + sum(_row_height(branch) for branch in branches)
    return width, height


def _text(mesh, value, x, z, width, cap, *, mixed=False, face_y=frroadmesh.BOARD_FACE_Y):
    font = 'din' if mixed else 'fr_motorway'
    mesh.text(value, z, face_y-sm.PRINT_GAP_M, cap, width, white=True, uppercase=not mixed,
              x_offset=x, font_key=font, centre_ink=True, printed=True)


def _routes(mesh, routes, x, z):
    routes = routes[:2]
    widths = [max(.66, sm.measure(ref, 'fr_motorway')[0]*.19+.23) for ref in routes]
    cursor = x - (sum(widths)+.08*(len(widths)-1))/2.
    anchor = mesh.offset.copy()
    for ref, width in zip(routes, widths):
        centre = cursor+width/2.
        mesh.offset = anchor+dnp.matmul(np.array([centre, 0., 0.]), mesh.axes)
        colour = frroadmesh.route_colour(ref)
        face_y = frhighwaysigns.INSET_FACE_Y
        frroadmesh.board(mesh, width, .32, z, sm.print_ink(colour), r=.026, body=False, face_y=face_y,
                         edge=sm.print_ink(sm.BLACK if colour in (sm.WHITE, sm.YELLOW) else sm.WHITE))
        mesh.text(ref[0]+' '+ref[1:], z, face_y-sm.PRINT_GAP_M, .18, width-.13,
                  white=colour not in (sm.WHITE, sm.YELLOW), font_key='fr_motorway',
                  centre_ink=True, printed=True)
        cursor += width+.08
    mesh.offset = anchor


def _direction_arrow(mesh, path, width=.145):
    y, paint = frhighwaysigns.LEGEND_Y, sm.print_ink(sm.WHITE)
    points = np.asarray(path, float)
    for i, (a, b) in enumerate(zip(points[:-1], points[1:])):
        axis = b-a
        direction = axis/max(dnp.norm(axis), 1e-9)
        normal = np.array([-direction[1], direction[0]])
        last = i == len(points)-2
        follower = b - direction * (.22 if last else -.02)
        edge = normal * (width/2.)
        mesh.face(paint, [(x, y, z) for x, z in (a-edge, follower-edge, follower+edge, a+edge)])
        if last:
            head = normal * (width*1.61)
            mesh.face(paint, [(x, y, z) for x, z in (follower-head, b, follower+head)])


def _notice(mesh, sign, bottom):
    width, height = sign['width'], sign['height']
    _text(mesh, 'ÉCHANGEUR', .61, bottom+height-.35, width-1.55, .37)
    motorway_routes = tuple(dict.fromkeys(ref for branch in sign['branches'] for ref in branch['routes']
                                         if ref.startswith('A')))
    _routes(mesh, motorway_routes, .61, bottom+1.14)
    destination = next((branch['names'][0] for branch in sign['branches'] if branch['names']
                        and any(ref in motorway_routes for ref in branch['routes'])), '')
    if destination:
        _text(mesh, destination, .61, bottom+.78, width-1.54, .23)
    _text(mesh, sign['distance'], .61, bottom+.36, width-1.54, .34, mixed=True)
    # Two carriageways and their overbridge form the motorway pictogram.
    y, paint = frhighwaysigns.LEGEND_Y, sm.print_ink(sm.WHITE)
    for shape in (
        ((-1.63, .48), (-1.48, .48), (-1.26, 1.67), (-1.35, 1.67)),
        ((-1.27, .48), (-1.12, .48), (-1.02, 1.67), (-1.11, 1.67)),
        ((-1.60, 1.23), (-.98, 1.23), (-.98, 1.34), (-1.60, 1.34)),
    ):
        mesh.face(paint, [(x, y, bottom+z) for x, z in shape])


def _diagram(mesh, sign, bottom):
    width, height = sign['width'], sign['height']
    routes, through_names = sign['through']
    branches = sign['branches']
    sides = {branch['side'] for branch in branches}
    trunk = -next(iter(sides))*width*.285 if len(sides) == 1 else 0.
    top = bottom+height
    _routes(mesh, routes, trunk, top-.30)
    for i, name in enumerate(through_names[:2]):
        _text(mesh, name, trunk, top-.59-i*.26, width*.55, .235)
    tip = top-.55-.26*min(2, len(through_names))
    _direction_arrow(mesh, [(trunk, bottom+.56), (trunk, tip)])
    _text(mesh, sign['distance'], 0., bottom+.27, width-.40, .28, mixed=True)
    row = bottom+.67
    same_side = len(sides) == 1
    for branch in branches:
        side = branch['side']
        height = _row_height(branch)
        label_x = side*width*(.20 if same_side else .327)
        label_width = width*(.46 if same_side else .30)
        arrow_x = side*width*(-.069 if same_side else .13)
        _direction_arrow(mesh, [(trunk, row+.11), (trunk+side*.24, row+.35), (arrow_x, row+.55)], .13)
        header = row+height-.17
        if number := branch['number']:
            frhighwaysigns.exit_badge(mesh, number, label_x, header)
            if branch['routes']:
                header -= .34
        if branch['routes']:
            _routes(mesh, branch['routes'], label_x, header)
        for i, name in enumerate(branch['names'][:3]):
            _text(mesh, name, label_x, header-.32-.28*i, label_width, .245)
        row += height


def draw(mesh, sign):
    width, height = sign['width'], sign['height']
    bottom = sign['bottom']-sign['centre'][2]
    mesh.transform(sign['centre'], sign['travel'])
    frroadmesh.board(mesh, width, height, bottom+height/2, frhighwaysigns.BLUE, r=.09)
    for z in (bottom+.23, bottom+height-.25):
        mesh.box(sm.METAL, (0., .058, z), (width/2-.11, .034, .045))
    for off, ground in zip(sign['post_offsets'], sign['bases']):
        low = ground-sign['centre'][2]-.26
        high = bottom+height-.16
        mesh.box(sm.METAL, (off*width, .121, (high+low)/2), (.071, .076, (high-low)/2))
    (_notice if sign['interchange'] == 'D51' else _diagram)(mesh, sign, bottom)


def mesh(placed, origin):
    shape = sm.Mesh(origin)
    for sign in placed:
        draw(shape, sign)
    if shape.t:
        return (np.asarray(shape.p), np.asarray(shape.t), np.asarray(shape.uv), frhighwaysigns.MATERIALS,
                np.asarray(shape.tm))
    return None


def build(frame, objects, context, box, elev, chunks, left_hand, occupied, origin):
    return mesh(placements(frame, objects, context, box, elev, chunks, left_hand, occupied), origin)
