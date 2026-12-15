"""French motorway interchange notices and schematic advance diagrams."""
from functools import lru_cache
import gzip
import hashlib
import json
from pathlib import Path
import re

import numpy as np

import dnp
import exitsigns
import frdistanceboards
import frhighwaysigns
import frmotorway_layout
import frroadmesh
import frservices
import signlayout
import signmesh as sm
import signroads
import throughsigns


NOTICE_M = (3000, 2950, 3050, 2900, 3100, 2850, 3150, 2750, 2500, 2250)
DIAGRAM_M = (2000, 1500, 1250)
DIAGRAM_OFFSETS_M = (-75, 75, -150, 150)
DIAGRAM_STATIONS = tuple(distance+offset for distance in DIAGRAM_M for offset in (0, *DIAGRAM_OFFSETS_M))
QUERY_MARGIN_M = 3250.
ADJACENT_BRANCH_M = 320.
# Group close exits when the next standard one-kilometre advance can
# compete with the preceding final. Keep both in the same query halo.
SEQUENTIAL_M = min(1100., QUERY_MARGIN_M-max(DIAGRAM_STATIONS))
SIGHTLINE_M = 60.
PRINT_INSET_M = .20
THROUGH_SIDE = .27
THROUGH_CAP = .235
MAX_SEGMENTS = 16
EXIT_REF = re.compile(r'\d{1,3}(?:\s*(?:[a-z]|bis|ter))?', re.I)
DATA = Path(__file__).with_name('data') / 'fr_interchanges.json.gz'


@lru_cache(maxsize=1)
def _catalogue():
    try:
        raw = DATA.read_bytes()
        payload = json.loads(gzip.decompress(raw))
        if payload['format'] == 1:
            rows = [dict(point=(row['lon'], row['lat']), obj=row) for row in payload['supplemental']]
            return hashlib.sha256(raw).hexdigest()[:16], payload['targets'], frdistanceboards.Index(rows)
    except (OSError, ValueError, KeyError, TypeError, EOFError):
        pass
    return None, {}, frdistanceboards.Index(())


def version():
    return _catalogue()[0]


def _motorway_refs(value):
    return {ref for ref in frhighwaysigns.refs({'routes': throughsigns.values(value)}) if ref.startswith('A')}


def _objects(frame, box, records):
    """Keep explicit guide labels and enrich only the verified ramp at its directed origin."""
    _, targets, local = _catalogue()
    x0, y0, x1, y1 = box
    lon_lat = _lonlat(frame, [(x, y) for x in (x0-QUERY_MARGIN_M, x1+QUERY_MARGIN_M)
                             for y in (y0-QUERY_MARGIN_M, y1+QUERY_MARGIN_M)])
    west, south = lon_lat.min(axis=0)
    east, north = lon_lat.max(axis=0)
    seen = {obj['exit'].get('ramp_id') for obj in records if obj.get('exit')}
    candidates = [row['obj'] for row in local.query(west, south, east, north)
                  if row['obj']['exit']['ramp_id'] not in seen]
    for obj in (*records, *candidates):
        extra = obj.get('exit')
        target = targets.get(str(extra.get('ramp_id'))) if extra else None
        if target and not extra.get('fr_reference') and extra.get('ramp') and not _motorway_branch(obj):
            point, origin, route = target
            if (origin in _road_refs(extra) and
                    dnp.norm(np.diff(exitsigns._xy(frame, [point, extra['ramp'][0]]), axis=0)[0]) <= 35.):
                label = extra['label']
                label = dict(label, routes=[route, *label.get('routes', ())])
                obj = dict(obj, exit=dict(extra, label=label))
        yield frhighwaysigns.with_tourist_destinations(obj)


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
    return ({ref for ref in _label(extra['label'])[0] if ref.startswith('A') and ref not in mapped}
            if any(ref.startswith('A') for ref in mapped) else set())


def _eligible(obj):
    extra = obj.get('exit')
    if not extra or extra.get('fr_advance_only_m') is not None:
        return False
    tags = extra.get('main_tags', {})
    return (bool(extra.get('ramp_id') and extra.get('main_ids') and len(extra.get('ramp', ())) >= 2
                 and len(extra.get('approach', ())) >= 2 and extra.get('side') in (-1, 1))
            and (not frservices.names(extra['label']) or
                 bool(_label(extra['label'])[2] and set(extra['label'].get('names', ()))
                      - set(frservices.names(extra['label']))))
            and any(_label(extra['label']))
            and (not tags.get('highway') or tags['highway'] in exitsigns.MAIN_CLASSES
                 or exitsigns.is_expressway(tags)))


def _following(frame, first, second, limit=ADJACENT_BRANCH_M):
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
    return remaining if 25. < remaining <= limit else None


def _groups(frame, objects):
    groups = signlayout.groups(frame, [obj for obj in objects if _eligible(obj)])
    primary = {i: first for i, group in enumerate(groups)
               if (first := next((obj for obj in group if _motorway_branch(obj)), None)) is not None}
    consumed = set()
    for i, first in primary.items():
        group = groups[i]
        later = [(gap, j) for j, other in enumerate(groups) if j not in primary and j not in consumed
                 and _label(other[0]['exit']['label'])[2]
                 and (gap := _following(frame, first, other[0])) is not None]
        if later:
            _, j = min(later)
            consumed.add(j)
            group = [*group, *groups[j]]
        # A second ramp to the same motorway on the same approach still has its
        # own diagram, but the prior split already announces this interchange.
        routes = _motorway_branch(first)
        repeated = any(j != i and routes <= _motorway_branch(other)
                       and _following(frame, other, first) is not None for j, other in primary.items())
        yield first, group, not repeated
    # Pair only immediate successive numbered exits on a common directed
    # approach. Resolve a chain of three using the closest two exits, so
    # no exit number appears on two sequential warnings. Preserve finals.
    other_groups = {i: group for i, group in enumerate(groups) if i not in primary and i not in consumed}
    candidates = []
    for i, group in other_groups.items():
        first = group[0]
        number = _label(first['exit']['label'])[2]
        if len(group) != 1 or not number:
            continue
        later = [(gap, j) for j, other in enumerate(groups)
                 if j != i and (gap := _following(frame, first, other[0], SEQUENTIAL_M)) is not None]
        if not later:
            continue
        gap, j = min(later)
        if j not in other_groups or len(groups[j]) != 1:
            continue
        second = groups[j][0]
        other = _label(second['exit']['label'])[2]
        if other and number != other and first['exit']['side'] == second['exit']['side']:
            candidates.append((gap, first['id'], i, j))
    pairs = {}
    for _, _, i, j in sorted(candidates):
        if i not in consumed and j not in consumed:
            pairs[i] = groups[j]
            consumed.update((i, j))
    for i, group in other_groups.items():
        yield group[0], [*group, *pairs.get(i, ())], False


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


def _may_own(box, path, geometry, distances):
    length = float(geometry[2][-1])
    for distance in distances:
        point, _, _ = exitsigns._station(path, length-distance, geometry)
        radius = max(0., distance-length) + 55.
        if box[0]-radius <= point[0] <= box[2]+radius and box[1]-radius <= point[1] <= box[3]+radius:
            return True
    return False


def _corridor_match(pavements, path, station, ids, classes=None, *, link=False, geometry=None):
    """Prefer exact ways and reconcile stale map IDs only along a unique matching path."""
    if geometry is None:
        geometry = exitsigns._station_data(path)
    point, travel, length = exitsigns._station(path, station, geometry)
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
    samples = [exitsigns._station(path, s, geometry)[0] for s in np.linspace(max(0., at-27.), min(length, at+27.), 5)]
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
        # A valid endpoint connects within 2 m. Use the existing ribbon
        # bounds in a pavement neighbourhood to avoid checking distant roads.
        source = rows
        if getattr(rows, 'outlines', None):
            source = (rows[i] for i in exitsigns._near_rows(rows, end, 2.000001))
        for candidate, spec, line, _ in source:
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


def _station_sign(frame, obj, approach, distance, dimensions, classes, context, left_hand, elev, noise=None):
    from frtollsites import local_decks

    path, geometry = approach
    length = float(geometry[2][-1])
    if length < distance + 20.:
        return None
    point, _, _ = exitsigns._station(path, length-distance, geometry)
    lon_lat = _lonlat(frame, [point])
    rows = context.pavements(frame, lon_lat, left_hand)
    match = _corridor_match(rows, path, length-distance, obj['exit']['main_ids'], classes, geometry=geometry)
    if match is None or (wid := exitsigns._way_id(match[1])) is None:
        return None
    obj = dict(obj, exit=dict(obj['exit'], main_ids=[wid]))
    decks = local_decks(frame, context, lon_lat)
    x, y = point
    visibility = {} if noise is None else dict(sign_clear=lambda sign: noise.clear(sign, rows))
    signs = exitsigns.place(frame, [obj], (), (x-85., y-85., x+85., y+85.), elev, decks,
                            left_hand, False, pavements=rows, advance_only=True,
                            advance_stations=((distance, f'{distance} m'),), roadside_side=1,
                            profile=lambda *_: dimensions, ground_clearance=1.1, main_classes=classes,
                            french_shoulder=True, **visibility)
    return signs[0] if signs else None


def _through(frame, extra, rows, terminal, travel, classes, labels):
    content = extra.get('fr_through_label') or frmotorway_layout.through_content(extra)
    if not content or content.get('route_only'):
        ids = set(extra['main_ids'])
        if extra.get('fr_continuation_id'):
            ids.add(extra['fr_continuation_id'])
        match = throughsigns._candidate(rows, terminal, travel, ids, exact=True, classes=classes)
        content = frmotorway_layout.mapped_through_label(frame, rows, match, labels) if match else None
    return content or {}


def _sightline(sign, other):
    travel, forward = np.asarray(sign['travel']), np.asarray(other['travel'])
    if dnp.dot(travel, forward) < .93:
        return False
    delta = np.asarray(sign['centre'][:2]) - other['centre'][:2]
    return (abs(dnp.dot(delta, travel)) < SIGHTLINE_M
            and abs(dnp.dot(delta, [travel[1], -travel[0]])) < 12.)


def _place_style(frame, obj, approach, style, distances, dimensions, classes, context, elev, left_hand,
                 occupied, accepted, noise):
    from dem import DemUnavailable
    import euguardrails
    import revisit

    def trial(distance):
        try:
            return _station_sign(frame, obj, approach, distance, dimensions, classes, context, left_hand, elev, noise)
        except DemUnavailable:
            revisit.fault(here=True)
            return None

    def clear(sign):
        return (euguardrails.country_at(frame, sign['centre']) == 'FR'
                and not any(signlayout.overlap(sign, other) or signlayout.reading_conflict(sign, other)
                            for other in occupied)
                and not any(signlayout.overlap(sign, other) or _sightline(sign, other) for other in accepted))

    for distance in distances:
        sign = trial(distance)
        if sign and clear(sign):
            return sign
        if style in ('D42', 'D51d') and (sign is not None or noise is not None):
            for offset in DIAGRAM_OFFSETS_M:
                if (alternate := trial(distance+offset)) and clear(alternate):
                    return alternate
    return None


def placements(frame, objects, context, box, elev, chunks=(), left_hand=False, occupied=(), *, noise=None):
    """Choose one measured notice and one topology board on each eligible approach."""
    objects = tuple(_objects(frame, box, tuple(objects)))
    through_labels = frmotorway_layout.index_through_labels(objects)
    result = []
    area = np.asarray(box) + np.array([-1., -1., 1., 1.]) * (SIGHTLINE_M + 10.)
    for first, group, motorway in _groups(frame, objects):
        extra = first['exit']
        path = exitsigns._xy(frame, extra['approach'])
        geometry = exitsigns._station_data(path)
        terminal, travel, length = exitsigns._station(path, 1e12, geometry)
        stations = (*NOTICE_M, *DIAGRAM_STATIONS) if motorway else DIAGRAM_STATIONS
        if not _may_own(area, path, geometry, stations):
            continue
        classes = (*exitsigns.MAIN_CLASSES, *exitsigns.EXPRESSWAY_CLASSES) if exitsigns.is_expressway(
            extra.get('main_tags', {})) else exitsigns.MAIN_CLASSES
        branches = []
        seen = set()
        rows = _local(frame, context, [*path[-2:], *(p for obj in group
                      for p in exitsigns._xy(frame, obj['exit']['ramp'])[:3])], left_hand)
        match = _corridor_match(rows, path, length, extra['main_ids'], classes, geometry=geometry)
        if match is None or motorway and match[2][2].cls != 'motorway':
            continue
        for obj in group:
            branch = obj['exit']
            rid = branch['ramp_id']
            if rid in seen or not _ramp_is_directed(frame, branch, rows):
                continue
            seen.add(rid)
            routes, names, number = _label(branch['label'])
            motorways = tuple(ref for ref in routes if ref.startswith('A') and ref not in _road_refs(branch))
            branches.append(dict(side=branch['side'], routes=routes, motorways=motorways, names=names,
                                 number=number, ramp_id=rid,
                                 tourist={sm.clean(name) for name in frhighwaysigns.tourist_names(branch['label'])}))
        if extra['ramp_id'] not in seen or len(branches) > 3:
            continue
        sequential = (not motorway and len(branches) == 2 and len({b['number'] for b in branches}) == 2
                      and all(b['number'] for b in branches) and len(group) == 2
                      and _following(frame, first, group[1], SEQUENTIAL_M) is not None)
        path, ways = _extend(frame, path, extra['main_ids'], classes, context, left_hand, max(stations))
        extended = dict(first, exit=dict(extra, approach=_lonlat(frame, path), main_ids=sorted(ways), fr_bundled=True))
        projected = exitsigns._xy(frame, extended['exit']['approach'])
        approach = (projected, exitsigns._station_data(projected))
        through_label = _through(frame, extra, rows, terminal, travel, classes, through_labels)
        routes, names, _ = _label(through_label)
        through = routes or _road_refs(extra), names
        through_tourist = {sm.clean(name) for name in frhighwaysigns.tourist_names(through_label)}
        for style, distances in (('D51', NOTICE_M if motorway else ()), ('D42', DIAGRAM_M)):
            # The distance register is the directed lead to the first
            # exit, never the spacing between these two diversions.
            if sequential and style == 'D42':
                style = 'D51d'
            dimensions = _size(style, branches, through)
            if sign := _place_style(frame, extended, approach, style, distances, dimensions, classes, context, elev, left_hand,
                                    occupied, result, noise):
                result.append(dict(sign, interchange=style, branches=branches, through=through,
                                   through_tourist=through_tourist))
    # Decide which signs can be seen together before assigning any tile owner.
    return [sign for sign in result if signlayout.owns(box, sign)
            and not exitsigns._on_deck(np.asarray(sign['road_point']), chunks, 2.)
            and not exitsigns._on_deck(np.asarray(sign['centre'][:2]), chunks, sign['width']/2.+1.)]


def _row_height(branch):
    return (.71 + .29 * min(3, len(branch['names'])) + (.34 if branch['number'] and branch['routes'] else 0.)
            + (.58 if branch.get('toll') else 0.))


def _toll(mesh, x, z):
    anchor = mesh.offset
    mesh.offset = anchor+dnp.matmul(np.array([x, 0., 0.]), mesh.axes)
    frhighwaysigns.toll_inset(mesh, z)
    mesh.offset = anchor


def _size(style, branches, through, *, through_toll=False):
    if style == 'D51d':
        return 3.1, 3.25
    if style == 'D51':
        return 3.95, 2.04
    columns = len({branch['side'] for branch in branches})
    names = [name for branch in branches for name in branch['names'][:3]]
    measured = max((sm.measure(name, 'fr_motorway')[0]*.25 for name in names), default=2.)
    through_ink = max((sm.measure(name, 'fr_motorway')[0]*THROUGH_CAP for name in through[1][:2]), default=0.)
    through_column = 1. - 2.*THROUGH_SIDE if columns == 1 else .55
    width = min(6.8, max(4.5, (measured+.35)*(3.35 if columns == 2 else 1.85),
                         (through_ink+2.*PRINT_INSET_M)/through_column))
    height = 1.42 + .26 * min(2, len(through[1])) + sum(_row_height(branch) for branch in branches)
    if through_toll or any(b.get('toll') for b in branches):
        width = max(width, 5.)
    return width, height+(.58 if through_toll else 0.)


def _text(mesh, value, x, z, width, cap, *, mixed=False, face_y=frroadmesh.BOARD_FACE_Y):
    font = 'din' if mixed else 'fr_motorway'
    mesh.text(value, z, face_y-sm.PRINT_GAP_M, cap, width, white=True, uppercase=not mixed,
              x_offset=x, font_key=font, centre_ink=True, printed=True)


def _direction_legend(mesh, value, x, z, width, cap, tourist):
    if value not in tourist:
        _text(mesh, value, x, z, width, cap)
        return
    cap = .155     # the inset sits inside the existing vertical legend pitch
    width = min(width, frhighwaysigns.legend_width(value, 'l1')*cap + .22)
    anchor = mesh.offset.copy()
    mesh.offset = anchor+dnp.matmul(np.array([x, 0., 0.]), mesh.axes)
    frroadmesh.board(mesh, width, .245, z, frhighwaysigns.BROWN, edge=frhighwaysigns.CREAM,
                     r=.040, body=False, face_y=frhighwaysigns.INSET_FACE_Y)
    frhighwaysigns.text(mesh, value, 0., z, cap, width-.18, colour='brown', y=frhighwaysigns.INSET_LEGEND_Y)
    mesh.offset = anchor


def _routes(mesh, routes, x, z, column=None):
    routes = routes[:2]
    widths = [max(.66, sm.measure(ref, 'fr_motorway')[0]*.19+.23) for ref in routes]
    span = sum(widths)+.08*max(0, len(widths)-1)
    scale = 1. if column is None else min(1., column/max(span, .01))
    cursor = x - span*scale/2.
    anchor = mesh.offset.copy()
    for ref, width in zip(routes, widths):
        width *= scale
        centre = cursor+width/2.
        mesh.offset = anchor+dnp.matmul(np.array([centre, 0., 0.]), mesh.axes)
        colour = frroadmesh.route_colour(ref)
        face_y = frhighwaysigns.INSET_FACE_Y
        frroadmesh.board(mesh, width, .32*scale, z, sm.print_ink(colour), r=.026, body=False, face_y=face_y,
                         edge=sm.print_ink(sm.BLACK if colour in (sm.WHITE, sm.YELLOW) else sm.WHITE))
        mesh.text(ref[0]+' '+ref[1:], z, face_y-sm.PRINT_GAP_M, .18*scale, width-.13*scale,
                  white=colour not in (sm.WHITE, sm.YELLOW), font_key='fr_motorway',
                  centre_ink=True, printed=True)
        cursor += width+.08*scale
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
    motorway_routes = tuple(dict.fromkeys(ref for branch in sign['branches'] for ref in branch['motorways']))
    _routes(mesh, motorway_routes, .61, bottom+1.14)
    first = next((branch for branch in sign['branches'] if branch['names']
                  and any(ref in motorway_routes for ref in branch['routes'])), None)
    if first:
        _direction_legend(mesh, first['names'][0], .61, bottom+.78, width-1.54, .23, first.get('tourist', ()))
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
    trunk = -next(iter(sides))*width*THROUGH_SIDE if len(sides) == 1 else 0.
    through_column = min(width*.55, width-2.*(abs(trunk)+PRINT_INSET_M))
    top = bottom+height
    _routes(mesh, routes, trunk, top-.30, through_column)
    for i, name in enumerate(through_names[:2]):
        _direction_legend(mesh, name, trunk, top-.59-i*.26, through_column, THROUGH_CAP,
                          sign.get('through_tourist', ()))
    tip = top-.55-.26*min(2, len(through_names))
    if sign.get('through_toll'):
        _toll(mesh, trunk, tip-.23)
        tip -= .58
    _direction_arrow(mesh, [(trunk, bottom+.56), (trunk, tip)])
    _text(mesh, sign['distance'], 0., bottom+.27, width-.40, .28, mixed=True)
    row = bottom+.67
    same_side = len(sides) == 1
    for branch in branches:
        side = branch['side']
        height = _row_height(branch)
        label_x = side*width*(.20 if same_side else .327)
        label_width = min(width*(.46 if same_side else .30), width-2.*(abs(label_x)+PRINT_INSET_M))
        # Cap the arm independently of label growth. Keep .22 m for
        # the head and clearance to the first glyph on narrow panels.
        reach = min(.83, max(.49, width*(.154 if same_side else .105)))
        arrow_x = trunk+side*reach
        _direction_arrow(mesh, [(trunk, row+.11), (trunk+side*.18, row+.33), (arrow_x, row+.50)], .13)
        header = row+height-.17
        if number := branch['number']:
            frhighwaysigns.exit_badge(mesh, number, label_x, header)
            if branch['routes']:
                header -= .34
        if branch['routes']:
            _routes(mesh, branch['routes'], label_x, header, label_width)
        for i, name in enumerate(branch['names'][:3]):
            _direction_legend(mesh, name, label_x, header-.32-.28*i, label_width, .245, branch.get('tourist', ()))
        if branch.get('toll'):
            _toll(mesh, label_x, header-.40-.28*min(3, len(branch['names'])))
        row += height


def _sequence(mesh, sign, bottom):
    # A single separate white warning face and distance register.
    width, height = sign['width'], sign['height']
    side = sign['branches'][0]['side']
    frroadmesh.board(mesh, width, height-.73, bottom+(height+.73)/2, sm.WHITE, r=.06)
    frroadmesh.board(mesh, width, .66, bottom+.33, sm.WHITE, r=.06)
    frhighwaysigns.text(mesh, sign['distance'], 0., bottom+.33, .31, width-.35)
    x = -side*.96
    ink = sm.print_ink(sm.BLACK)
    y = frhighwaysigns.LEGEND_Y
    mesh.face(ink, [(x+dx, y, bottom+z) for dx, z in ((-.12,.8),(.12,.8),(.12,3.04),(-.12,3.04))])
    for i, b in enumerate(sign['branches']):
        z = bottom+1.53+i
        frhighwaysigns.exit_badge(mesh, b['number'], side*.60, z)
        # D51d uses blunt stubs, not the pointed D42 branch arrow.
        points = [(0., -.56), (.66, -.16), (.71, .01), (.53, .05), (0., -.28)]
        mesh.face(ink, [(x+side*dx, y, z+dz) for dx, dz in points[::side]])


def direction_stack(through, through_toll, arm):
    """Non-assigned D30 family, IISR 5 arts. 83-2, 84. Separate route and turn bands.
    Unlike a Da30, neither arrow points down at a lane. Use the existing rail model.
    """
    records = []
    width = 3.25
    z = 0.
    for (routes, names), side, toll in (((arm['routes'], arm['names'][:3]), arm['side'], arm['toll']),
                                        ((through[0], through[1][:2]), 0, through_toll)):
        # Route shield, white lettering, direction arrow. Reserve a whole line
        # for a péage marker only when the underlying movement specifies it.
        ink = max((sm.measure(name, 'fr_motorway')[0]*.27 for name in names), default=0.)
        width = min(6.4, max(width, ink+1.25+(1.10 if routes else 0.)))
        height = max(1.08, .45+.34*max(1, len(names))+(.58 if toll else 0.))
        records.append(dict(bottom=z, top=z+height, routes=routes, names=names, side=side, toll=toll))
        z += height+.09
    return dict(panels=records, width=width, height=records[-1]['top'], body_height=records[-1]['top'])


def _direction_board(mesh, sign, bottom):
    stack = sign['fr_direction_stack']
    width = stack['width']
    frhighwaysigns.draw_advance_support(mesh, sign, [(stack, 0.)], bottom)
    # Put the diagonal arrow at the diverging edge, the upright on the other side.
    diverge = stack['panels'][0]['side']
    for panel in stack['panels']:
        z = bottom+(panel['bottom']+panel['top'])/2
        frroadmesh.board(mesh, width, panel['top']-panel['bottom'], z, frhighwaysigns.BLUE, r=.09)
        side = panel['side']
        edge = side or -diverge
        x = edge*(width/2-.54)
        _direction_arrow(mesh, [(x-side*.26, z-.31), (x+side*.26, z+.31)], .16)
        routes, names = panel['routes'], panel['names']
        if routes:
            chip = -edge*(width/2-.70) if names else -edge*.45
            _routes(mesh, routes, chip, z+(.29 if panel['toll'] and not names else 0.), 1.02)
        text_x = edge*.10 if routes else -edge*.48
        ink = width-1.25-(1.10 if routes else 0.)
        first = z+.17*(len(names)-1)+(.29 if panel['toll'] else 0.)
        for i, name in enumerate(names):
            _text(mesh, name, text_x, first-i*.34, ink, .27)
        if panel['toll']:
            _toll(mesh, text_x, bottom+panel['bottom']+.32)


def draw(mesh, sign):
    width, height = sign['width'], sign['height']
    bottom = sign['bottom']-sign['centre'][2]
    mesh.transform(sign['centre'], sign['travel'])
    if sign['interchange'] == 'D31':
        _direction_board(mesh, sign, bottom)
        return
    if sign['interchange'] == 'D51d':
        _sequence(mesh, sign, bottom)
    else:
        frroadmesh.board(mesh, width, height, bottom+height/2, frhighwaysigns.BLUE, r=.09)
    for z in (bottom+.23, bottom+height-.25):
        mesh.box(sm.METAL, (0., .058, z), (width/2-.11, .034, .045))
    for off, ground in zip(sign['post_offsets'], sign['bases']):
        low = ground-sign['centre'][2]-.26
        high = bottom+height-.16
        mesh.box(sm.METAL, (off*width, .121, (high+low)/2), (.071, .076, (high-low)/2))
    if sign['interchange'] != 'D51d':
        (_notice if sign['interchange'] == 'D51' else _diagram)(mesh, sign, bottom)


def mesh(placed, origin):
    shape = sm.Mesh(origin)
    shape.materials = frhighwaysigns.MATERIALS
    for sign in placed:
        draw(shape, sign)
    if shape.t:
        return (np.asarray(shape.p), np.asarray(shape.t), np.asarray(shape.uv), frhighwaysigns.MATERIALS,
                np.asarray(shape.tm))
    return None


def build(frame, objects, context, box, elev, chunks, left_hand, occupied, origin):
    return mesh(placements(frame, objects, context, box, elev, chunks, left_hand, occupied), origin)
