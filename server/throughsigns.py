"""Mapped mainline destinations on generated overhead highway sign gantries.

Destination names are posted OSM labels, including control cities far down a
route. No nearest-city selection or route-endpoint guesses are involved. The
assemblies share the exit-sign mesh, materials, streaming and visibility switch.
"""
from collections import defaultdict
import hashlib
import json
import math
import re

import numpy as np
import dmath
import dnp

import exitsigns as signs

WAY_KEYS = tuple(dict.fromkeys(signs.WAY_KEYS + (
    'ref', 'direction', 'destination:direction',
    'destination:direction:forward', 'destination:direction:backward',
    'destination:lanes:forward', 'destination:lanes:backward',
    'destination:ref:lanes:forward', 'destination:ref:lanes:backward',
    'destination:distance', 'destination:distance:forward', 'destination:distance:backward',
    'int_ref',
)))
SPACING_M = 5000.
QUERY_MARGIN = signs.QUERY_MARGIN
CARDINALS = dict(N='NORTH', S='SOUTH', E='EAST', W='WEST')


def cardinal(value):
    value = str(value or '').strip().upper()
    for short, full in CARDINALS.items():
        if value in (short, short+'B', full, full+'BOUND'):
            return full
    return ''


def values(value):
    out = []
    for part in str(value or '').split(';'):
        part = ' '.join(''.join(c if c.isprintable() else ' ' for c in part).split())
        if part and part.casefold() not in {p.casefold() for p in out}:
            out.append(part[:96])
    return out


def _through_lanes(tags, get, suffix):
    """The contiguous lanes explicitly mapped as carrying this numbered route."""
    raw_names, raw_refs = get('destination:lanes'), get('destination:ref:lanes')
    if not raw_names or not raw_refs:
        return None
    names = [values(value) for value in raw_names.split('|')]
    refs = [{''.join(value.upper().split()) for value in values(raw)} for raw in raw_refs.split('|')]
    declared = tags.get('lanes'+suffix, tags.get('lanes', ''))
    if (len(names) != len(refs) or not 2 <= len(names) <= 5 or
            (declared and declared != str(len(names))) or any(not names_on_lane for names_on_lane in names)):
        return None
    route = {''.join(value.upper().split()) for value in values(tags.get('ref'))}
    national = {value for value in route if re.fullmatch(r'[AMNDT]\d{1,4}(?:[A-Z]|BIS|TER)?', value)}
    route.update(''.join(value.upper().split()) for value in values(tags.get('int_ref')))
    selected = [i for i, numbers in enumerate(refs) if national.intersection(numbers)]
    if (not selected or len(selected) == len(names) or selected[-1] - selected[0] + 1 != len(selected)
            or any(not refs[i].issubset(route) or names[i] != names[selected[0]] for i in selected)):
        return None
    destination = names[selected[0]]
    if (all(names_on_lane == destination for names_on_lane in names)
            or (get('destination') and values(get('destination')) != destination)):
        return None
    return destination, len(selected), len(names)


def label(tags, relations=(), *, allow_lane_groups=False, french=False):
    """One unambiguous destination block for a separated, directed mainline.

    Lane groups are usable when the route and destination are explicit on each selected lane.
    """
    direction = signs._direction(tags)
    if not direction or (tags.get('highway') not in signs.MAIN_CLASSES and not signs.is_expressway(tags)):
        return None
    suffix = ':backward' if direction < 0 else ':forward'
    def get(key):
        return tags.get(key+suffix, tags.get(key, ''))
    def common(key, fallback):
        raw = get(key+':lanes')
        if not raw:
            return values(fallback)
        lanes = [values(v) or values(fallback) for v in str(raw).split('|')]
        return lanes[0] if lanes and all(v == lanes[0] for v in lanes) else None
    names = common('destination', get('destination'))
    refs = common('destination:ref', get('destination:ref'))
    through_lanes = 0
    if not names or refs is None:
        mixed = _through_lanes(tags, get, suffix) if allow_lane_groups else None
        if mixed is None:
            return None
        names, through_lanes, total_lanes = mixed
    if any('|' in n for n in names):
        return None
    # ref describes this road; destination:ref is a fallback when it is unmapped.
    routes = values(tags.get('ref')) or refs
    directions = {cardinal(r.get('direction')) for r in relations
                  if r.get('role', '') not in ('forward', 'backward') or
                  r['role'] == ('forward' if direction > 0 else 'backward')}
    directions.discard('')
    posted = cardinal(get('destination:direction')) or cardinal(tags.get('direction'))
    if not posted and len(directions) == 1:
        posted = next(iter(directions))
    content = dict(ref='', names=names[:3], routes=routes[:3], direction=posted)
    if through_lanes:
        content['fr_through_lane_count'] = through_lanes
        content['fr_mapped_lane_count'] = total_lanes
    elif names == values(get('destination')):
        symbols = signs.destination_symbols(names, get('destination:symbol'))
        if symbols:
            content['symbols_by_name'] = symbols
    if len(names) > 3:
        content['fr_full_names'] = names[:6]
    # Optional explicit kilometre distances support French D61 confirmation
    # faces; missing/mixed units never turn into guessed distances.
    distances = [d.strip() for d in str(get('destination:distance') or '').split(';')]
    if (not through_lanes and len(distances) == len(names)
            and all(re.fullmatch(r'\d+(?:[.,]\d+)?(?:\s*km)?', d) for d in distances)):
        content['distances'] = [re.sub(r'\s*km$', '', d) for d in distances[:3]]
        if len(names) > 3:
            content['fr_full_distances'] = [re.sub(r'\s*km$', '', d) for d in distances[:6]]
    if tags.get('int_ref'):
        content['routes'] = list(dict.fromkeys(content['routes']+values(tags['int_ref'])))[:4]
    if french:
        import frrouteinfo
        import frsubstitution

        current = list(dict.fromkeys(values(tags.get('ref')) + values(tags.get('int_ref'))))
        if current:
            content['routes'] = current
        content = frrouteinfo.with_destination_refs(content, tags, direction)
        content = frsubstitution.with_source(content, tags, direction)
    return content


def annotate_exits(objects, relations=None):
    relations = relations or {}
    for obj in objects:
        extra = obj['ways'][0]
        # main_tags belongs to the way immediately upstream of this exit.
        extra['through_label'] = label(extra.get('main_tags', {}),
                                       relations.get(extra.get('main_id'), ()))


def index_records(main_ways, coords, exits=(), relations=None, *, allow_bridges=False, allow_lane_groups=False,
                  french=False):
    """Join contiguous equally labelled ways before choosing sparse sign stations.

    Station IDs and placement depend on the source corridor, never tile bounds.
    Only short local paths are retained per sign, keeping road context bounded.
    """
    relations = relations or {}
    edges, incoming, outgoing = [], defaultdict(list), defaultdict(list)
    exit_points = defaultdict(list)
    for obj in exits:
        extra = obj['ways'][0]
        path = np.asarray(extra.get('approach', ()), float)
        scale = [111320.*dmath.cos(math.radians(float(obj['lat']))), 111320.]
        length = dnp.norm(np.diff(path, axis=0)*scale, axis=1).sum() if len(path) > 1 else 0.
        if (extra.get('through_label') and length >= 825. and
                signs.sign_style(extra['label']) == 'exit'):
            for wid in extra.get('main_ids', ()):
                exit_points[wid].append([obj['lon'], obj['lat']])
    for wid, refs, tags in sorted(main_ways, key=lambda row: row[0]):
        if ((not allow_bridges and tags.get('bridge', 'no') not in ('no', 'false', '0', '')) or
                tags.get('tunnel', 'no') not in ('no', 'false', '0', '') or
                (allow_bridges and tags.get('covered', 'no') not in ('no', 'false', '0', '')) or
                tags.get('access') in ('private', 'no')):
            continue
        content = label(tags, relations.get(wid, ()), allow_lane_groups=allow_lane_groups, french=french)
        if content is None:
            continue
        path = refs[::-1] if signs._direction(tags) < 0 else refs
        signature = json.dumps(content, sort_keys=True)
        for a, b in zip(path[:-1], path[1:]):
            if a == b or a not in coords or b not in coords:
                continue
            i = len(edges)
            edges.append((a, b, wid, content, signature))
            outgoing[a].append(i)
            incoming[b].append(i)

    def next_edge(i):
        b = edges[i][1]
        choices = outgoing[b]
        return choices[0] if (len(choices) == 1 and len(incoming[b]) == 1 and
                              edges[choices[0]][4] == edges[i][4]) else None

    starts = [i for i, e in enumerate(edges)
              if len(incoming[e[0]]) != 1 or next_edge(incoming[e[0]][0]) != i]
    seen, out = set(), []
    # A labelled loop without a natural start still has one deterministic owner.
    for first in starts + list(range(len(edges))):
        if first in seen:
            continue
        chain, i = [], first
        while i is not None and i not in seen:
            seen.add(i)
            chain.append(i)
            i = next_edge(i)
        nodes = [edges[chain[0]][0]] + [edges[i][1] for i in chain]
        path = np.array([coords[n] for n in nodes], float)
        scale = np.array([111320.*dmath.cos(math.radians(float(path[:, 1].mean()))), 111320.])
        xy = (path-path[0])*scale
        arc = np.r_[0., np.cumsum(dnp.norm(np.diff(xy, axis=0), axis=1))]
        if arc[-1] < 60.:
            continue
        for station in np.arange(min(150., arc[-1]/2.), arc[-1]-10., SPACING_M):
            k = min(len(chain)-1, int(np.searchsorted(arc, station, side='right')-1))
            t = (station-arc[k])/max(arc[k+1]-arc[k], 1e-9)
            point = path[k]*(1.-t)+path[k+1]*t
            # Exit approaches receive their paired gantry at the half-mile station.
            # Suppress only the standalone sign on that same directed source way.
            wid = edges[chain[k]][2]
            if any(dnp.norm((np.asarray(p)-point)*scale) < 2000. for p in exit_points[wid]):
                continue
            # Keep only 80 m on each side even when a source way has long edges.
            start, end = max(0., station-80.), min(arc[-1], station+80.)
            def at(distance):
                j = min(len(chain)-1, int(np.searchsorted(arc, distance, side='right')-1))
                u = (distance-arc[j])/max(arc[j+1]-arc[j], 1e-9)
                return path[j]*(1.-u)+path[j+1]*u
            local = np.vstack([at(start), path[(arc > start) & (arc < end)], at(end)])
            lo = max(0, int(np.searchsorted(arc, start, side='right')-1))
            hi = min(len(chain), int(np.searchsorted(arc, end, side='left')))
            key = f'{nodes[0]}:{nodes[-1]}:{edges[first][4]}:{station:.3f}'
            nid = -(1 << 61)-int.from_bytes(hashlib.blake2b(key.encode(), digest_size=7).digest(), 'little')
            extra = dict(label=edges[first][3], approach=local.tolist(),
                         point=point.tolist(), main_ids=sorted({edges[j][2] for j in chain[lo:hi]}))
            out.append(dict(id=nid, lon=float(point[0]), lat=float(point[1]), tags={},
                            ways=[extra], kind='through'))
    return out


def source_pavements(frame, obj, context, left_hand=False):
    extra = obj.get('through', obj.get('exit'))
    return context.pavements(frame, np.asarray(extra['approach']), left_hand)


def _candidate(pavements, q, direction, ids, *, exact=False, classes=signs.MAIN_CLASSES, link=False):
    choices = []
    for i in signs._near_rows(pavements, q, 30.):
        row = pavements[i]
        fid, sp, line, width = row
        if bool(sp.link) != link or not sp.oneway or sp.cls not in classes:
            continue
        wid = signs._way_id(fid)
        is_deck = getattr(sp, 'deck', False)
        if (is_deck or exact or wid is not None) and not signs._way_matches(fid, sp, ids):
            continue
        near = signs._nearest(q, [row])
        if near is None or near[0] > 30.:
            continue
        if is_deck:
            from frsigndecks import MATCH_M

            if near[0] > MATCH_M:
                continue
        travel = near[7]*(sp.dir or 1)
        if dnp.matmul(travel, direction) >= .8:
            choices.append((near[0], fid, near, travel, width))
    return min(choices, key=lambda v: (v[0], v[1])) if choices else None


def match_source(pavements, point, source, at, ids, classes, *, exact=True, geometry=None):
    """Resolve a mapped approach after OSM way IDs change between data releases."""
    found = _candidate(pavements, point, at[7], ids, exact=exact, classes=classes)
    if found is not None:
        return found
    # Check a whole directed interval so a close ramp, crossing or parallel
    # carriageway cannot acquire another road's destination board.
    geometry = signs._station_data(source) if geometry is None else geometry
    _, lengths, arc = geometry
    segment, fraction = at[4:6]
    station = arc[segment] + fraction*lengths[segment]
    if min(station, arc[-1]-station) < 14.:
        return None
    samples = [signs._station(source, station+offset, geometry) for offset in (-14., -7., 7., 14.)]
    choices = []
    for i in signs._near_rows(pavements, point, 2.5):
        row = pavements[i]
        fid, spec, _, width = row
        if spec.cls not in classes or spec.link or not (spec.oneway and spec.dir):
            continue
        near = signs._nearest(point, [row])
        if near is None or near[0] > 2.5 or dnp.dot(near[7]*spec.dir, at[7]) < .96:
            continue
        for q, u, _ in samples:
            probe = signs._nearest(q, [row])
            if probe is None or probe[0] > 2.5 or dnp.dot(probe[7]*spec.dir, u) < .94:
                break
        else:
            choices.append((near[0], fid, near, near[7]*spec.dir, width))
    return choices[0] if len(choices) == 1 else None


def ground_continuations(pavements, match):
    """Nearby ground runs that meet the end of this generated carriageway's deck."""
    _, fid, near, direction, _ = match
    _, _, deck, profile, _, _, point, _ = near
    if not getattr(deck, 'deck', False):
        return []
    parent = fid.split('~lanes', 1)[0]
    out = []
    for i in signs._near_rows(pavements, point, 65.):
        row = pavements[i]
        name, spec, line, width = row
        if (name.split('~lanes', 1)[0] != parent or getattr(spec, 'deck', False)
                or spec.link or spec.dir != deck.dir):
            continue
        for deck_end, ground_end in ((0, -1), (-1, 0)):
            if dnp.norm(profile[deck_end, :2]-line[ground_end, :2]) > 2.5:
                continue
            geometry = signs._station_data(line)
            length = geometry[2][-1]
            for setback in (15., 22.):
                if length < setback:
                    continue
                x, _, _ = signs._station(line, setback if ground_end == 0 else length-setback, geometry)
                ground = signs._nearest(x[:2], [row])
                travel = ground[7]*spec.dir
                delta = ground[6]-point
                distance = float(dnp.norm(delta))
                if distance <= 58. and dnp.dot(travel, direction) >= .90:
                    key = (distance, float(dnp.dot(delta, direction)), name)
                    out.append((key, (ground[0], name, ground, travel, width)))
    return [found for _, found in sorted(out, key=lambda v: v[0])]


def dimensions(content):
    longest = max(signs.guide_width(n, .70) for n in content['names'])
    header = len(signs.route_symbols(content['routes']))*1.35
    if content.get('direction'):
        header += signs.guide_width(content['direction'],.35)+.3
    return min(10., max(5.8, longest+.9, header+.8)), 3.7+max(0, len(content['names'])-1)*.88


def _span_road_z(frame, pavements, at_xy, travel, offsets, elev, chunks, *, extra=()):
    """Highest pavement under a proposed shared beam, or None over a deck."""
    left, right = offsets
    across = np.array([travel[1], -travel[0]])
    if chunks:
        crossbeam = np.linspace(left, right, int(np.ceil(right-left))+1)
        if any(signs._on_deck(at_xy+across*x, chunks, .65) for x in crossbeam):
            return None
    samples = [0.]
    outlines = signs._outlines(pavements)
    near = signs._near_rows(pavements, at_xy, max(abs(left), abs(right)))
    for poly in [*(outlines[i] for i in near), *extra]:
        for lo, hi in signs._spans(poly, at_xy, travel, across):
            lo, hi = max(lo, left), min(hi, right)
            if hi > lo:
                samples.extend(np.linspace(lo, hi, int(np.ceil(hi-lo))+1))
    points = at_xy+np.asarray(samples)[:, None]*across
    lat, lon, _ = frame.enu_to_geodetic(points[:, 0], points[:, 1], 0.)
    return float(np.max(frame.geodetic_to_enu(lat, lon, elev(lat, lon))[2]))


def _assembly(frame, obj, pavements, q, direction, box, elev, chunks, content,
              exit_label=None, side=1, distance='', allow_outside=False, branch_panels=None, check_span=False,
              match=None, panel_offsets=False, single_carriageway=False):
    import signroads
    extra = obj.get('through', obj.get('exit'))
    expressway = any(panel.get('fr_expressway') for panel in branch_panels or ())
    classes = signs.MAIN_CLASSES + signs.EXPRESSWAY_CLASSES if expressway else signs.MAIN_CLASSES
    found = match if match is not None else _candidate(pavements, q, direction, extra['main_ids'],
            exact=expressway or extra.get('fr_bundled', False), classes=classes)
    if found is None:
        return None
    if expressway:
        import frmotorway_layout
        if not frmotorway_layout.divided_expressway(
                pavements, found, mapped=signs.is_expressway(extra.get('main_tags', {}))):
            return None
        check_span = True
    _, fid, near, travel, width = found
    _, _, sp, line, k, t, at_xy, _ = near
    elevated = getattr(sp, 'deck', False)
    x0, y0, x1, y1 = box
    if not allow_outside and not (x0 <= at_xy[0] < x1 and y0 <= at_xy[1] < y1):
        return None
    if not elevated and signs._on_deck(at_xy, chunks, 3.):
        return None
    right = np.array([travel[1], -travel[0]])
    cross = signroads.cross(line)
    edge = abs(dnp.matmul(cross[k]*(1.-t)+cross[k+1]*t, right))*width/2.
    lat, lon, _ = frame.enu_to_geodetic(float(at_xy[0]), float(at_xy[1]), 0.)
    import signstates
    state = str(signstates.states(lat, lon).item())
    if branch_panels is not None:
        panels = [dict(p) for p in branch_panels]
        if panels and all(p.get('fr_plan') for p in panels):
            import frhighwaysigns
            arranged = frhighwaysigns.finalize(dict(panels=panels, side=side, distance=distance))
            if arranged is None:
                return None
            panels = arranged['panels']
        elif not panel_offsets:
            total = sum(p['width'] for p in panels)+.4*(len(panels)-1)
            cursor = -total/2.
            for panel in panels:
                panel['offset'] = cursor+panel['width']/2.
                cursor += panel['width']+.4
    else:
        w, h = dimensions(content)
        panels = [dict(label=content, width=w, height=h, offset=0., exit=False)]
    if exit_label and branch_panels is None:
        ew, eh = signs.dimensions(exit_label, 'advance', state)
        panels[0]['offset'] = -side*(ew+.25)/2.
        panels.append(dict(label=exit_label, width=ew, height=eh,
                           offset=side*(w+.25)/2., exit=True))
        for panel in panels:
            panel['height'] = max(h, eh)
    guide = all(p.get('fr_plan') for p in panels)
    left = min(p['offset']-p['width']/2 for p in panels)
    face_right = max(p['offset']+p['width']/2 for p in panels)
    if heads := [x for p in panels for x in p.get('fr_lane_positions', ())]:
        left = min(left, min(heads)-.56)
        face_right = max(face_right, max(heads)+.56)
    if elevated:
        import frsigndecks

        height = max(p['height'] for p in panels)
        support = frsigndecks.supports(found, chunks, height, span=(left, face_right))
        cantilever = False
        if support is None and all(p.get('fr_plan') and not p.get('exit') for p in panels):
            # An adjacent deck can obstruct the inner column while the
            # shorter right-hand arm stays wholly on this carriageway.
            support = frsigndecks.supports(found, chunks, height, side=1, span=(left-.35, face_right))
            cantilever = support is not None
        if support is None:
            return None
        offsets, bases, z, bottom = support
        if cantilever:
            if not 0. < offsets[0]-left+.35 <= 12. or face_right > offsets[0]+.5:
                return None
            offsets, bases = [left-.35, offsets[0]], [bases[0], bases[0]]
        elif left < offsets[0]-.5 or face_right > offsets[1]+.5:
            return None
        assembly = dict(id=obj['id'], kind='through', centre=[*map(float, at_xy), z], travel=travel.tolist(),
                        panels=panels, bottom=bottom, bases=bases, poles=offsets, side=side, distance=distance,
                        state=state, fr_pavement=fid, fr_deck=True)
        if cantilever:
            assembly['fr_support'] = 'cantilever'
        return assembly
    if guide:
        import frgantries

        arm = any(p.get('fr_support') == 'cantilever' for p in panels)
        support = frgantries.fit_ground(frame, pavements, found, elev, chunks, (left, face_right), arm=arm)
        if support is None:
            return None
        poles, bases, road_z, bottom, cantilever = support
        assembly = dict(id=obj['id'], kind='through', centre=[*map(float, at_xy), road_z],
                        travel=travel.tolist(), panels=panels, bottom=bottom, bases=bases,
                        poles=poles, side=side, distance=distance, state=state, fr_pavement=fid)
        if cantilever:
            assembly['fr_support'] = 'cantilever'
        return assembly
    extent = max(abs(p['offset'])+p['width']/2 for p in panels)
    polygons = signs._outlines(pavements)
    adjacent = []
    if single_carriageway:
        parent = fid.split('~lanes', 1)[0]
        for i in signs._near_rows(pavements, at_xy, max(edge+6., extent+1.)):
            # A lane-split feature and its fuller source ribbon can both be
            # present. They affect footing clearance but are one carriageway.
            if pavements[i][0].split('~lanes', 1)[0] != parent:
                adjacent.extend(signs._spans(polygons[i], at_xy, travel, right))
    poles = []
    for side_pole in (-1., 1.):
        reach = extent
        if panel_offsets or (panels and all(p.get('fr_plan') for p in panels)):
            reach = max(side_pole*p['offset']+p['width']/2 for p in panels)
        offset, limit = max(edge+2., reach+1.), float('inf')
        if single_carriageway:
            # Fit the inner post in the median when there is room, and stop
            # searching before the beam would reach a separate roadway.
            spans = adjacent if side_pole > 0. else [(-hi, -lo) for lo, hi in adjacent]
            limit = min((lo-.66 for lo, hi in spans if hi > 0.), default=max(edge+6., reach+1.))
            minimum = max(edge+.66, reach+1.)
            if limit < minimum:
                return None
            offset = min(offset, limit)
        for _ in range(45):
            if offset > limit:
                return None
            point = at_xy+right*(side_pole*offset)
            if signs._clear(point, .65, polygons) and not signs._on_deck(point, chunks, 1.):
                poles.append((side_pole*offset, point))
                break
            offset += .25 if single_carriageway else 1.
        else:
            return None
    if poles[1][0]-poles[0][0] > 60.:
        return None
    road_z = signs._ground_z(frame, elev, at_xy)
    bases = [signs._ground_z(frame, elev, point) for _, point in poles]
    # Entire underside clears the rendered carriageway; columns stand off pavement.
    pavement_z = road_z
    if check_span:
        pavement_z = _span_road_z(frame, pavements, at_xy, travel, [pole[0] for pole in poles], elev, chunks)
        if pavement_z is None:
            return None
    bottom = max(pavement_z+6., max(bases)+.6)
    result = dict(id=obj['id'], kind='through', centre=[*map(float, at_xy), road_z],
                travel=travel.tolist(), panels=panels, bottom=bottom, bases=bases,
                poles=[v[0] for v in poles], side=side, distance=distance,
                state=state)
    return result


def branches(frame, objects, panels, pavements, box, elev, chunks=()):
    """Distinct destinations at one directed junction, together above the approach."""
    import signlayout
    if len({signlayout.label_key(s['label']) for s in panels}) < 2:
        return None
    panels = sorted(panels, key=lambda s: (s['side'], signlayout.label_key(s['label']), s['id']))
    first = panels[0]
    q, travel = np.asarray(first['road_point']), np.asarray(first['travel'])
    if any(dnp.dot(s['travel'], travel) < .98 or dnp.norm(np.asarray(s['road_point'])-q) > 25.
           for s in panels):
        return None
    boards = [dict(label=s['label'], width=s['width'], height=s['height'], exit=True,
                   side=s['side'], kind=s['kind']) for s in panels]
    return _assembly(frame, objects[first['id']], pavements, q, travel, box, elev, chunks, None,
                     distance=first['distance'], allow_outside=True, branch_panels=boards)


def place(frame, objects, pavements, box, elev, chunks=(), mph=True, allow_outside=False):
    """Choose one station; allow an adjacent tile to check a roadside replacement.

    Unrelated tiles stop before support planning and elevation sampling.
    """
    out, seen = [], set()
    for obj in objects:
        if obj['id'] in seen:
            continue
        seen.add(obj['id'])
        extra = obj.get('through', obj.get('exit'))
        if extra is None:
            continue
        approach = signs._xy(frame, extra['approach'])
        end = signs._station(approach, 1e12)
        if end is None:
            continue
        content = extra.get('label') if 'through' in obj else extra.get('through_label')
        if 'exit' in obj and 'through_label' not in extra:
            content = label(extra.get('main_tags', {}))  # compatible legacy indexes
        if not content:
            continue
        if 'through' in obj:
            q = signs._xy(frame, [extra['point']])[0]
            direction = signs._nearest(q, [('', None, approach, 0.)])[7]
            result = _assembly(frame, obj, pavements, q, direction, box, elev, chunks, content)
        else:
            if signs.sign_style(extra['label']) != 'exit':
                continue
            distance, text = (804.672, '1/2 MILE') if mph else (500., '500 m')
            if end[2] < distance+20.:
                continue
            q, direction, _ = signs._station(approach, end[2]-distance)
            result = _assembly(frame, obj, pavements, q, direction, box, elev, chunks,
                               content, extra['label'], int(extra['side']), text, allow_outside)
        if result:
            out.append(result)
    return out


class Mesh(signs.Mesh):
    def bar(self, a, b, radius=.06):
        """A six-sided metal tube for diagonal lattice braces."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        axis = b-a
        norm = dnp.norm(axis)
        if norm < 1e-6:
            return
        axis /= norm
        up = np.array([0., 0., 1.]) if abs(axis[2]) < .9 else np.array([1., 0., 0.])
        u = np.cross(axis, up)
        u /= dnp.norm(u)
        v = np.cross(axis, u)
        ring = [radius*(u*dmath.cos(t)+v*dmath.sin(t)) for t in np.linspace(0, 2*math.pi, 7)]
        for p, q in zip(ring[:-1], ring[1:]):
            self.quad([a+p, a+q, b+q, b+p], 2)

    def up_arrow(self, y, bottom):
        self.rectangle(.16, bottom, .65, .081, 1, y)
        self.triangle([(.081,y-.34,bottom+.60),(.081,y+.34,bottom+.60),
                       (.081,y,bottom+1.02)], 1)

    def overhead(self, sign):
        self.centre = np.asarray(sign['centre'], float)
        travel = np.asarray(sign['travel'], float)
        self.face = np.r_[-travel, 0.]
        self.right = np.array([travel[1], -travel[0], 0.])
        bottom = sign['bottom']-self.centre[2]
        top = bottom+max(p['height'] for p in sign['panels'])
        beam = top-.55
        left, right = sign['poles']
        for y, base in zip(sign['poles'], sign['bases']):
            self.box((-.85,y-.18,base-self.centre[2]-.15),(-.49,y+.18,beam+.4),2)
        for x in (-.55, -1.15):
            for z in (beam-.4, beam+.4):
                self.bar((x,left,z),(x,right,z),.09)
        stations = np.linspace(left, right, max(2, int(math.ceil((right-left)/1.8))+1))
        for a, b in zip(stations[:-1], stations[1:]):
            for x in (-.55, -1.15):
                self.bar((x,a,beam-.4),(x,b,beam+.4))
                self.bar((x,a,beam+.4),(x,b,beam-.4))
            self.bar((-.55,a,beam+.4),(-1.15,a,beam+.4))
        self.bar((-.55,right,beam+.4),(-1.15,right,beam+.4))

        anchor = self.centre.copy()
        for panel in sign['panels']:
            self.centre = anchor+self.right*panel['offset']
            w, h, content = panel['width'], panel['height'], panel['label']
            if panel['exit']:
                panel_side = panel.get('side', sign['side'])
                # Reuse the established exit panel and tab layout without its posts.
                self.rounded_panel(w,bottom,h,0)
                if content['ref']:
                    tw = min(w, max(2.2, signs.guide_width('EXIT '+content['ref'], .36)+.5))
                    ty = panel_side*(w-tw)/2
                    self.rounded_panel(tw,bottom+h,.66,0,ty)
                    self.guide_text('EXIT '+content['ref'],ty,bottom+h+.16,.36,tw-.3)
                layout = signs.advance_layout(dict(label=content, width=w, height=h,
                    side=panel_side, kind=panel.get('kind', 'advance'), distance=sign['distance'], state=sign['state']))
                for row in layout['lines']:
                    self.guide_text(row['value'],row['y'],bottom+row['baseline'],row['height'],row['max_width'])
                for row in layout.get('directions', ()):
                    self.guide_text(row['value'],row['y'],bottom+row['baseline'],row['height'],row['max_width'])
                for route in layout['routes']:
                    self.route_shield(route,bottom)
                self.distance_text(layout['distance'],bottom,signs.portrait(sign['state']))
                if layout['arrow']:
                    self.arrow(layout['arrow_y'], bottom+layout['arrow_bottom'], panel_side < 0, layout['arrow_size'])
            else:
                self.rounded_panel(w,bottom,h,0)
                routes = signs.route_symbols(content['routes'], sign['state'])
                posted = content.get('direction', '')
                block_width = len(routes)*1.35+(signs.guide_width(posted,.35)+.3 if posted else 0.)
                cursor = -block_width/2.
                for route in routes:
                    self.route_shield(dict(**route, y=cursor+.6, bottom=bottom+h-1.1,
                                           width=1.2, height=.95))
                    cursor += 1.35
                if posted:
                    self.guide_text(posted,cursor+(block_width/2-cursor)/2,
                                    bottom+h-.76,.35,max(.1,block_width/2-cursor))
                for i, name in enumerate(content['names']):
                    self.guide_text(name,0.,bottom+h-2.-i*.88,.70,w-.8)
                self.up_arrow(0.,bottom+.25)
        self.centre = anchor


def build(exits, overheads, origin):
    mesh = Mesh(origin)
    for sign in exits:
        mesh.panel(sign)
    for sign in overheads:
        mesh.overhead(sign)
    return mesh.result()
