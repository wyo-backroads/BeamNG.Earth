"""Audit the French directed motorway decisions from a checkout, with or without map tiles.

    python tools/audit_fr_decisions.py --route A89 --out inventory.json
    python tools/audit_fr_decisions.py --bbox 1.489 45.188 1.491 45.189 \
        --generated --cache CACHE --out audit.json --geojson audit.geojson

The default inventory is source evidence only. --generated invokes the actual sign
tile pipeline on cached roads, DEM and bridge chains, then checks the composed
panels and geometry in the output shape. Use --fetch to populate missing inputs.
Terrain comes from the offline road grader and shared bridge chain solver.
A lead shorter than --lead-seconds is a review flag, not a legal determination.
"""
import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
import unicodedata
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'server'))


def key(text):
    return re.sub('[^A-Z0-9]', '', unicodedata.normalize('NFKD', str(text)).upper())


def point(frame, xy):
    lat, lon, _ = frame.enu_to_geodetic(float(xy[0]), float(xy[1]), 0.)
    return [round(float(lon), 7), round(float(lat), 7)]


def approach_tiles(path, size):
    """Include tiles on both sides of seams, including those owning roadside signs."""
    import exitsigns
    geom = exitsigns._station_data(path)
    result = set()
    for s in np.linspace(0., geom[2][-1], int(math.ceil(geom[2][-1] / 12.)) + 1):
        x, y = exitsigns._station(path, s, geom)[0][:2]
        for a in (x - 24., x + 24.):
            for b in (y - 24., y + 24.):
                result.add((math.floor(a / size), math.floor(b / size)))
    return sorted(result)


def panels(sign):
    """Read the compositor output, including its actual arrow counts and direction."""
    import frhighwaysigns as fr
    if sign.get('interchange') == 'D31':
        return [dict(routes=list(p['routes']), names=list(p['names']), turn=p['side'], down=[],
                     toll=bool(p['toll'])) for p in sign['fr_direction_stack']['panels']]
    if sign.get('interchange') == 'D42':
        refs, names = sign['through']
        return [dict(routes=list(refs), names=list(names[:2]), turn=0, down=[], toll=bool(sign.get('through_toll'))),
                *(dict(routes=list(b['routes']), names=list(b['names'][:3]), turn=b['side'], down=[], toll=bool(b.get('toll')))
                  for b in sign['branches'])]
    if 'panels' in sign:
        plans = [(p['fr_plan'], p['offset']) for p in sign['panels']]
    else:
        plans = [(p, 0.) for p, _ in fr.roadside_stacks(sign)]
    result = []
    for face_index, (plan, offset) in enumerate(plans):
        names, down, turn = [], [], None
        for part in plan['panels']:
            names.extend(part.get('names', ()))
            if part.get('entry_arrow') or part.get('exit_arrow'):
                turn = part.get('entry_arrow') or part['side']
            count = part.get('arrow_lanes', 0)
            for j in range(count):
                x = (part['lane_centres'][j] if 'lane_centres' in part else
                     plan['width'] * ((j + .5) / count - .5))
                down.append(round(offset + x, 2))
        face = dict(routes=plan['routes'], names=names, turn=turn, down=down, offset_m=round(offset, 2),
                    toll=any(part.get('toll', False) for part in plan['panels']))
        if 'panels' not in sign and sign['kind'] == 'advance':
            # A roadside advance board can carry an exit legend without
            # displaying a turn arrow. Read the served arm independently.
            source = sign if not face_index else sign['fr_advance_partners'][face_index-1]
            face['serves'] = source.get('side')
        result.append(face)
    return result


def check_faces(row, faces, lanes, width, final):
    """Compare direction and arrows with the split geometry, not with the generator's requested labels."""
    issues, covered = [], set()
    branches = row['branches']
    names = [{key(n) for n in b['names']} for b in branches]
    routes = [key(b['route']) for b in branches]
    arrows = 0
    # A diagonal arrow to a lane that begins after this station occupies
    # no current lane. A fork with assigned lanes is a different case.
    added_lane = row['kind'] == 'exit' and lanes and sum(len(f['down']) for f in faces) == lanes
    for face in faces:
        direction = face['turn']
        labels = {key(n) for n in face['names']}
        shields = {key(r) for r in face['routes']}
        if direction or face.get('serves'):
            index = int((direction or face['serves']) > 0)
        elif len(faces) == 2 and all('offset_m' in p for p in faces) and not any(p['turn'] for p in faces):
            index = int(face['offset_m'] > min(p['offset_m'] for p in faces))
        else:
            index = row['straight']
        other = 1 - index
        if (labels & (names[other] - names[index]) or
                routes[other] != routes[index] and routes[other] and routes[other] in shields and routes[index] not in shields):
            issues.append('contradictory_direction')
        if shields and routes[index] and routes[index] not in shields:
            issues.append('route_mismatch')
        if labels & (names[index] - names[other]) or routes[index] != routes[other] and routes[index] in shields:
            covered.add(index)
        if 'toll' in face and 'toll' in branches[index] and face['toll'] != branches[index]['toll']:
            issues.append('toll_mismatch')
        if not final:
            continue
        if direction and len(faces) == 2 and direction * face.get('offset_m', 0.) < 0.:
            issues.append('arrow_on_wrong_side')
        if direction and not added_lane or face['down']:
            arrows += len(face['down']) or int(branches[index].get('lanes') or 1)
        if lanes and width:
            for x in face['down']:
                if abs(x) >= width / 2:
                    issues.append('arrow_off_carriageway')
                elif not added_lane and len(faces) == 2 and lanes >= 2:
                    boundary = width * ((branches[0].get('lanes') or 1) / lanes - .5)
                    if (x >= boundary) != bool(index):
                        issues.append('arrow_over_wrong_branch')
    if final and len(faces) == 2:
        if lanes is None:
            issues.append('unknown_rendered_lanes')
        elif arrows != lanes:
            issues.append('lane_arrow_count')
    return sorted(set(issues)), sorted(covered)


def supports(frame, sign, pavements, match, chunks):
    """Replay the actual mount family, including advance arms and deck brackets."""
    import exitsigns
    import frgantries
    import frhighwaysigns
    import frsigndecks
    centre = np.asarray(sign['centre'][:2])
    travel = np.asarray(sign['travel'])
    right = np.array([travel[1], -travel[0]])
    arm = sign.get('fr_advance_arm')
    if 'panels' in sign:
        structure = frhighwaysigns.support_plan(sign)
        legs = structure['posts']
        depth = frgantries.BEAM_DEPTH
        panels = sign['panels']
        extent = min(p['offset']-p['width']/2 for p in panels), max(p['offset']+p['width']/2 for p in panels)
        height = max(p['height'] for p in panels)
    elif arm:
        depth = .39
        legs = [(arm['post'], arm['base'])]
        if 'left_post' in arm:
            legs.insert(0, (arm['left_post'], arm['left_base']))
        extent = -sign['width']/2., sign['width']/2.
        height = sign['height']
    else:
        depth = .121 if 'interchange' in sign else .10
        width = sign['width'] if 'interchange' in sign else frhighwaysigns.roadside_stacks(sign)[0][0]['width']
        legs = list(zip((off*width for off in sign.get('post_offsets', (-.32, .32))), sign['bases']))
    axis = centre + travel*depth
    posts = [x for x, _ in legs]
    points = [axis + right*x for x in posts]
    locations = []
    for xy, (_, base) in zip(points, legs):
        lat, lon, h = frame.enu_to_geodetic(*xy, base)
        locations.append([round(float(lon), 7), round(float(lat), 7), round(float(h), 2)])
    result = dict(posts_m=posts, locations=locations)
    if 'panels' not in sign and not arm:
        clear = bool(posts) and all(exitsigns._clear(p, .15, exitsigns._outlines(pavements))
                                    and not exitsigns._on_deck(p, chunks, .15) for p in points)
        return dict(result, clear=clear, mount='roadside')
    clearance = float(sign['bottom'] - sign['centre'][2])
    if sign.get('fr_deck'):
        # Deck brackets sit relative to the carriageway axis. The advance
        # panel itself can be offset over just the outside lane.
        shift = float(np.dot(centre-match[2][6], right))
        fit = frsigndecks.supports(match, chunks, height, side=1 if len(posts) == 1 else 0,
                                   span=[edge+shift for edge in extent])
        clear = fit is not None and np.allclose(np.array(posts)+shift, fit[0], atol=.02)
        if fit:
            clearance = float(sign['bottom'] - fit[2])
    else:
        clear = bool(posts) and all(exitsigns._clear(p, .35, exitsigns._outlines(pavements))
                                    and not exitsigns._on_deck(p, chunks, .35) for p in points)
    return dict(result, clear=bool(clear), clearance_m=round(clearance, 3),
                mount='cantilever' if len(posts) == 1 else 'gantry')


def same_pavement(sign, match, pavements, q):
    """A parent road and its paint slice can coincide at a section seam.

    Require both live centrelines at the support's road point. Different
    slices, unrelated IDs and mismatched decks remain independent.
    """
    import exitsigns
    import frrouteinfo
    expected = match[1]
    observed = sign.get('fr_pavement', expected)
    if observed == expected:
        return True
    if not isinstance(observed, str) or not isinstance(expected, str):
        return False
    section = frrouteinfo.SECTION.fullmatch(expected)
    if not section or section[1] != observed or np.linalg.norm(match[2][6] - q) > .5:
        return False
    parent = exitsigns._nearest(q, [p for p in pavements if p[0] == observed])
    return (parent is not None and parent[0] < .5 and parent[2].deck == match[2][2].deck
            and np.dot(parent[7], match[2][7]) > .98)


def inspect(frame, row, path, sign, pavements, chunks):
    import exitsigns
    import frentrygantries
    import throughsigns
    import frdecisions
    node, way = row['id'], row['way']
    feeder = sign.get('fr_feeder', 0)
    if feeder:
        if sign.get('fr_decision') != node or not 1 <= feeder <= len(row.get('feeders', ())):
            return None
        stem_length = exitsigns._station_data(path)[2][-1]
        row = dict(row, **row['feeders'][feeder-1])
        path = exitsigns._xy(frame, row['approach'])
    if sign.get('fr_decision', node) != node or sign['kind'] in ('confirmation', 'ramp'):
        return None
    q = np.asarray(sign.get('road_point', sign['centre'])[:2], float)
    gap, _, _, _, i, t, foot, travel = exitsigns._nearest(q, [('', None, path, 0.)])
    span = next((s for s in row['spans'] if s['start'] <= i < s['end']), None)
    explicit = sign.get('fr_decision') == node or sign['id'] == -way
    if not explicit and sign.get('branches'):
        targets = {b['way'] for b in row['branches']}
        if not any(b.get('ramp_id') in targets for b in sign['branches']):
            return None
    facing = np.dot(travel, sign['travel']) >= .8
    if not span or (not explicit and (gap > 8. or not facing)):
        return None
    arc = exitsigns._station_data(path)[2]
    lead = float(arc[-1] - arc[i] - t*(arc[i+1]-arc[i]))
    match = (frdecisions.pavement_match(pavements, foot, travel, span) if span.get('bidirectional')
             else throughsigns._candidate(pavements, foot, travel, (span['way'],), exact=True,
                                          classes=('motorway', 'trunk', 'primary'), link=span['link']))
    if not explicit and (not match or match[0] > 4. or not same_pavement(sign, match, pavements, q)):
        return None
    stage = sign.get('fr_stage', 'advance' if sign.get('distance') or 'interchange' in sign else 'final')
    faces = panels(sign)
    if not faces:
        return None
    issues, support, lanes, width = [], {}, None, None
    if not facing:
        issues.append('wrong_facing')
    if gap > 8. or (match and match[0] > 4.) or (match and not same_pavement(sign, match, pavements, q)):
        issues.append('wrong_pavement')
    if match:
        spec = match[2][2]
        lanes = frentrygantries._lane_count(match[2], span['way'])
        width = spec.drive_width or match[4]
        if lanes and spec.cls in ('motorway', 'trunk') and (spec.link or spec.cls == 'motorway'):
            import franceroads
            width, _ = franceroads.paint_layout(spec._replace(width=match[4], lanes=lanes))
        if lanes and (sign.get('fr_decision') or 'fr_entry_centres' in sign) and 'panels' in sign:
            actual = sorted(x for f in faces for x in f['down'])
            expected = [width*((j+.5)/lanes-.5) for j in range(lanes)]
            if 'fr_entry_centres' in sign:
                split = row['branches'][0]['lanes']
                expected = expected[split:] if row['straight'] else expected[:split]
            if len(actual) != len(expected) or not np.allclose(actual, expected, atol=.08):
                issues.append('arrow_lane_alignment')
        support = supports(frame, sign, pavements, match, chunks)
        if not support['clear']:
            issues.append('support_clearance')
        if support.get('clearance_m', 6.) < 5.99:
            issues.append('low_sign')
    else:
        issues.append('unverified_pavement')
    if abs(sign.get('fr_station_m', lead) - lead) > 5.:
        issues.append('station_mismatch')
    assigned = any(f['down'] for f in faces)
    directional = sign.get('interchange') == 'D31'
    later = frdecisions.later_exit(sign, row, lead)
    if later:
        # Retain the neighbouring board for spacing and support checks,
        # without treating its arrow as a direction for this earlier exit.
        problems, covered = [], []
    else:
        problems, covered = check_faces(row, faces, lanes, width, assigned or (stage == 'final' and not directional))
    if directional and (assigned or len(faces) != 2 or any(f.get('turn') is None for f in faces)):
        problems.append('invalid_directional_final')
    if feeder and lead <= stem_length:
        problems.append('feeder_on_shared_stem')
    return dict(id=sign['id'], stage=stage, feeder=feeder, family=sign.get('interchange', 'lane' if assigned else 'panel'),
                bearing_deg=round(math.degrees(math.atan2(*sign['travel'][:2])) % 360., 2), point=point(frame, sign['centre']), lead_m=round(lead, 1),
                source_way=span['way'], lanes=lanes, drive_width_m=width, deck=bool(sign.get('fr_deck')),
                support=support,
                **(dict(other_exit_way=-sign['id'], other_exit_distance_m=sign['advance_m']) if later else {}),
                faces=faces, covers=covered, issues=sorted(set(issues+problems)))


def tile(md, frame, row, path, tx, ty, elev, bridges, folder):
    """Watch one normal sign job. Never count halo predictions as rendered signs."""
    import cdae
    import frdecisions
    import frentrygantries
    import frhighwaysigns
    import frinterchange
    import frroadmesh
    import frsigndecks
    import signstream
    records, events, decks = [], [], []
    build, diagrams = frroadmesh.build_highways, frinterchange.mesh

    def record(planner):
        def wrapper(frame, context, box, elev, chunks=(), *args, **kwargs):
            decks[:] = chunks
            return planner(frame, context, box, elev, chunks, *args, **dict(kwargs, diagnostics=events))
        return wrapper

    def guides(exits, overheads, origin):
        result = build(exits, overheads, origin)
        if result:
            for sign in exits:
                records.append((sign, build, origin))
            for sign in overheads:
                if ready := frhighwaysigns.finalize(sign):
                    records.append((ready, build, origin))
        return result

    def schematic(signs, origin):
        result = diagrams(signs, origin)
        if result:
            records.extend((s, diagrams, origin) for s in signs if s.get('interchange') in ('D42', 'D31'))
        return result

    with ExitStack() as stack:
        for module in (frentrygantries, frdecisions):
            stack.enter_context(patch.object(module, 'placements', record(module.placements)))
        stack.enter_context(patch.object(frroadmesh, 'build_highways', guides))
        stack.enter_context(patch.object(frinterchange, 'mesh', schematic))
        manifest = signstream.build_tile(md, frame, 1, tx, ty, elev, folder, '/temp', mph=False, country='FR',
                                         bridges=lambda: bridges)
    if not manifest:
        raise ValueError('no generated sign tile')
    attempts = [e for e in events if e.get('id') == row['id'] or e.get('way') == row['way']]
    shape = Path(folder) / signstream.shape_files(1, tx, ty)['exits']
    if not records:
        return [], attempts
    context = md.highway_signs.context(None, None)
    points = [p for part in [row, *row.get('feeders', ())] for p in part['approach']]
    pavements = frsigndecks.pavements(context.pavements(frame, points), decks, links=True)
    def triangles(vertices, indices):
        return Counter(tri.tobytes() for tri in vertices[indices].astype('f4'))

    packed, digest = Counter(), None
    if shape.exists():
        payload = shape.read_bytes()
        digest = hashlib.sha256(payload).hexdigest()
        mesh = cdae.drawn_triangles(cdae.decode(cdae.plain(payload))['meshes'])
        if mesh is not None:
            packed = triangles(mesh[0], mesh[2])
    signs = []
    for sign, render, origin in records:
        result = inspect(frame, row, path, sign, pavements, decks)
        if result is None:
            continue
        if render is diagrams:
            isolated = render([sign], origin)
        else:
            isolated = render([], [sign], origin) if 'panels' in sign else render([sign], [], origin)
        # The same vertices may survive a lost face. Check ordered triangles
        # including multiplicity, then consume them once for this approach.
        requested = triangles(*isolated[:2]) if isolated else Counter()
        delivered = bool(requested and requested <= packed)
        if delivered:
            packed.subtract(requested)
        result.update(tile=[tx, ty], packed_sha256=digest, delivered=delivered, triangles=requested.total())
        if not delivered:
            result['issues'].append('missing_mesh')
        signs.append(result)
    return signs, attempts


def classify(signs, eligible, minimum, failures, *, verified=False, feeders=0):
    issues = {e for s in signs for e in s['issues']}
    usable = [s for s in signs if not s['issues'] and s['delivered'] and s['covers']]
    if verified and not any(s['stage'] == 'final' and len(s['covers']) == 2 for s in usable):
        issues.add('missing_verified_final')
    seen = set()
    for sign in usable:
        seen.update(sign['covers'])
    delivered = [s for s in signs if s['delivered']]
    for i, sign in enumerate(delivered):
        for prior in delivered[:i]:
            if prior.get('feeder') and sign.get('feeder') and prior['feeder'] != sign['feeder']:
                continue
            same_id = 'id' in sign and sign['id'] == prior.get('id')
            nearby = (abs(sign['lead_m'] - prior['lead_m']) < 35.
                      and set(prior['covers']) & set(sign['covers']))
            if sign['stage'] == prior['stage'] and (same_id or nearby):
                issues.add('duplicate')
    if seen and seen != {0, 1}:
        issues.add('partial_coverage')
    if any(max(s['lead_m'] for s in usable if i in s['covers']) < minimum for i in seen):
        issues.add('late')
    for feeder in range(1, feeders+1):
        advances = [s for s in usable if s['stage'] == 'advance' and s.get('feeder', 0) in (0, feeder)]
        for i in (0, 1):
            best = max((s['lead_m'] for s in advances if i in s['covers']), default=None)
            if best is None:
                issues.add('missing_feeder_advance')
            elif best < minimum:
                issues.add('late')
    if failures:
        return 'incomplete_replay', sorted(issues)
    if issues:
        return 'review', sorted(issues)
    if seen:
        return 'signed', []
    return ('unsigned' if eligible else 'missing_source'), []


def stage_issues(signs):
    """One valid stage cannot discharge another. Allow complementary panels."""
    for stage in ('advance', 'final'):
        arms = {i for s in signs if s['stage'] == stage and s['delivered']
                and not s['issues'] for i in s['covers']}
        if not arms:
            yield 'missing_' + stage
        elif arms != {0, 1}:
            yield 'partial_' + stage


def replay(md, dem, row, lead_seconds):
    import exitsigns
    import geodesy
    import grading
    import roads
    lon, lat = row['approach'][-1]
    frame = geodesy.EnuFrame(lat, lon)
    path = exitsigns._xy(frame, row['approach'])

    def raw(la, lo):
        return dem.sample(la, lo, grading.PROFILE_ZOOM)

    grader = grading.Grader(frame, md, raw)
    grader.tunnel_raw, grader.dem = raw, dem

    def elev(la, lo):
        return grader.apply(la, lo, raw(la, lo) + grading.terrain_bumps(la, lo, grader), grading.ROAD_LIFT)

    def cell(k):
        return md.cell(k, layers=('roads',), kind='demand').layers.get('roads')

    bridges = roads.ChainView(roads.ChainStore(roads.BridgeProfiles, cell, elev), frame)
    signs, failures, attempts = [], [], {}
    with tempfile.TemporaryDirectory() as folder:
        paths = [path] + [exitsigns._xy(frame, f['approach']) for f in row.get('feeders', ())]
        for tx, ty in sorted({xy for line in paths for xy in approach_tiles(line, roads.TILE)}):
            try:
                placed, events = tile(md, frame, row, path, tx, ty, elev, bridges, folder)
            except Exception as exc:
                failures.append(dict(tile=[tx, ty], error=type(exc).__name__, message=str(exc)[:280]))
                continue
            signs.extend(placed)
            for e in events:
                if e['reason'] == 'tile_owner':
                    continue
                event = dict(e)
                if (s := event.get('station_m')) is not None:
                    run = paths[event.get('feeder', 0)]
                    proposed = exitsigns._station(run, exitsigns._station_data(run)[2][-1]-s)[0]
                    event['proposed_point'] = point(frame, proposed)
                event.pop('centre', None)
                attempts[json.dumps(event, sort_keys=True, default=native)] = event
    last = row['spans'][-1]
    speed = last.get('kmh') or (70 if last['link'] else 130 if row['ref'].startswith('A') else 110)
    minimum = round(speed * lead_seconds / 3.6, 1)
    import frdecisions
    plans = [dict(stage=stage, feeder=number, stations_m=list(stations),
                  family='lane' if overhead else 'D31' if stage == 'final' else 'D42')
             for _, _, _, number, stage, stations, overhead in frdecisions._plans(frame, row)] if row['eligible'] else []
    status, issues = classify(signs, row['eligible'], minimum, failures, verified=row.get('verified'),
                              feeders=len(row.get('feeders', ())) if row['eligible'] else 0)
    if row['eligible']:
        issues = sorted(set(issues).union(stage_issues(signs)))
        if issues and status == 'signed':
            status = 'review'
    return dict(status=status, issues=issues, plans=plans, signs=signs, attempts=list(attempts.values()), failures=failures,
                minimum_lead_m=minimum, assumed_kmh=speed)


def native(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value))


def features(rows):
    for row in rows:
        properties = {k: row[k] for k in ('id', 'ref', 'way', 'status')}
        yield dict(type='Feature', properties=dict(properties, role='fork'),
                   geometry=dict(type='Point', coordinates=row['point']))
        yield dict(type='Feature', properties=dict(properties, role='approach'),
                   geometry=dict(type='LineString', coordinates=row['approach']))
        for i, f in enumerate(row.get('feeders', ()), 1):
            yield dict(type='Feature', properties=dict(properties, role='feeder', feeder=i),
                       geometry=dict(type='LineString', coordinates=f['approach']))
        for sign in row.get('signs', ()):
            for loc in sign.get('support', {}).get('locations', ()):
                yield dict(type='Feature', properties=dict(properties, role='post', sign_id=sign['id'],
                                                           clear=sign['support']['clear']),
                           geometry=dict(type='Point', coordinates=loc))
            yield dict(type='Feature', properties=dict(properties, role=sign['stage'], sign_id=sign['id'],
                                                       lead_m=sign['lead_m'], delivered=sign['delivered']),
                       geometry=dict(type='Point', coordinates=sign['point']))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--bbox', nargs=4, type=float, metavar=('WEST', 'SOUTH', 'EAST', 'NORTH'))
    ap.add_argument('--route', help='incoming or onward route reference')
    ap.add_argument('--way', type=int, action='append', help='last incoming OSM way, repeatable')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--geojson', type=Path, help='overlay of forks, approaches and sign positions')
    ap.add_argument('--generated', action='store_true')
    ap.add_argument('--cache', type=Path)
    ap.add_argument('--release', help='matching Overture release of the map cache')
    ap.add_argument('--fetch', action='store_true', help='permit downloads for missing inputs')
    ap.add_argument('--lead-seconds', type=float, default=5., help='minimum time before the fork for usable guidance')
    args = ap.parse_args(argv)
    if args.generated and (not args.cache or not (args.bbox or args.way or args.route)):
        ap.error('--generated requires --cache and a geographic or route selector')
    if args.bbox:
        w, s, e, n = args.bbox
        if not (-180. <= w < e <= 180. and -90. <= s < n <= 90.):
            ap.error('invalid longitude/latitude bounds')
    if not math.isfinite(args.lead_seconds) or args.lead_seconds <= 0.:
        ap.error('lead time must be positive')
    from frdecisiondata import query, version
    rows = []
    for row in query(args.bbox or (-6., 41., 10., 52.)):
        if args.way and row['way'] not in args.way:
            continue
        if args.route and key(args.route) not in {key(row['ref']), *(key(b['route']) for b in row['branches'])}:
            continue
        rows.append(dict(row, point=row['approach'][-1], status='unchecked' if row['eligible'] else 'missing_source'))
    rows.sort(key=lambda r: (r['id'], r['way']))
    if not rows:
        ap.error('no decisions matched the selection, check the catalogue and area')
    report = dict(catalogue=version(), mode='generated' if args.generated else 'inventory',
                  license='© OpenStreetMap contributors, ODbL 1.0', decisions=rows)
    if args.generated:
        os.environ.update(BNE_FR_ROADS='on', BNE_EU_ROAD_DETAILS='on')
        import dem
        import mapdata
        import netfetch
        md = mapdata.MapData(str(args.cache), release=args.release, use_switch=True,
                             fetcher=netfetch.Fetcher(offline=not args.fetch))
        try:
            terrain = dem.Dem(str(args.cache / 'dem'), fetcher=md.fetcher)
            report.update(release=md.release, lead_seconds=args.lead_seconds)
            for row in rows:
                row.update(replay(md, terrain, row, args.lead_seconds))
        finally:
            md.close()
    report['counts'] = Counter(r['status'] for r in rows)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=native, allow_nan=False)+'\n',
                        encoding='utf-8')
    if args.geojson:
        overlay = dict(type='FeatureCollection', features=list(features(rows)), license=report['license'])
        args.geojson.write_text(json.dumps(overlay, ensure_ascii=False, default=native)+'\n', encoding='utf-8')
    print(json.dumps(report['counts']))


if __name__ == '__main__':
    main()
