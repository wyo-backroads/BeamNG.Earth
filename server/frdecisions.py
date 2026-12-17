"""Fill gaps in French direction signing on proven, directed motorway approaches.

The national graph is built offline. Only the local split and its incoming
stations are read here. Never create a support from a map coordinate alone.
"""
from functools import lru_cache

import numpy as np
import frsignsurface

import dnp
import euguardrails
import exitsigns
import franceroads
import frentrygantries
import frhighwaysigns
import frinterchange
import frmotorway_layout
import frsigndecks
import guidesight
import signlayout
import signmesh
import throughsigns
from frdecisiondata import query, version


# IISR 5 arts 83-4/5 and IISR 7 art 115-3. The speed limit is a proxy
# for V15. A short connector often lacks room for the unassigned 30 s board.
LEAD = ((50, 39), (70, 78), (90, 117), (100, 156), (110, 195), (float('inf'), 234))
MAX_LEAD = 700
MARGIN = 135.   # includes the 100 m search window and the roadside board offset


def _stations(row, arc, *, feeder=0.):
    """The direction-only final needs no division of the approach into lane groups.
    feeder is the shared stem length in metres when tracing one particular feeder.
    """
    length = float(arc[-1])
    last = row['spans'][-1]
    speed = last.get('kmh') or (70 if last['link'] else 130 if row['ref'].startswith('A') else 110)
    lanes = [b['lanes'] for b in row['branches']]
    assigned = (not feeder and not last.get('bidirectional') and row.get('lane_confidence') != 'unknown'
                and all(lanes) and sum(lanes) == last['lanes'] and max(lanes) <= 5)
    final = 35 if speed <= 80 else 60
    if assigned and all(b['names'] for b in row['branches']):
        # Ground entry gantries with verified legends retain the original
        # final station. On a bridge only the solved deck can hold a sign.
        if not (row.get('verified') and not last['bridge']):
            yield 'final', (final, final+10, final-10), True
        lead = next(m for v, m in LEAD if speed <= v)
        advance = final + lead * max(1, min(lanes))
        # Choose the stage from source geometry before examining a tile.
        # A distant tile cannot see a nearby deck and must not independently
        # fall back to a second advance board for that same split.
        assigned_stations = tuple(d for d in (advance, advance+12, advance-10)
                                  if length-d >= 12 and any(s['lanes'] == sum(lanes)
                                  and arc[s['start']] <= length-d < arc[s['end']] and not s['tunnel']
                                  for s in row['spans']))
        if assigned_stations:
            yield 'advance', assigned_stations, True
            return
    elif (not row.get('verified') and not feeder and
          (row.get('kind') in ('connector', 'fork', 'lane_drop') or
           # Keep ordinary signed exits with the existing exit generator.
           # A previously blank, now routed movement can be missing a final
           # altogether. Offer a final only if both choices have real names.
           (row.get('kind') == 'exit' and all(b['names'] for b in row['branches'])
            and any(b.get('evidence') in ('downstream', 'routed', 'continuation')
                    for b in row['branches'])))):
        # D31 non-assigned guidance, including reference-only arms. On a
        # one-way neck following a two-way approach, prefer the neck. Never
        # extrapolate a station beyond the actual stem.
        positions = [final, final-10, final+10, 20, 55, 60]
        if last['link'] and (length-arc[last['start']] < final or length < final+12):
            positions = [10, 8, 12, *positions]
        stations = tuple(d for d in dict.fromkeys(positions)
                         if length-d >= (4. if row.get('feeders') and d <= 12 else 12.))
        if stations:
            yield 'final', stations, False
    # Unassigned branches use a D42-style diagram at about six seconds
    # (IISR 5 art 83-4). Retain the early 30 s station at reviewed entry
    # forks, where the final gantry needs its longer approach warning.
    seconds = 30 if row.get('verified') else 6
    step = 50 if row.get('verified') else 10
    advance = min(step*int((length-20)/step), step*round(speed/3.6*seconds/step), MAX_LEAD)
    minimum = max(final+50, speed/3.6*5)
    if feeder:
        # Both approaches must see their own sign *before* joining the stem.
        # Use the actual feeder speed if higher than the ramp speed.
        speed = max(speed, next((s['kmh'] or (70 if s['link'] else 130) for s in reversed(row['spans'])
                                 if length-arc[s['end']] >= feeder-.5), speed))
        minimum = max(minimum, feeder+36., speed/3.6*5)
        # Allow three station retries, ten metres apart, before hitting the
        # minimum. If the link is shorter, keep a margin at the previous fork.
        spare = step*(int(np.ceil(minimum/step))+3)
        advance = min(step*int((length-20)/step), max(step*round(speed/3.6*6/step), spare), MAX_LEAD)
    # A near diagram inside a tunnel would be invisible. Move it before the
    # entrance. Select the station range once from the approach, across tiles.
    blocked = next((s for s in row['spans'] if s['tunnel']
                    and arc[s['start']] <= length-advance < arc[s['end']]), None)
    if blocked:
        step = 50
        advance = min(50*int((length-20)/50), MAX_LEAD)
        if advance < length-arc[blocked['start']] + 30:
            advance = 0
    # A merge can leave less than five seconds before the next fork.
    # Keep a single directional diagram on that common stem when both
    # destinations are mapped. Never move it onto a different feeder,
    # shorten the lead for assigned lanes, or move back inside a tunnel.
    # The audit still flags the actual short reading time.
    if (not blocked and not assigned and not feeder and last['link'] and row.get('kind') == 'connector'
            and all(b.get('source') == 'mapped' and b['names'] for b in row['branches'])
            and not row.get('verified') and 0 < advance < minimum):
        minimum = max(65., speed/3.6*4)
    if advance >= minimum:
        # Close to a bridge abutment a few more metres can clear the deck.
        # Never move the warning closer than five seconds or widen the
        # 100 m seam search in the longer-distance case.
        tries = 4 if step == 10 else 3
        yield 'advance', tuple(advance-i*step for i in range(tries) if advance-i*step >= minimum), False


def _plans(frame, row):
    """Resolve a single shared final and, if needed, one advance per legal feeder."""
    path = exitsigns._xy(frame, row['approach'])
    geom = exitsigns._station_data(path)
    length = float(geom[2][-1])
    stations = list(_stations(row, geom[2]))
    speed = row['spans'][-1].get('kmh') or 70
    shared = any(stage == 'advance' and ds[0] >= speed/3.6*5 for stage, ds, _ in stations)
    feeders = ()
    if row['kind'] == 'connector' and not row.get('verified') and not shared:
        feeders = row.get('feeders', ())
    for stage, distances, overhead in stations:
        if not feeders or stage != 'advance':
            yield row, path, geom, 0, stage, distances, overhead
    for index, feeder in enumerate(feeders, 1):
        guide = dict(row, approach=feeder['approach'], spans=feeder['spans'])
        if guide['approach'][-len(row['approach']):] != row['approach'] or guide['spans'][-1]['way'] != row['way']:
            continue
        path = exitsigns._xy(frame, guide['approach'])
        geom = exitsigns._station_data(path)
        for stage, distances, overhead in _stations(guide, geom[2], feeder=length):
            yield guide, path, geom, index, stage, distances, overhead


def pavement_match(paved, q, travel, span):
    """Match the exact source on the correct level and side of travel.
    Two-way links can supply directional guidance, never assigned lane arrows.
    """
    ids = [span['way']]
    if not span.get('bidirectional'):
        return throughsigns._candidate(paved, q, travel, ids, exact=True,
                                       classes=('motorway', 'trunk'), link=span['link'])
    choices = []
    for i in exitsigns._near_rows(paved, q, 30.):
        fid, spec, line, width = paved[i]
        if (spec.oneway or spec.cls not in ('motorway', 'trunk', 'primary', 'secondary')
                or bool(spec.link) != span['link'] or not exitsigns._way_matches(fid, spec, ids)):
            continue
        near = exitsigns._nearest(q, [paved[i]])
        if near is not None and abs(dnp.dot(near[7], travel)) >= .8:
            choices.append((near[0], fid, near, exitsigns._travel(near, travel), width))
    return min(choices, default=None, key=lambda x: (x[0], x[1]))


@lru_cache(maxsize=1)
def _active_ways():
    import frtollsource
    return {int(way): str(ident) for path in (frtollsource.DATA, frtollsource.GANTRIES)
            for entries in frtollsource._load(path)[1].values() for ident, _, _, tags in entries
            if frtollsource.public(tags) for way in tags.get('osm_toll_ways', ()) if str(way).isdigit()}


def _toll_evidence(row):
    """Charge only on a mapped movement that uniquely crosses an active
    booth or gantry. Explicit positive or negative evidence takes priority.
    """
    a, b = row['branches']
    branches = []
    for arm, other in ((a, b), (b, a)):
        if 'toll' not in arm and arm.get('path'):
            unmatched = set(arm['path'])-set(other.get('path', ()))
            active = _active_ways()
            if ways := sorted(unmatched.intersection(active)):
                arm = dict(arm, toll=True, toll_source=f'OSM n{active[ways[0]]} via w{ways[0]}')
        branches.append(arm)
    return dict(row, branches=branches)


def _label(b):
    # Four mentions of one colour per direction, in mapped order. Route
    # evidence alone is useful on a diagram but cannot assign a lane.
    names = list(dict.fromkeys(b['names']))[:4]
    route = b['route']
    label = dict(ref='', direction='', names=names, routes=[route] if route else [])
    if route and not route.startswith('A') and not b.get('toll'):
        label['fr_blocks'] = frhighwaysigns.registers(label, directional=True)
    else:
        label['fr_blocks'] = [dict(colour='blue', names=names, toll=b.get('toll', False))]
    return label


def _overhead(frame, row, way, match, paved, box, elev, chunks, ident):
    branches = row['branches']
    counts = [b['lanes'] for b in branches]
    count = sum(counts)
    width = match[4]
    if not all(b['names'] for b in branches):
        return None, 'missing_lane_legend'
    if frentrygantries._lane_count(match[2], way) != count or not frentrygantries.lanes_fit(width, count):
        return None, 'lanes'
    through = row['straight']
    side = 1 if through == 0 else -1
    labels = [_label(b) for b in branches]
    labels[through]['fr_through_lane_count'] = counts[through]
    labels[1-through]['fr_branch_lanes'] = counts[1-through]
    boards = frhighwaysigns.planned_panels(labels[through], labels[1-through], count, '', side)
    if len(boards) != 2:
        return None, 'panels'
    point, travel = match[2][6], match[3]
    for support in ('gantry', 'cantilever'):
        panels = [dict(p, fr_support=support) for p in boards]
        obj = dict(id=ident, through={'main_ids': [way]})
        sign = throughsigns._assembly(frame, obj, paved, point, travel, box, elev, chunks, None,
                                     side=side, allow_outside=True, branch_panels=panels,
                                     check_span=True, match=match)
        if sign is None:
            continue
        # The destination text can be wider than its lane. Anchor arrows to
        # the real paint and reject a panel too far off its own group of lanes.
        sp = match[2][2]
        if franceroads.motorway_mainline(sp) or franceroads.freeway_link(sp):
            drive, _ = franceroads.paint_layout(sp._replace(width=width, lanes=count))
        else:
            drive = sp.drive_width or width
        if drive < count * 3.:
            return None, 'lane_width'
        cursor = 0
        for panel in sorted(sign['panels'], key=lambda p: p['offset']):
            n = counts[1-through if panel['exit'] else through]
            xs = [drive*((i+.5)/count-.5) for i in range(cursor, cursor+n)]
            local = [x-panel['offset'] for x in xs]
            if max(map(abs, local))+.46 > panel['width']/2:
                return None, 'arrow_clearance'
            panel['fr_lane_positions'] = xs
            plan = panel['fr_plan']
            if sum(p.get('arrow_lanes', 0) for p in plan['panels']) != n:
                return None, 'arrow_count'
            cursor += n
        return sign, 'placed'
    return None, 'clearance'


def continuation_label(extra, way):
    """Recover a through legend on an otherwise exit-only final.

    A final on a relocated support can pre-empt the decision diagram.
    Require the signed ramp and incoming way at this exact split and
    matching controls on both sides of the through movement. The route
    alone cannot assign a lane or move a name onto the other carriageway.
    """
    if (not way or way != extra.get('main_id') or way not in extra['main_ids']
            or extra.get('fr_reference') or not extra.get('ramp_id')
            or not extra['label'].get('names')):
        return None
    lon, lat = extra['approach'][-1]
    candidates = []
    for row in query((lon-.0001, lat-.0001, lon+.0001, lat+.0001)):
        if (not row['eligible'] or row.get('verified') or row['kind'] != 'exit'
                or row['way'] != way or row['spans'][-1]['link']
                or extra['side'] != (1 if row['straight'] == 0 else -1)):
            continue
        main = row['branches'][row['straight']]
        turn = row['branches'][1-row['straight']]
        proof = main.get('provenance') or {}
        if (turn['way'] != extra['ramp_id'] or not _compatible(extra['label'], turn)
                or not main['names'] or main.get('evidence') != 'continuation'
                or not proof.get('upstream_record') or not proof.get('record')
                or not main['route'] or main['route'] not in frinterchange._road_refs(extra)):
            continue
        candidates.append(dict(_label(main), fr_through_lane_count=0,
                               fr_continuation_id=row['id']))
    return candidates[0] if len(candidates) == 1 else None


def paired_fork(frame, objects, contexts, area, elev, chunks):
    """Use the directed lane inventory before separate exit boards reserve the shoulder."""
    if len(objects) != 2:
        return None
    pair = sorted(objects.values(), key=lambda obj: obj['exit']['side'])
    arms = [obj['exit'] for obj in pair]
    number = arms[0]['label'].get('ref')
    shared_number = number and number == arms[1]['label'].get('ref') and frinterchange.EXIT_REF.fullmatch(str(number))
    if ([a['side'] for a in arms] != [-1, 1] or
            any(a.get('fr_reference') or 'fr_advance_only_m' in a or not a.get('ramp_id')
                or not a.get('approach') or (a['label'].get('ref') and not shared_number) for a in arms)):
        return None
    lon, lat = arms[0]['approach'][-1]
    ids = [a['ramp_id'] for a in arms]
    for row in query((lon-.0005, lat-.0005, lon+.0005, lat+.0005)):
        if (not row['eligible'] or row.get('verified') or [b['way'] for b in row['branches']] != ids
                or any(row['way'] not in a['main_ids'] for a in arms)):
            continue
        # A refreshed live label beats an old offline inventory. Only
        # expand a truncated label from the same directed lane group.
        if any(not _compatible(a['label'], b) for a, b in zip(arms, row['branches'])):
            continue
        row = _toll_evidence(row)
        path = exitsigns._xy(frame, row['approach'])
        geom = exitsigns._station_data(path)
        arc = geom[2]
        ident = pair[0]['id']
        paved = contexts[ident]
        for stage, distances, overhead in _stations(row, arc):
            if stage != 'final' or not (overhead or shared_number):
                continue
            for distance in distances:
                at = arc[-1]-distance
                if at < 12.:
                    continue
                span = next(s for s in row['spans'] if arc[s['start']] <= at < arc[s['end']])
                if span['tunnel'] or (overhead and span['lanes'] != sum(b['lanes'] for b in row['branches'])):
                    continue
                q, travel, _ = exitsigns._station(path, at, geom)
                if not _visible(path, geom, at, q, travel):
                    continue
                match = throughsigns._candidate(paved, q, travel, [span['way']], exact=True,
                                                classes=('motorway', 'trunk'), link=span['link'])
                if match is None and shared_number and not overhead:
                    # For a non-lane board only, accept an unambiguous
                    # source trajectory when a way was merged or renamed.
                    match = frmotorway_layout._advance_approach(arms[0], paved, q, travel, exact=True, source=path)
                if match is None or match[0] > frentrygantries.MATCH_M:
                    continue
                if overhead:
                    sign, _ = _overhead(frame, row, span['way'], match, paved, area, elev, chunks, ident)
                else:
                    # A common exit ID does not prove lane allocation.
                    # Preserve both route choices in a directional mount.
                    main = row['straight']
                    labels = [_label(b) for b in row['branches']]
                    for label, arm in zip(labels, arms):
                        if arm['label'].get('routes'):
                            label['routes'] = arm['label']['routes']
                    labels[main]['fr_through_lane_count'] = 0
                    labels[1-main]['ref'] = number
                    side = 1 if not main else -1
                    count = frentrygantries._lane_count(match[2], span['way']) or span['lanes'] or 2
                    panels = frhighwaysigns.planned_panels(labels[main], labels[1-main], count, '', side)
                    if len(panels) != 2:
                        continue
                    sign = throughsigns._assembly(frame, pair[0], paved, q, travel, area, elev, chunks, None,
                                                  side=side, allow_outside=True, branch_panels=panels,
                                                  check_span=True, match=match)
                if sign is not None and guidesight.readable(frame, elev, sign, path, at, span.get('kmh'),
                                                           span['lanes'], distance, chunks):
                    sign.update(fr_decision=row['id'], fr_stage=stage, fr_station_m=distance,
                                fr_way=span['way'], fr_lanes=span['lanes'])
                    return frhighwaysigns.finalize(sign)
    return None


def _compatible(label, branch):
    names = [signmesh.clean(n) for n in label.get('names', ())]
    routes = frhighwaysigns.refs(label)
    return (names and names == [signmesh.clean(n) for n in branch['names'][:len(names)]]
            and (not routes or branch['route'] in routes)
            and not label.get('fr_blocks'))


def _visible(path, geom, at, q, travel):
    lookback = exitsigns._station(path, max(0., at-50.), geom)[0]
    return dnp.dot(q-lookback, travel) >= .92*dnp.norm(q-lookback)


def _feeders_visible(frame, feeders, distance, q, travel):
    for before in feeders:
        incoming = exitsigns._xy(frame, before['approach'])
        data = exitsigns._station_data(incoming)
        if not _visible(incoming, data, data[2][-1]-distance, q, travel):
            return False
    return True


def _diagram(frame, row, distance, match, paved, elev, chunks, ident, noise, *, final=False):
    _, fid, near, travel, width = match
    if not final and (near[2].deck or exitsigns._on_deck(near[6], chunks, 3.)):
        return None, 'deck'
    a = row['straight']
    main, turn = row['branches'][a], row['branches'][1-a]
    side = 1 if a == 0 else -1
    def legend(b):
        return ([b['route']] if b['route'] else [], [signmesh.clean(n) for n in b['names'][:3]])
    through = legend(main)
    refs, names = legend(turn)
    # Truncation or letter normalization can erase the only distinction.
    if through[0] == refs and set(through[1][:2]) == set(names):
        return None, 'ambiguous_printed_destination'
    branches = [dict(side=side, routes=refs, names=names, number='', ramp_id=turn['way'],
                     toll=turn.get('toll') is True)]
    through_toll = main.get('toll') is True
    if final:
        stack = frinterchange.direction_stack(through, through_toll, branches[0])
        sign = dict(id=ident, kind='decision', label=_label(turn), interchange='D31', side=side,
                    road_point=near[6][:2].tolist(), travel=travel.tolist(), fr_direction_stack=stack,
                    fr_pavement=fid, branches=branches, through=through, through_toll=through_toll)
        for full_span in (False, True):
            mount = frmotorway_layout.mount_guide(frame, sign, match, paved, elev, chunks, [(stack, 0.)],
                                                   full_span=full_span)
            if mount is not None and (noise is None or noise.clear(mount, paved)):
                return mount, 'placed'
        return None, 'direction_support'
    w, h = frinterchange._size('D42', branches, through, through_toll=through_toll)
    obj = dict(id=ident, exit={'label': _label(turn)})
    across = np.array([travel[1], -travel[0]])
    at = near[6][:2]
    outline = frsignsurface.outlines(paved, at)
    mounts = [(width/2.+gap+w/2., w) for gap in (2., 1.35, 3., 4., 5.5, 7.)]
    sections = None
    for poly in outline[len(paved):]:
        for lo, hi in exitsigns._spans(poly, at, travel, across):
            if lo <= width/2.+4. and width/2. < hi < width/2.+14.:
                if sections is None:
                    sections = [span for i in exitsigns._near_rows(paved, at, 32.)
                                for span in exitsigns._spans(outline[i], at, travel, across)]
                # A welded sheet can join two approach ramps. Do not extend
                # a feeder's D42 across the next ramp to its outer shoulder,
                # where it can mask the second feeder's own diagram. The
                # source ribbons can already overlap at the start of a merge.
                if row.get('feeders') and any(0. < a < hi and b > width/2. for a, b in sections):
                    continue
                mounts.extend((hi+gap+w/2., w) for gap in (1.35, 2., 3.))
                # A widened lane can pinch the verge against a parallel ramp.
                # Fit the same diagram to that strip only when the face can
                # retain at least 90% of its width and both edges clear by .5 m.
                limit = min((a for a, b in sections if a > hi), default=float('inf'))
                if max(.90*w, 4.5) <= limit-hi-1.2 < w:
                    mounts.append(((limit+hi)/2., limit-hi-1.2))
    for offset, w in mounts:
        centre = at + across*offset
        if not exitsigns._clear(centre, w/2+.5, outline) or exitsigns._on_deck(centre, chunks, w/2+1.):
            continue
        sign = exitsigns._make_sign(obj, 'advance', centre, travel, at, frame, elev, side, w, h,
                                    f'{distance} m', distance, ground_clearance=1.1, french_shoulder=True)
        if sign and (noise is None or noise.clear(sign, paved)):
            return dict(sign, interchange='D42', branches=branches, through=through,
                        through_toll=through_toll, fr_pavement=fid), 'placed'
    return None, 'roadside_clearance'


def later_exit(sign, row, lead):
    """A distance board for a different ramp can stand just before this split.

    exitsigns uses minus the outgoing way as its ID. Require both a different
    owner and a station outside the entire search margin. This board continues
    to reserve physical space and reading distance.
    """
    ident = sign.get('id')
    return (sign.get('kind') == 'advance' and sign.get('fr_decision') is None
            and isinstance(ident, int) and ident < 0 and -ident != row['way']
            and all(b['way'] != -ident for b in row['branches'])
            and (sign.get('advance_m') or 0.) > lead + MARGIN)


def _represented(existing, row, match, stage, feeder, distance):
    # A support on a parallel road or the opposite carriageway cannot
    # stand in for a guide on this pavement.
    _, fid, near, travel, _ = match
    branch_ids = {-b['way'] for b in row['branches']}
    for sign in existing:
        # A service notice can inherit the same ramp id and destination
        # payload without drawing either branch. It reserves reading space
        # and support space only, never navigation coverage.
        if (sign.get('service') or sign.get('kind') in ('confirmation', 'ramp')
                or sign.get('interchange') == 'D51' or sign.get('fr_unplaced')
                or not ('panels' in sign or 'label' in sign or 'interchange' in sign)):
            continue
        other_stage = sign.get('fr_stage') or ('advance' if sign.get('distance') or
                                               sign.get('interchange') == 'D42' else 'final')
        if (sign.get('fr_decision') not in (None, row['id'])
                or other_stage != stage or sign.get('fr_feeder', feeder) != feeder):
            continue
        if later_exit(sign, row, distance):
            continue
        if dnp.dot(travel, sign['travel']) < .85:
            continue
        delta = np.asarray(sign.get('road_point', sign['centre'])[:2]) - near[6][:2]
        if dnp.norm(delta) > 80.:
            continue
        if (sign.get('fr_pavement') == fid or sign.get('id') in branch_ids or
                sign.get('id') == -row['way'] or abs(dnp.dot(delta, [travel[1], -travel[0]])) < 3.):
            return True
    return False


def placements(frame, context, box, elev, chunks=(), left_hand=False, existing=(), *,
               diagnostics=None, owner_box=None, noise=None):
    """Resolve the complete set of alternative stations before assigning tile ownership."""
    if left_hand:
        return []
    x0, y0, x1, y1 = box
    pad = MAX_LEAD + MARGIN
    la, lo, _ = frame.enu_to_geodetic(np.array([x0-pad, x1+pad, x1+pad, x0-pad]),
                                      np.array([y0-pad, y1+pad, y0-pad, y1+pad]), 0.)
    found = query((lo.min(), la.min(), lo.max(), la.max()))
    placed = []
    occupied = list(existing)
    for row in sorted(found, key=lambda r: (not r.get('verified'), r['id'])):
        feeder = 0

        def record(reason, stage=None, distance=None, **extra):
            if diagnostics is not None:
                diagnostics.append(dict(id=row['id'], way=row['way'], reason=reason, stage=stage,
                                        station_m=distance, feeder=feeder, **extra))

        if not row['eligible']:
            record(row['reason'] or 'missing_source')
            continue
        a, b = row['branches']
        if (a['route'] == b['route']
                and (not a['names'] or not b['names'] or set(a['names']) == set(b['names']))):
            record('ambiguous_destination')
            continue
        row = _toll_evidence(row)
        plans = tuple(_plans(frame, row))
        if not plans:
            record('tunnel' if any(s['tunnel'] for s in row['spans']) else 'short_approach')
        for guide, path, geom, feeder, stage, distances, overhead in plans:
            arc = geom[2]
            length = float(arc[-1])
            ident = (-3*10**12-row['id']*32-feeder if feeder else
                     -10**12-row['id']*2-int(stage == 'final'))
            # Add farther alternatives only when an otherwise viable
            # candidate is hidden or too close to another board. A failed source match cannot migrate.
            trials = list(distances)
            extended = False
            for distance in trials:
                at = length-distance
                if at < 12. and (overhead or stage != 'final'):
                    record('short_approach', stage, distance)
                    continue
                q, travel, _ = exitsigns._station(path, at, geom)
                if not (x0-MARGIN < q[0] < x1+MARGIN and y0-MARGIN < q[1] < y1+MARGIN):
                    continue
                span = next((s for s in guide['spans'] if arc[s['start']] <= at < arc[s['end']]), None)
                if not span or span['tunnel']:
                    record('tunnel' if span else 'source', stage, distance)
                    continue
                lane_board = overhead
                fallback = not row.get('verified') and row['kind'] in ('connector', 'fork', 'lane_drop')
                if stage == 'advance':
                    speed = span.get('kmh') or (70 if span['link'] else 130)
                    fallback = fallback and distance >= speed/3.6*5
                if lane_board and (span.get('bidirectional') or
                                   span['lanes'] != sum(b['lanes'] for b in row['branches'])):
                    record('unassigned', stage, distance)
                    if not fallback:
                        continue
                    lane_board = False
                if not _visible(path, geom, at, q, travel):
                    record('sightline', stage, distance)
                    continue
                # A very short shared neck alone cannot prove visibility.
                # Check the 50 m approach on each actual feeder as well.
                if (stage == 'final' and at < 50. and
                        not _feeders_visible(frame, row.get('feeders', ()), distance, q, travel)):
                    record('feeder_sightline', stage, distance)
                    continue
                paved = frsigndecks.pavements(context.pavements(frame, frinterchange._lonlat(frame, [q])),
                                               chunks, links=True)
                match = pavement_match(paved, q, travel, span)
                if match is None or match[0] > frentrygantries.MATCH_M:
                    record('pavement', stage, distance)
                    continue
                if span['bridge'] and not match[2][2].deck:
                    record('unsolved_deck', stage, distance)
                    continue
                if _represented(existing, row, match, stage, feeder, distance):
                    record('represented', stage, distance)
                    break
                if lane_board:
                    sign, reason = _overhead(frame, row, span['way'], match, paved, box, elev, chunks, ident)
                    # The live ribbon can have fewer lanes than the inventory.
                    # Keep both directed legends without assigning any lane.
                    if sign is None and fallback:
                        record(reason, stage, distance, fallback='D31' if stage == 'final' else 'D42')
                        lane_board = False
                if not lane_board:
                    sign, reason = _diagram(frame, row, distance, match, paved, elev, chunks, ident, noise,
                                            final=stage == 'final')
                if sign is None:
                    record(reason, stage, distance)
                    # A welded taper can take the old verge and every shorter
                    # station. After the normal trials, allow one step upstream
                    # on this same open span. Keep the actual lead on the face.
                    if (reason == 'roadside_clearance' and stage == 'advance' and distance == distances[0]
                            and not overhead and not row.get('verified') and not span['bridge']
                            and getattr(paved, 'welded', None) is not None
                            and distance + 10 <= MAX_LEAD and length - distance - 10 >= arc[span['start']]):
                        trials.append(distance + 10)
                    continue
                if euguardrails.country_at(frame, sign['centre']) != 'FR':
                    record('outside_france', stage, distance)
                    continue
                if any(signlayout.reading_conflict(sign, other) for other in occupied):
                    record('reading_distance', stage, distance)
                    if stage == 'advance' and not extended:
                        trials.extend(d for shift in (45, 75, 95)
                                      if (d := distances[0]+shift) <= MAX_LEAD and d not in trials)
                        extended = True
                    continue
                if not frmotorway_layout._support_clear(sign, occupied):
                    record('support_overlap', stage, distance)
                    continue
                if (lane_board or sign.get('fr_advance_arm')) and not guidesight.readable(
                        frame, elev, sign, path, at, span.get('kmh') or (70 if span['link'] else 130),
                        span['lanes'], distance, chunks, occupied):
                    record('obscured', stage, distance, sight=sign['fr_sight'])
                    if not extended:
                        trials.extend(d for shift in (36, 65, 95)
                                      if (d := distances[0]+shift) <= MAX_LEAD and d not in trials)
                        extended = True
                    continue
                sign.update(fr_decision=row['id'], fr_stage=stage, fr_station_m=distance, fr_way=span['way'],
                            fr_feeder=feeder, fr_lanes=frentrygantries._lane_count(match[2], span['way']))
                if lane_board:
                    sign = frhighwaysigns.finalize(sign)
                # Reserve neighboring assemblies before clipping, so an
                # alternative station across a seam cannot win twice.
                occupied.append(sign)
                if not signlayout.owns(box, sign):
                    record('tile_owner', stage, distance)
                    break
                placed.append(sign)
                owns = owner_box is None or signlayout.owns(owner_box, sign)
                record('placed' if owns else 'tile_owner', stage, distance, centre=sign['centre'])
                break
    return placed
