"""Fill gaps in French direction signing on proven, directed motorway approaches.

The national graph is built offline. Only the local split and its incoming
stations are read here. Never create a support from a map coordinate alone.
"""
import numpy as np

import dnp
import euguardrails
import exitsigns
import franceroads
import frentrygantries
import frhighwaysigns
import frinterchange
import frmotorway_layout
import frsigndecks
import signlayout
import signmesh
import throughsigns
from frdecisiondata import query, version


# IISR 5 arts 83-4/5 and IISR 7 art 115-3. The speed limit is a proxy
# for V15. A short connector often lacks room for the unassigned 30 s board.
LEAD = ((50, 39), (70, 78), (90, 117), (100, 156), (110, 195), (float('inf'), 234))
MAX_LEAD = 700
MARGIN = 135.   # includes the 100 m search window and the roadside board offset


def _stations(row, arc):
    length = float(arc[-1])
    last = row['spans'][-1]
    speed = last.get('kmh') or (70 if last['link'] else 130 if row['ref'].startswith('A') else 110)
    lanes = [b['lanes'] for b in row['branches']]
    assigned = all(lanes) and sum(lanes) == last['lanes'] and max(lanes) <= 5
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
    # Unassigned branches use a D42-style diagram at about six seconds
    # (IISR 5 art 83-4). Retain the early 30 s station at reviewed entry
    # forks, where the final gantry needs its longer approach warning.
    seconds = 30 if row.get('verified') else 6
    step = 50 if row.get('verified') else 10
    advance = min(step*int((length-20)/step), step*round(speed/3.6*seconds/step), MAX_LEAD)
    minimum = max(final+50, speed/3.6*5)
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
    if (not blocked and not assigned and last['link'] and row.get('kind') == 'connector'
            and all(b.get('source') == 'mapped' and b['names'] for b in row['branches'])
            and not row.get('verified') and 0 < advance < minimum):
        minimum = max(65., speed/3.6*4)
    if advance >= minimum:
        # Close to a bridge abutment a few more metres can clear the deck.
        # Never move the warning closer than five seconds or widen the
        # 100 m seam search in the longer-distance case.
        tries = 4 if step == 10 else 3
        yield 'advance', tuple(advance-i*step for i in range(tries) if advance-i*step >= minimum), False


def _label(b):
    # Four mentions of one colour per direction, in mapped order. Route
    # evidence alone is useful on a diagram but cannot assign a lane.
    names = list(dict.fromkeys(b['names']))[:4]
    route = b['route']
    return dict(ref='', direction='', names=names, routes=[route] if route else [],
                fr_blocks=[dict(colour='blue', names=names, toll=b.get('toll', False))])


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


def paired_fork(frame, objects, contexts, area, elev, chunks):
    """Use the directed lane inventory before separate exit boards reserve the shoulder."""
    if len(objects) != 2:
        return None
    pair = sorted(objects.values(), key=lambda obj: obj['exit']['side'])
    arms = [obj['exit'] for obj in pair]
    if ([a['side'] for a in arms] != [-1, 1] or
            any(a.get('fr_reference') or 'fr_advance_only_m' in a or not a.get('ramp_id')
                or not a.get('approach') or a['label'].get('ref') for a in arms)):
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
        path = exitsigns._xy(frame, row['approach'])
        geom = exitsigns._station_data(path)
        arc = geom[2]
        ident = pair[0]['id']
        paved = contexts[ident]
        for stage, distances, overhead in _stations(row, arc):
            if stage != 'final' or not overhead:
                continue
            for distance in distances:
                at = arc[-1]-distance
                if at < 12.:
                    continue
                span = next(s for s in row['spans'] if arc[s['start']] <= at < arc[s['end']])
                if span['tunnel'] or span['lanes'] != sum(b['lanes'] for b in row['branches']):
                    continue
                q, travel, _ = exitsigns._station(path, at, geom)
                if not _visible(path, geom, at, q, travel):
                    continue
                match = throughsigns._candidate(paved, q, travel, [span['way']], exact=True,
                                                classes=('motorway', 'trunk'), link=span['link'])
                if match is None or match[0] > frentrygantries.MATCH_M:
                    continue
                sign, _ = _overhead(frame, row, span['way'], match, paved, area, elev, chunks, ident)
                if sign is not None:
                    sign.update(fr_decision=row['id'], fr_stage=stage, fr_station_m=distance,
                                fr_way=span['way'], fr_lanes=span['lanes'])
                    return frhighwaysigns.finalize(sign)
    return None


def _compatible(label, branch):
    names = [signmesh.clean(n) for n in label.get('names', ())]
    routes = frhighwaysigns.refs(label)
    return (names and names == [signmesh.clean(n) for n in branch['names'][:len(names)]]
            and (not routes or routes == frhighwaysigns.refs(dict(routes=[branch['route']])))
            and not label.get('fr_blocks'))


def _visible(path, geom, at, q, travel):
    lookback = exitsigns._station(path, max(0., at-50.), geom)[0]
    return dnp.dot(q-lookback, travel) >= .92*dnp.norm(q-lookback)


def _diagram(frame, row, distance, match, paved, elev, chunks, ident, noise):
    _, fid, near, travel, width = match
    if near[2].deck or exitsigns._on_deck(near[6], chunks, 3.):
        return None, 'deck'
    a = row['straight']
    main, turn = row['branches'][a], row['branches'][1-a]
    side = 1 if a == 0 else -1
    def legend(b):
        return ([b['route']] if b['route'] else [], [signmesh.clean(n) for n in b['names'][:3]])
    through = legend(main)
    refs, names = legend(turn)
    branches = [dict(side=side, routes=refs, names=names, number='', ramp_id=turn['way'],
                     toll=turn.get('toll') is True)]
    through_toll = main.get('toll') is True
    w, h = frinterchange._size('D42', branches, through, through_toll=through_toll)
    obj = dict(id=ident, exit={'label': _label(turn)})
    across = np.array([travel[1], -travel[0]])
    at = near[6][:2]
    outline = exitsigns._outlines(paved)
    for verge in (2., 1.35, 3., 4., 5.5, 7.):
        centre = at + across*(width/2.+verge+w/2.)
        if not exitsigns._clear(centre, w/2+.5, outline) or exitsigns._on_deck(centre, chunks, w/2+1.):
            continue
        sign = exitsigns._make_sign(obj, 'advance', centre, travel, at, frame, elev, side, w, h,
                                    f'{distance} m', distance, ground_clearance=1.1, french_shoulder=True)
        if sign and (noise is None or noise.clear(sign, paved)):
            return dict(sign, interchange='D42', branches=branches, through=through,
                        through_toll=through_toll, fr_pavement=fid), 'placed'
    return None, 'roadside_clearance'


def _represented(existing, row, match):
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
    for row in sorted(found, key=lambda r: (not r.get('verified'), r['id'])):
        def record(reason, stage=None, distance=None, **extra):
            if diagnostics is not None:
                diagnostics.append(dict(id=row['id'], way=row['way'], reason=reason, stage=stage,
                                        station_m=distance, **extra))

        if not row['eligible']:
            record(row['reason'] or 'missing_source')
            continue
        path = exitsigns._xy(frame, row['approach'])
        geom = exitsigns._station_data(path)
        arc = geom[2]
        length = float(arc[-1])
        stations = tuple(_stations(row, arc))
        if not stations:
            record('tunnel' if any(s['tunnel'] for s in row['spans']) else 'short_approach')
        for stage, distances, overhead in stations:
            ident = -10**12-row['id']*2-int(stage == 'final')
            for distance in distances:
                at = length-distance
                if at < 12.:
                    record('short_approach', stage, distance)
                    continue
                q, travel, _ = exitsigns._station(path, at, geom)
                if not (x0-MARGIN < q[0] < x1+MARGIN and y0-MARGIN < q[1] < y1+MARGIN):
                    continue
                span = next((s for s in row['spans'] if arc[s['start']] <= at < arc[s['end']]), None)
                if not span or span['tunnel']:
                    record('tunnel' if span else 'source', stage, distance)
                    continue
                if overhead and span['lanes'] != sum(b['lanes'] for b in row['branches']):
                    record('unassigned', stage, distance)
                    continue
                if not _visible(path, geom, at, q, travel):
                    record('sightline', stage, distance)
                    continue
                paved = frsigndecks.pavements(context.pavements(frame, frinterchange._lonlat(frame, [q])),
                                               chunks, links=True)
                match = throughsigns._candidate(paved, q, travel, [span['way']], exact=True,
                                                classes=('motorway', 'trunk'), link=span['link'])
                if match is None or match[0] > frentrygantries.MATCH_M:
                    record('pavement', stage, distance)
                    continue
                if _represented(existing, row, match):
                    record('represented', stage, distance)
                    break
                if overhead:
                    sign, reason = _overhead(frame, row, span['way'], match, paved, box, elev, chunks, ident)
                else:
                    sign, reason = _diagram(frame, row, distance, match, paved, elev, chunks, ident, noise)
                if sign is None:
                    record(reason, stage, distance)
                    continue
                if euguardrails.country_at(frame, sign['centre']) != 'FR':
                    record('outside_france', stage, distance)
                    continue
                if not signlayout.owns(box, sign):
                    record('tile_owner', stage, distance)
                    break
                if any(signlayout.reading_conflict(sign, other) for other in (*existing, *placed)):
                    record('reading_distance', stage, distance)
                    continue
                if not frmotorway_layout._support_clear(sign, [*existing, *placed]):
                    record('support_overlap', stage, distance)
                    continue
                sign.update(fr_decision=row['id'], fr_stage=stage, fr_station_m=distance, fr_way=span['way'],
                            fr_lanes=frentrygantries._lane_count(match[2], span['way']))
                if overhead:
                    sign = frhighwaysigns.finalize(sign)
                placed.append(sign)
                owns = owner_box is None or signlayout.owns(owner_box, sign)
                record('placed' if owns else 'tile_owner', stage, distance, centre=sign['centre'])
                break
    return placed
