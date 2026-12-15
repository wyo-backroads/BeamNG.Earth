"""One overhead guide at an explicitly signed fork between motorway entry links."""
from functools import lru_cache
import hashlib
import json
import logging
import os
from pathlib import Path

import numpy as np

import dnp
import guidesight
import exitsigns
import frhighwaysigns
import frmotorway_layout
import frsigndecks
import geodesy
import railtags
import roads
import signlayout
import throughsigns


DATA = Path(__file__).with_name('data') / 'fr_entry_gantries.json'
# Only try the remaining two-lane stretch. An upstream one-lane approach
# cannot safely show drivers their lanes yet.
STATIONS = (27., 20., 34., 42., 15.)
MATCH_M = 4.
MIN_LEAD_M = 3.
LOG = logging.getLogger('earthd.frentrygantries')
LAYOUT_VERSION = 'entry-intervals-3'


@lru_cache(maxsize=1)
def catalogue():
    from frdistanceboards import Index

    try:
        raw = DATA.read_bytes()
        doc = json.loads(raw)
        if doc['format'] == 1:
            rows = [dict(point=row['approach'][-1], entry=row) for row in doc['entries']]
            return hashlib.sha256(raw).hexdigest()[:16], Index(rows)
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None, Index(())


def version():
    digest = catalogue()[0]
    return f'{LAYOUT_VERSION}:{digest}' if digest else None


@lru_cache(maxsize=1)
def _by_way():
    return {str(item['entry']['way']): item['entry']
            for cell in catalogue()[1].cells.values() for item in cell}


def lanes_fit(width, lanes):
    """Room for the painted lanes and both edge strips on the existing ribbon."""
    return width is not None and width >= lanes * 3. + .50


def _merged_link(feats, i, table):
    """Recognize an exact, directed widening inside a merged approach.

    Overture may use the upstream count for both source ways. Require the two
    contiguous ranges, a known upstream count and the signed source's endpoints.
    Never infer a widening from available width or nearby sign coordinates.
    """
    parts = sorted((a, b, railtags.way_id(str(w)) or '') for w, a, b in table.for_feature(i))
    if len(parts) != 2:
        return
    (a, cut, before), (other_cut, b, wid) = parts
    row = _by_way().get(wid)
    if not row or not before or before == wid or not 0. < cut < 1.:
        return
    if not np.isfinite((a, other_cut, b)).all() or max(abs(a), abs(cut-other_cut), abs(1.-b)) > 1e-6:
        return
    mapped = {str(w): tags or {} for _, _, w, tags in roads.lane_tag_parts(feats, i)}
    previous = row.get('upstream')
    prior = str(mapped.get(before, {}).get('lanes') or '')
    if previous:
        if str(previous['way']) != before or (prior and prior != str(previous['lanes'])):
            return
        prior = str(previous['lanes'])
    count = sum(branch['lanes'] for branch in row['branches'])
    signed = mapped.get(wid, {}).get('lanes')
    if prior not in tuple(map(str, range(1, count))) or (signed and str(signed) != str(count)):
        return
    rings = feats.parts(i)
    if len(rings) != 1 or len(rings[0]) != 1 or len(rings[0][0]) < 2:
        return
    path = row['approach']
    frame = geodesy.EnuFrame(path[-1][1], path[-1][0])
    start, fork = exitsigns._xy(frame, [path[0], path[-1]])
    line = exitsigns._xy(frame, rings[0][0])
    arc = exitsigns._station_data(line)
    station = exitsigns._station(line, cut*arc[2][-1], arc)
    if station is None or max(dnp.norm(station[0]-start), dnp.norm(line[-1]-fork)) > MATCH_M:
        return
    return [(a, b, way, dict(mapped.get(way, {}), lanes=n))
            for (a, b, way), n in zip(parts, (prior, str(count)))]


def entry_lane_parts(feats):
    """Cached source evidence shared by paint and signs, without altering road geometry."""
    if (memo := feats.__dict__.get('_fr_entry_lanes')) is not None:
        return memo
    result = {}
    table = feats.rules.get('src_ways')
    classes = feats.attrs.get('class')
    subclass = feats.rules.get('subclass')
    if table is not None and classes is not None and subclass is not None:
        for i in np.flatnonzero(classes == 'motorway'):
            if (roads._rule_value(subclass, i) == 'link'
                    and roads._rule_value(feats.rules.get('oneway'), i) == 1
                    and (rows := _merged_link(feats, int(i), table))):
                result[int(i)] = rows
    return feats.__dict__.setdefault('_fr_entry_lanes', result)


def signed_approach(feats, i, spec, ws):
    """A verified one-to-two-lane entry fork on an unchanged road ribbon."""
    import euguardrails
    import franceroads

    if not (franceroads.enabled(spec) and franceroads.freeway_link(spec) and spec.dir == 1
            and roads.lane_layout(spec)[1] == 1 and euguardrails.enabled()):
        return None
    parts = entry_lane_parts(feats).get(i)
    if not parts or roads.level_ranges(feats, i):
        return None
    before, after = parts
    if (before[3].get('lanes'), after[3].get('lanes')) != ('1', '2'):
        return None
    if not lanes_fit(spec.width if ws is None else float(np.min(ws)), 2):
        return None
    return after[0], after[3]


def deck_paint(frame, feats, i, spec, line):
    """An exact signed deck within a merged source may have more lanes than its ground lead.

    Limit the correction to a whole verified signed interval. A nearby deck, narrower
    span, ambiguous source, or partial overlap keeps the original paint and lane count.
    The solver, drive surface and road widths always retain their original inputs.
    """
    import euguardrails
    import franceroads
    import signroads

    if not (franceroads.ON and spec.link and spec.oneway and spec.cls == 'motorway'
            and spec.dir == 1 and spec.lanes == 1 and euguardrails.enabled() and len(line) >= 2):
        return spec
    ids = signroads.way_ids(feats, i) | {exitsigns._way_id(signroads.feature_id(feats, i))}
    for wid in sorted(w for w in ids if w is not None):
        row = _by_way().get(str(wid))
        if not row or sum(b['lanes'] for b in row['branches']) != 2 or not lanes_fit(spec.width, 2):
            continue
        if any(str(w) == str(wid) and (tags or {}).get('lanes') not in (None, 2, '2')
               for _, _, w, tags in roads.lane_tag_parts(feats, i)):
            continue
        guide = exitsigns._xy(frame, row['approach'])
        if dnp.norm(line[[0, -1], :2] - guide[[0, -1]], axis=1).max() <= MATCH_M:
            return spec._replace(lanes=2, france=True)
    return spec


def _lane_count(near, way):
    """Use the local count only for a station inside that verified source range."""
    _, _, spec, line, k, t, _, _ = near
    interval = getattr(spec, 'entry_lanes', None)
    if interval and interval[0] == way:
        _, start, end, count = interval
        arc = exitsigns._station_data(line)[2]
        at = arc[k] + t*(arc[k+1]-arc[k])
        if start*arc[-1] <= at <= end*arc[-1]:
            return count
    return spec.lanes


def _boards(row):
    content = []
    for i, branch in enumerate(row['branches']):
        names, lanes = branch['names'], branch['lanes']
        label = dict(ref='', direction='', names=names, routes=[branch['route']],
                     fr_blocks=[dict(colour='blue', names=names, toll=branch.get('toll', False))])
        if i == row['straight']:
            label['fr_through_lane_count'] = lanes
        else:
            label.update(fr_entry_arrow=2*i-1, fr_branch_lanes=lanes)
        content.append(label)
    side = 1 if row['straight'] == 0 else -1
    lanes = sum(branch['lanes'] for branch in row['branches'])
    boards = frhighwaysigns.planned_panels(content[row['straight']], content[1-row['straight']], lanes, '', side)
    return boards, lanes, side


def _represented(assembly, existing, fid, point, travel):
    # A mapped assembly on this same approach already gives the driver a
    # choice. Nearby signs on a parallel or crossing road stay independent.
    if any(other.get('fr_pavement') == fid and 'panels' in other
           and dnp.dot(travel, other['travel']) > .94
           and dnp.norm(point - np.asarray(other['centre'][:2])) <= 65.
           for other in existing):
        return 'duplicate'
    if not frmotorway_layout._support_clear(assembly, existing):
        return 'support_overlap'


def _debug(pavements, q, travel, way):
    """Explain the station filter on demand. Never used to relax placement."""
    candidates = [r for r in pavements if exitsigns._way_matches(r[0], r[1], (way,))]
    near = exitsigns._nearest(q, candidates)
    if near is None:
        return 'source', {}
    offset, fid, spec, *_, tangent = near
    details = dict(road=fid, offset_m=offset, road_lanes=spec.lanes, road_class=spec.cls,
                   link=bool(spec.link), oneway=bool(spec.oneway))
    if not spec.link or not spec.oneway or spec.cls != 'motorway':
        return 'classification', details
    if offset > MATCH_M:
        return 'tolerance', details
    if dnp.dot(tangent * (spec.dir or 1), travel) < .8:
        return 'direction', details
    return 'source', details


def placements(frame, context, box, elev, chunks=(), left_hand=False, existing=(), *,
               diagnostics=None, owner_box=None):
    """Fit against rendered pavements and give every assembly one tile owner.

    The planner may include its neighbours' assemblies for obstacle checks.
    owner_box distinguishes that planning halo from a tile that draws the sign.
    """
    trace = os.getenv('BNE_FR_ENTRY_DEBUG', '').lower() in ('on', 'true', '1')
    observe = trace or diagnostics is not None
    if left_hand and not observe:
        return []
    x0, y0, x1, y1 = box
    pad = max(STATIONS) + MATCH_M
    lat, lon, _ = frame.enu_to_geodetic(np.array([x0-pad, x0-pad, x1+pad, x1+pad]),
                                        np.array([y0-pad, y1+pad, y0-pad, y1+pad]), 0.)
    _, index = catalogue()
    placed = []
    for item in index.query(float(lon.min()), float(lat.min()), float(lon.max()), float(lat.max())):
        row = item['entry']
        path = exitsigns._xy(frame, row['approach'])
        geometry = exitsigns._station_data(path)
        length = geometry[2][-1]
        boards, lanes, side = _boards(row)
        wid = row['way']

        def record(reason, station=None, **details):
            if not observe:
                return
            event = dict(way=wid, reason=reason, station_m=station, approach_m=float(length),
                         required_lanes=lanes, tolerance_m=MATCH_M,
                         minimum_m=(station or min(STATIONS))+MIN_LEAD_M, **details)
            if diagnostics is not None:
                diagnostics.append(event)
            if trace:
                LOG.info('French entry gantry %s', json.dumps(event, default=str))

        if left_hand:
            record('left_hand')
            continue
        if length < min(STATIONS)+MIN_LEAD_M:
            record('short_approach')
            continue
        if len(boards) != 2:
            record('panels')
            continue
        obj = dict(id=-wid, through={'main_ids': [wid]})
        pavements = frsigndecks.pavements(context.pavements(frame, row['approach']), chunks)
        for distance in STATIONS:
            if length < distance + MIN_LEAD_M:
                record('short_approach', distance)
                continue
            q, travel, _ = exitsigns._station(path, length-distance, geometry)
            match = throughsigns._candidate(pavements, q, travel, (wid,), exact=True,
                                            classes=('motorway',), link=True)
            if match is None:
                if observe:
                    failure, evidence = _debug(pavements, q, travel, wid)
                    record(failure, distance, **evidence)
                continue
            offset, fid, near, _, _ = match
            count = _lane_count(near, wid)
            evidence = dict(road=fid, offset_m=offset, road_lanes=near[2].lanes, lanes=count) if observe else {}
            if offset > MATCH_M or count != lanes:
                record('tolerance' if offset > MATCH_M else 'lanes', distance, **evidence)
                continue
            attempts = ('cantilever', 'gantry') if row.get('cantilever') else ('gantry',)
            assembly = None
            for support in attempts:
                panels = [dict(p, fr_support=support) for p in boards]
                assembly = throughsigns._assembly(frame, obj, pavements, q, travel, box, elev, chunks, None,
                    side=side, allow_outside=True, branch_panels=panels, check_span=True, match=match)
                if assembly is not None:
                    break
                record('clearance', distance, support=support, **evidence)
            if assembly is None:
                continue
            if not guidesight.readable(frame, elev, assembly, path, length-distance, near[2].kmh or 70.,
                                       lanes, distance, chunks, (*existing, *placed)):
                record('obscured', distance, sight=assembly['fr_sight'], **evidence)
                continue
            # All tiles stop at the same first feasible station, including a
            # rejection on ownership or an assembly already covering this fork.
            if not signlayout.owns(box, assembly):
                record('tile_owner', distance, **evidence)
            elif conflict := _represented(assembly, [*existing, *placed], fid, q, travel):
                record(conflict, distance, **evidence)
            else:
                # The through register's centre follows the lettering. Its down
                # arrows follow the actual paint, even on unequal-width panels.
                import franceroads
                drive, _ = franceroads.paint_layout(near[2]._replace(width=match[4], lanes=lanes))
                straight = row['straight']
                first = row['branches'][0]['lanes'] if straight else 0
                count = row['branches'][straight]['lanes']
                assembly['fr_entry_centres'] = [drive*((j+.5)/lanes-.5)
                                                for j in range(first, first+count)]
                placed.append(assembly)
                owns = owner_box is None or signlayout.owns(owner_box, assembly)
                record('placed' if owns else 'tile_owner', distance,
                       support=assembly.get('fr_support', 'gantry'), centre=assembly['centre'], **evidence)
            break
    return placed
