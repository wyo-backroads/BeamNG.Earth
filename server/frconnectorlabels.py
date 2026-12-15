"""Route evidence for channelized French local roads meeting motorways.

Keep direction evidence separate from the inferred lane/median profile. Only
the sign planner sees these extra attributes and unbroken connector traces.
"""
from collections import defaultdict
import numpy as np

import dnp
import fast
import frdecisiondata
import frrestrictionevents
import frrouteinfo
import frrouterefs


def context(frame, inputs, bridges, ways, tags, elev, existing):
    """Retain source endpoints and restriction member IDs over merged segments.

    A through bridge in the local graph is for reachability only. Supports
    still need a real verge and the ordinary deck clearance checks.
    """
    import roads
    import osmtags

    result = []
    by_id = defaultdict(list)
    for fid, _, line, _ in existing:
        by_id[fid].append(line)
    sources = dict(inputs)
    for fid, (f, i, sp) in bridges.items():
        if sp.link and sp.cls in ('motorway', 'trunk') and fid not in sources:
            sources[fid] = (f, i, sp)
            ways[fid] = osmtags.way_id(frrouteinfo._value(f, i, 'src_record'))
    for fid, (f, i, sp) in sources.items():
        if sp.cls not in ('motorway', 'trunk', 'primary', 'secondary', 'tertiary', 'unclassified'):
            continue
        if not sp.link and sp.cls == 'motorway':
            continue
        flags = tags.setdefault(fid, {})
        rules = f.rules
        if ('oneway' in rules and sp.median and sp.oneway and not sp.link
                and not rules['oneway'].for_feature(i)
                and not frrouteinfo._value(f, i, 'osm_oneway')):
            # An inferred pair next to a slip need not be a legal one-way.
            flags['source_two_way'] = True
        if 'src_ways' in rules and (rows := rules['src_ways'].for_feature(i)):
            flags['source_ways'] = tuple(osmtags.way_id(str(row[0])) for row in rows)
            flags['endpoint_ways'] = flags['source_ways'][0], flags['source_ways'][-1]
        if 'connectors' in rules and (rows := rules['connectors'].for_feature(i)):
            parts = f.parts(i, f.xy_in(frame))
            if len(parts) == 1 and parts[0] and len(parts[0][0]) >= 2:
                endpoints = {s: key for key, s, _ in rows if s in (0., 1.)}
                flags['endpoints'] = [(endpoints.get(s), parts[0][0][idx]) for s, idx in ((0., 0), (1., -1))]
        if not sp.link:
            continue
        spans = roads.bridge_parts(f, i)
        if not spans:
            continue
        # A halo can already contain this ID but only on one side of
        # the bridge. Keep each actual ground stub once, then the deck.
        for part in [*spans, *roads.ground_parts(f, i)]:
            if len(part) < 2:
                continue
            lon, lat = np.asarray(part)[:, :2].T
            line = np.column_stack(frame.geodetic_to_enu(lat, lon, elev(lat, lon)))
            if any(dnp.norm(line[0, :2]-p[0, :2]) < 5. and dnp.norm(line[-1, :2]-p[-1, :2]) < 5.
                   for p in by_id[fid]):
                continue
            if any(part is span for span in spans):
                flags.setdefault('connector_decks', []).append(line)
            result.append((fid, sp, line, float(lon.mean())))
    return result


def _paths(graph):
    if not hasattr(fast._ef, 'connector_paths'):
        return []
    parts, points, meta = [], [], []
    stop = 0
    connectors = {}
    restrictions = set()
    via_ways = set()
    members = []
    banned = frrestrictionevents._bundle()[0]
    for i, (sp, line, way, ring) in enumerate(graph.parts):
        tags = graph.route_tags.get(graph.ids[i], {})
        if (ring or tags.get('roundabout_restricted') or sp.cls in ('residential', 'living_street')
                or (sp.oneway and not sp.dir) or len(line) < 2):
            continue
        kind = 1 if sp.link else 2 if sp.cls == 'motorway' else 0
        sense = sp.dir if sp.oneway and not tags.get('source_two_way') else 0
        ids = [0, 0]
        first, last = tags.get('endpoint_ways') or (way, way)
        for k, (key, p) in enumerate(tags.get('endpoints', ())):
            if key and dnp.norm(line[-k, :2] - p) <= 5.:
                ids[k] = connectors.setdefault(key, len(connectors)+1)
        members.append(tags.get('source_ways') or (first, last))
        for source in set(members[-1]):
            for _, _, to, via in banned.get(source, ()):
                if isinstance(via, int):
                    restrictions.add((source, to))
                elif isinstance(via, list):
                    via_ways.add((source, *via, to))
        parts.append(i)
        points.append(line)
        stop += len(line)
        meta.append((stop, kind, sense, first or 0, last or 0, *ids))
    if not points or len(parts) > 8192 or stop > 1_000_000:
        return []
    found = fast._ef.connector_paths(np.ascontiguousarray(np.concatenate(points), dtype=float),
                                     meta, sorted(restrictions))

    def key(p):
        return parts[p[0]], p[1]

    def forbidden(approach, path):
        # Via-way restrictions depend on the actual prefix. Do not ban
        # the same turn from an unrelated feeder sharing its final edge.
        seq = []
        for i, sense in (approach, *path):
            for source in members[i][::sense]:
                if not seq or seq[-1] != source:
                    seq.append(source)
        return any(tuple(seq[j:j + len(rule)]) == rule for rule in via_ways
                   for j in range(len(seq) - len(rule) + 1))

    result = []
    for approach, paths in found:
        legal = [path for path in paths if not via_ways or not forbidden(approach, path)]
        if len({path[0] for path in legal}) >= 2:
            result.append((key(approach), [[key(k) for k in path] for path in legal]))
    return result


def _arm(graph, key):
    import frlocaldirections as ld
    i, sense = key
    sp, line, way, ring = graph.parts[i]
    if graph.route_tags.get(graph.ids[i], {}).get("source_two_way"):
        sp = sp._replace(oneway=False, dir=0)
    return ld.Arm(i, sp, line[::sense], way, sense, ring, True)


def _identity(frame, graph, arm):
    # The same ENU vertex can round to adjacent 1e-7 degree coordinates
    # in adjacent WorldFrames. Prefer the original shared connector ID.
    import frlocaldirections as ld
    fid = graph.ids[arm.part]
    for key, xy in graph.route_tags.get(fid, {}).get('endpoints', ()):
        if key and dnp.norm(arm.vertex[:2] - xy) < 5.:
            return f'junction/{fid}/{key}/{arm.sense}'
    return ld._guide_id(frame, graph, arm)


def _catalogue(frame, box):
    x0, y0, x1, y1 = box
    lat, lon, _ = frame.enu_to_geodetic(np.array([x0-800, x1+800, x0-800, x1+800]),
                                      np.array([y0-800, y0-800, y1+800, y1+800]), 0.)
    return list(frdecisiondata.query((min(lon), min(lat), max(lon), max(lat))))


def _through(row):
    return row['branches'][row['straight']]


def _legend(graph, path, catalogue, labels, entries):
    import frlocaldirections as ld
    end = _arm(graph, path[-1])
    tags = graph.route_tags.get(graph.ids[end.part], {})
    via = [graph.ids[i] for i, _ in path]
    if end.spec.cls == 'motorway':
        if end.way is None:
            return None
        links = [graph.route_tags.get(graph.ids[i], {}).get('linked_route') for i, _ in path[:-1]]
        ids = {end.way, *(r['way'] for r in links if r and r.get('way'))}
        # An upstream motorway fork can corroborate the same downstream
        # carriageway with a verified itinerary, including a merged way.
        options = []
        for row in catalogue:
            if not row['eligible'] or row['kind'] == 'connector' or row.get('straight') is None:
                continue
            branch = _through(row)
            provenance = branch.get('provenance', {})
            if not ids.intersection([branch['way'], *provenance.get('path', [])]):
                continue
            if branch.get('names') and branch.get('route'):
                options.append((tuple(branch['names']), branch['route']))
        route = frrouterefs.labels(tags.get('ref') or next((r['ref'] for r in links if r and r.get('ref')), ''))
        if options and len({ref for _, ref in options}) == 1:
            names, ref = options[0]
            common = [name for name in names if all(name in other for other, _ in options)]
            if common:
                return dict(names=common, ref=ref, evidence='connected_carriageway', via=via,
                            colour='blue', symbol='motorway')
        if route:
            return dict(names=[route[0]], evidence='route', via=via, colour='blue', symbol='motorway')
        return None
    out = ld._destination(graph, end, labels, entries)
    if not out:
        return None
    return dict(out, via=via)


def supplement(frame, graph, box, sites, labels, entries, french, audit):
    import frlocaldirections as ld
    decisions = _paths(graph)
    if not decisions:
        return
    catalogue = _catalogue(frame, box)
    for incoming, paths in decisions:
        approach = _arm(graph, (incoming[0], -incoming[1]))
        if not ld._near_box(box, approach.vertex, ld.ADVANCE_REACH_M) or not french(*approach.vertex):
            continue
        known = sites.get(approach.key)
        if known and (not known.plan.get('guided') or any(
                p.get('evidence') in ('destination', 'connected_sign') for _, p in known.outlets)):
            continue
        if not any(graph.parts[i][0].link and graph.parts[i][0].cls == 'motorway'
                   for path in paths for i, _ in [incoming, *path]):
            continue
        if not any(_arm(graph, p[-1]).spec.cls != 'motorway' for p in paths):
            continue
        if any(r['eligible'] and r['way'] == approach.way for r in catalogue):
            continue
        branches = defaultdict(list)
        for path in paths:
            branches[path[0]].append(path)
        leaves = {key:_arm(graph, key) for key in branches}
        turns = ld._outbound_turns(approach, leaves.values())
        # Keep the local continuation straight if a slip starts more
        # tangent to the incoming curve than the continuation itself.
        if not approach.spec.link and len(leaves) == len(turns) == 2:
            through = [a for a in leaves.values() if not a.spec.link]
            if len(through) == 1:
                direct = through[0]
                slip = next(a for a in leaves.values() if a.spec.link)
                alpha, beta = turns[direct.key][1], turns[slip.key][1]
                if abs(alpha) < 33. and abs(alpha-beta) > 6.:
                    turns[direct.key] = 'straight', alpha
                    turns[slip.key] = ('left' if beta > alpha else 'right'), beta
        if len(turns) != len(leaves) or len({turn for turn, _ in turns.values()}) != len(turns):
            continue
        outlets = []
        for key, group in branches.items():
            # Prefer the direct public continuation over a second ramp
            # reached only by taking another signed decision downstream.
            def rank(path):
                return sum(graph.parts[i][0].link for i, _ in path), len(path)
            best = min(map(rank, group))
            choices = [path for path in group if rank(path) == best]
            if len({path[-1] for path in choices}) > 1:
                continue
            data = _legend(graph, choices[0], catalogue, labels, entries)
            if data:
                # At the end of a ramp, the continuing public route matters
                # as much as the turn, even when no approach diagram fits.
                short = dnp.norm(approach.line[0, :2] - approach.line[-1, :2]) < 65.
                if (approach.spec.link or short) and turns[leaves[key].key][0] == 'straight':
                    data['itinerary'] = True
                outlets.append((leaves[key], dict(data, source='route', live_destination=True,
                                                  guide_turn=turns[leaves[key].key][0])))
        ld._distinct_headings(outlets)
        if len(outlets) != len(leaves):
            continue
        # Only mapped, directed and unambiguous legends can replace a
        # route-only branch. Never reuse the text from the other exit.
        for row in catalogue:
            if row['way'] != approach.way or row['kind'] != 'connector':
                continue
            at = frame.geodetic_to_enu(*row['approach'][-1][::-1], 0.)
            if dnp.norm(np.asarray(at[:2])-approach.vertex[:2]) > 6.:
                continue
            for leave, panel in outlets:
                for branch in row['branches']:
                    if (branch['way'] == leave.way and branch.get('source') == 'mapped'
                            and branch.get('names') and sum(a.way == leave.way for a, _ in outlets) == 1):
                        panel.update(names=list(branch['names'])[:2], evidence='mapped_destination')
        ident = _identity(frame, graph, approach)
        plan = dict(id=ident, junction='intersection', guided=True, channelized=True, connector=True,
                    advance_m=95. if (approach.spec.kmh or 0.) >= 70. else 70.)
        decks = [line for tags in graph.route_tags.values() for line in tags.get('connector_decks', ())]
        if decks:
            plan['avoid_decks'] = decks
        if audit is not None:
            audit.pop(approach.key, None)
        sites[approach.key] = ld.Site(plan, approach, outlets, False)
