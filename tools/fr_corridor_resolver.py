"""French offline policy over directed sign and regional routing graphs."""
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import groupby
from math import hypot

from build_fr_exit_fallbacks import delta, public, routes
from direction_resolver import Evidence, access_paths, corridor, reconcile, unique
from extract_fr_direction_network import is_public
import exitsigns
import frdestinations


@lru_cache(maxsize=16384)
def name_key(value):
    key = frdestinations.key(value)
    return frdestinations.ALIASES.get(key, key)


def _major(leg):
    return leg.tags.get('highway') in ('motorway', 'trunk') or (
        not leg.tags.get('highway', '').endswith('_link') and exitsigns.is_expressway(leg.tags))


def _route(leg):
    return routes(leg.tags)


def _names(leg):
    """Only whole-carriageway legends, never all names from several separate lane groups."""
    suffix = ':backward' if exitsigns._direction(leg.tags) == -1 else ':forward'
    text = leg.tags.get('destination' + suffix, leg.tags.get('destination', ''))
    if not text:
        blocks = leg.tags.get('destination:lanes' + suffix, leg.tags.get('destination:lanes', '')).split('|')
        if len(set(blocks)) == 1:
            text = blocks[0]
    if '|' in text:
        return ()
    return tuple(dict.fromkeys(n.strip() for n in text.split(';') if 1 < len(n.strip()) <= 90))


def _relations(restrictions):
    """Movement-specific destination_sign relations. Do not guess the scope of missing members."""
    result = defaultdict(list)
    if not restrictions:
        return result
    for ident, tags, members in restrictions.signs:
        if not is_public(tags) or any(tags.get(k) in ('yes', 'designated') for k in ('foot', 'hiking', 'bicycle')):
            continue
        indices = {(typ, role): unique(i for t, i, r in members if (t, r) == (typ, role))
                   for typ, _, role in members}
        key = (indices.get(('w', 'from')), indices.get(('n', 'via')) or indices.get(('n', 'intersection')),
               indices.get(('w', 'to')))
        if None in key:
            continue
        names = tuple(s.strip() for s in tags.get('destination', '').split(';') if s.strip() and '|' not in s)
        if names:
            result[key].append(Evidence('relation', f'r{ident}', restrictions.source, names,
                                        'destination_sign from, junction and to members match', {}))
    return result


def _direct(branch, incoming, first, node, graph, revision, relations, overture):
    """Keep explicit wording in its original order and distinguish mapped from reviewed."""
    items = list(relations.get((incoming.way, node, first.way), ()))
    names = tuple(branch['names'])
    if names and branch['source'] == 'verified':
        items.append(Evidence('reviewed', f'w{incoming.way}', 'fr_entry_gantries.json', names,
                              'reviewed entry inventory', {}))
    elif names and branch['source'] == 'mapped':
        source_way = incoming.way if branch['evidence'] == 'destination:lanes' else first.way
        category = 'mapped'
        if branch['evidence'] == 'onward_destination':
            category = 'onward'
            source_way = branch.get('onward_way', branch['path'][-1])
        items.append(Evidence(category, f'w{source_way}', revision(source_way), names, branch['evidence'], {}))
    if overture is not None:
        from overture_destinations import match
        records = match(overture, incoming.way, node, first.way, graph.point(incoming.nodes[-2]),
                        graph.point(node), graph.point(first.nodes[1]))
        for rule in records:
            record = f"{rule['from_segment_id']}#{rule['ordinal']}"
            items.append(Evidence('rule', record, rule['release'], tuple(rule['names']),
                                  'scoped Overture destination', dict(rule=rule)))
    return items


def _governed(route, previous, options):
    """A connector with more than one possible exit is a decision of its own.
    After reaching a numbered mainline only its unique continuation can be followed.
    """
    if _major(previous):
        return unique(leg for leg in options if _major(leg) and route in _route(leg))
    leg = unique(options)
    if leg and (leg.tags['highway'].endswith('_link') or (_major(leg) and route in _route(leg))):
        return leg


def _controls(graph, incoming, first, branch, allowed, length, revision, schemes, mapped):
    """Trace to the first applicable mainline legend, then test continuity at later forks."""
    route = branch['route']
    if not route or (_major(first) and route not in _route(first)):
        return [], 'no_single_corridor'

    def anchor(edge):
        return _major(edge) and route in _route(edge) and _names(edge)

    def onward(previous, options):
        return _governed(route, previous, options)

    trace, stop = corridor(graph, incoming, first, allowed, onward, length, 55_000, anchor=anchor)
    # Repetition of one label over several pieces of the same road is not
    # independent support. Prefer controls still signed at subsequent choices.
    signs, path, decisions = [], [], []
    via = []
    before = incoming
    for leg, distance in trace:
        if path and len(graph.next.get(leg.nodes[0], ())) > 1:
            via.append([leg.nodes[0], before.way, leg.way])
        before = leg
        if not path or leg.way != path[-1]:
            path.append(leg.way)
        if not _major(leg) or route not in _route(leg):
            continue
        names = _names(leg)
        if not names:
            continue
        if not signs or names != signs[-1][0]:
            if not signs:
                decisions = list(via)
            signs.append((names, leg.way, distance, tuple(path)))
    if not signs:
        return [], stop
    names, source, distance, steps = signs[0]
    # Use the whole known transition when entering from a numbered mainline.
    # A single-road match only ranks controls proven along this direction.
    refs = [route]
    if _major(incoming) and len(_route(incoming)) == 1 and route not in _route(incoming):
        refs.insert(0, _route(incoming)[0])
    candidates = []
    for index, name in enumerate(names):
        if not frdestinations.is_green(name):
            continue
        key = name_key(name)
        # A destination explicitly directed onto an earlier slip cannot
        # justify sending people further along the mainline. Prefer labels
        # also present on the intervening through movements.
        owners = [(after, mapped.get((node, before), {}).get(key, ()))
                  for node, before, after in decisions]
        if any(ways and after not in ways for after, ways in owners):
            continue
        consistent = sum(bool(ways) for _, ways in owners)
        persists = 0
        for onward_names, _, _, _ in signs[1:]:
            if key not in map(name_key, onward_names):
                break
            persists += 1
        official = None
        if schemes:
            from fr_liaisons import support
            official = support(name, refs)
        proof = dict(path=list(steps), distance_m=distance, wording=list(names),
                     continuation=[s[1] for s in signs[1:1+persists]], destination=key)
        if decisions:
            proof['via'] = decisions
        if official:
            proof['scheme'] = official
        rank = (-consistent, -persists, not official, index)
        item = Evidence('downstream', f'w{source}', revision(source), (name,),
                        'unique onward carriageway, continuous mapped control', proof)
        candidates.append((rank, item))
    return [c for _, c in sorted(candidates)], 'no_distinct_control' if candidates else 'no_control'


def _apply(branch, item, conflicts, counters):
    if conflicts:
        branch['conflicts'] = conflicts
    if not item:
        branch['confidence'] = 'reference' if branch['route'] else 'unknown'
        return
    counters[item.kind] += 1
    branch['confidence'] = ('reviewed' if item.kind == 'reviewed' else
                            'mapped' if item.kind in ('relation', 'mapped', 'rule') else 'inferred')
    if item.kind == 'onward':
        branch['source'] = 'inferred'
    elif item.kind not in ('reviewed', 'mapped'):
        branch.update(names=list(item.names), evidence=item.kind, source=branch['confidence'])
    branch['provenance'] = dict(record=item.record, revision=item.revision, reason=item.reason,
                                category=item.kind, **item.details)


def _bridge_controls(graph, decisions, allowed, length, counters, local):
    """Carry a named control between two independently signed movements.

    A through road may be blank beside an exit serving another destination.
    Keep the latter intact. Join upstream and downstream evidence only along
    a unique numbered mainline, then take the exact signed exit. A shorter
    alternative to the same town need not be the signed route.
    """
    proposals = defaultdict(list)
    towns = {name_key(g.name) for g in local.graph.goals if g.kind in ('city', 'town')} if local else set()

    def observed(branch):
        return branch.get('confidence') in ('mapped', 'reviewed') and branch['names']

    for (node, way), row in decisions.items():
        if not row['eligible']:
            continue
        for source in row['branches']:
            route = source['route']
            if not route or not observed(source) or source.get('conflicts'):
                continue
            before = unique(e for e in graph.prev[node] if e.way == way)
            first = unique(e for e in graph.next[node] if e.way == source['way'])
            if before is None or first is None or (_major(first) and route not in _route(first)):
                continue
            trace, _ = corridor(graph, before, first, allowed,
                                lambda p, legal: _governed(route, p, legal), length, 55_000)
            pending, path = [], []
            active = {name_key(n): i for i, n in enumerate(source['names'])
                      if frdestinations.is_green(n) or name_key(n) in towns}
            for edge, offset in trace:
                joint = edge.nodes[0]
                if path and len(graph.next[joint]) > 1:
                    row_at = decisions.get((joint, before.way))
                    if not row_at or not row_at['eligible']:
                        break
                    arms = row_at['branches']
                    through = unique(b for b in arms if b['way'] == edge.way)
                    if not through or through['route'] != route or any(b.get('conflicts') for b in arms):
                        break
                    for arm in arms:
                        if not observed(arm):
                            continue
                        turn = unique(e for e in graph.next[joint] if e.way == arm['way'])
                        if turn is None or not allowed(before, turn, (way, *path)):
                            continue
                        for destination in arm['names']:
                            key = name_key(destination)
                            rank = active.pop(key, None)
                            if rank is None or not pending or any(
                                    b is not arm and key in map(name_key, b['names']) for b in arms):
                                continue
                            for ident, start, distance, index in pending:
                                proof = arm['provenance']
                                details = dict(path=path[start:] + [turn.way], distance_m=offset - distance,
                                               wording=arm['names'], destination=key,
                                               upstream=[node, way, source['way']], upstream_path=path[:start],
                                               upstream_record=source['provenance']['record'],
                                               upstream_revision=source['provenance']['revision'],
                                               via=[p[0] for p in pending[index+1:]] + [[joint, before.way, turn.way]])
                                item = Evidence('continuation', proof['record'], proof['revision'], (destination,),
                                                'matching signed controls before and after a through movement',
                                                details)
                                proposals[tuple(ident)].append(((offset, rank, node, way, key), item))
                    if through['names'] or not active or row_at['verified']:
                        break
                    start = len(path) - int(path[-1] == edge.way)
                    pending.append(([joint, before.way, edge.way], start, offset, len(pending)))
                before = edge
                if not path or path[-1] != edge.way:
                    path.append(edge.way)
    # Commit only after every trace. An inferred continuation never becomes
    # a second anchor in this pass.
    for (node, way, out), options in proposals.items():
        arm = next(b for b in decisions[node, way]['branches'] if b['way'] == out)
        item = min(options, key=lambda pair: pair[0])[1]
        arm.pop('resolution_stop', None)
        counters['reference'] -= 1
        _apply(arm, item, [], counters)


def resolve(graph, rows, *, snapshot, schemes=None, overture=None, restrictions=None, local=None):
    """Resolve immutable source records, never names assigned to an earlier row in this pass."""
    relations = _relations(restrictions)
    changes = getattr(restrictions, 'changes', {})

    def revision(way):
        if restrictions and way in restrictions.ways:
            return restrictions.source
        return snapshot

    counters = Counter()
    local = Regional(*local) if local is not None else None
    distances = {}
    def length(edge):
        key = (edge.way, edge.nodes[0], edge.nodes[-1])
        if key not in distances:
            points = [graph.point(n) for n in edge.nodes]
            distances[key] = (None if None in points else
                              sum(hypot(*delta(p, q)) for p, q in zip(points, points[1:])))
        return distances[key]

    def allowed(before, after, prior):
        if hasattr(graph, 'allowed') and not graph.allowed(before, after, prior):
            return False
        if not hasattr(graph, 'allowed') and (not public(after.tags) or not is_public(after.tags)):
            return False
        if restrictions and restrictions is not getattr(graph, 'rules', None):
            return restrictions.allows(before.way, before.nodes[-1], after.way, prior)
        return True

    # Freeze the observations before resolving any rows. Only original
    # directed sources can constrain upstream wording, in any build order.
    mapped = defaultdict(lambda: defaultdict(set))
    for row in rows:
        if row['reason'] in ('conflicting_lanes', 'ambiguous_direction', 'restricted_movement'):
            continue
        for branch in row['branches']:
            if branch['source'] in ('verified', 'mapped') and branch['evidence'] != 'onward_destination':
                for name in branch['names']:
                    mapped[row['id'], row['way']][name_key(name)].add(branch['way'])

    for row in rows:
        node = row['id']
        incoming = unique(e for e in graph.prev.get(node, ()) if e.way == row['way'])
        branches = row['branches']
        arms = [unique(e for e in graph.next.get(node, ()) if e.way == b['way']) for b in branches]
        if incoming is None or any(e is None or not allowed(incoming, e, (incoming.way,)) for e in arms):
            if not row['verified']:
                row.update(eligible=False, reason=row.get('reason') or 'ambiguous_or_restricted_turn')
            continue
        selected, why, choices = [], [], []
        for first, branch in zip(arms, branches):
            direct = _direct(branch, incoming, first, node, graph, revision, relations, overture)
            item, conflicts = reconcile(direct, name_key)
            if item and item.kind != 'rule' and any(c.kind == 'rule' for c in direct):
                # Retain OSM-derived provider matches without another vote.
                branch['provider_matches'] = [c.details['rule'] for c in direct if c.kind == 'rule']
                counters['provider_overlap'] += 1
            options = []
            reason = ''
            if not item and not conflicts:
                options, reason = _controls(graph, incoming, first, branch, allowed, length, revision,
                                            schemes, mapped)
            choices.append(options)
            why.append(reason)
            selected.append((item, conflicts))
        if local and any(not item and not choices[i] for i, (item, _) in enumerate(selected)):
            for options, alternatives in zip(choices, local.resolve(node, incoming, arms)):
                options.extend(alternatives)
        for i, branch in enumerate(branches):
            item, conflicts = selected[i]
            if not item and not conflicts:
                rival = [selected[1-i][0]] if selected[1-i][0] else choices[1-i]
                other = {name_key(s) for candidate in rival for s in candidate.names}
                item = next((c for c in choices[i] if name_key(c.names[0]) not in other), None)
            if schemes and item and item.kind == 'downstream' and branch['route'] == branches[1-i]['route']:
                from fr_liaisons import support
                # An opposite branch pointing to a separately signed control
                # can supply the other end of a directional liaison. Never
                # reverse an itinerary when no such row exists.
                opposite = selected[1-i][0] or next(iter(choices[1-i]), None)
                if opposite and opposite.kind != 'routed' and opposite.names:
                    exact = support(item.names[0], [branch['route']], origin=opposite.names[0])
                    if exact and opposite.record != item.record:
                        item.details.update(scheme=exact, opposite_record=opposite.record)
            _apply(branch, item, conflicts, counters)
            relevant = [incoming.way, *branch['path']]
            if not item and branch['route']:
                origin = branch.get('route_source', '')
                record = (incoming.way if origin == 'destination:ref:lanes'
                          else branch.get('route_way', branch['path'][-1]))
                branch['provenance'] = dict(record=f'w{record}', revision=revision(record),
                                            category='reference', reason=origin)
                counters['reference'] += 1
            if item:
                relevant.extend(item.details.get('path', ()))
            if changes:
                for w in dict.fromkeys(relevant):
                    if w in changes:
                        branch.setdefault('superseded', []).append(dict(
                            record=f'w{w}', revisions=[snapshot, restrictions.source], tags=changes[w]))
            if not item and why[i]:
                branch['resolution_stop'] = why[i]
        if any(conflicts and not item for item, conflicts in selected):
            row.update(reason='conflicting_evidence', eligible=False)
        if row['reason'] in ('missing_destination', 'ambiguous_destination'):
            a, b = branches
            if all(x['route'] or x['names'] for x in branches) and (a['route'] != b['route'] or
                    (a['names'] and b['names'] and set(map(name_key, a['names'])) != set(map(name_key, b['names'])))):
                row.update(reason='', eligible=True)
                counters['newly_eligible'] += 1
    # Audit the actual intervening choices *after* compiling the immutable
    # source pass. Never treat one inferred sign as proof of the next.
    decisions = {(r['id'], r['way']): r for r in rows}
    _bridge_controls(graph, decisions, allowed, length, counters, local)
    for row in rows:
        for branch in row['branches']:
            proof = branch.get('provenance', {})
            if not proof.get('via'):
                continue
            for node, before, after in proof['via']:
                onward = decisions.get((node, before))
                arm = None if not onward else unique(b for b in onward['branches'] if b['way'] == after)
                if arm and onward['eligible'] and proof['destination'] in map(name_key, arm['names']):
                    counters['continuous_choices'] += 1
                else:
                    proof.setdefault('continuity_gaps', []).append(node)
                    counters['continuity_gaps'] += 1
    return counters


class Regional:
    """Bridge the existing public-road index to major-road and exit movements.

    In particular the end of the motorway-only extract is not an authority to
    sign the nearest village. Match *both* edges by OSM identity at the node,
    then enter the public network through the exact selected connector.
    """
    def __init__(self, graph, notes):
        from extract_fr_direction_network import CLASSES, LINK, SEPARATED
        self.graph = graph
        self.revision = str(notes.get('timestamp') or 'undated regional extract')
        self.goals = defaultdict(list)
        for goal in graph.goals:
            if goal.kind in ('town', 'city', 'village') and goal.node not in graph.barriers:
                self.goals[goal.node].append(goal)
        self.link, self.separated = LINK, SEPARATED
        self.last = CLASSES.index('unclassified')

    def _usable(self, edge):
        g = self.graph
        w = g.edgeway[edge]
        # For town guidance use public through roads or the access ramp. A
        # second motorway journey or a shortcut across a housing estate
        # belongs to a different decision.
        return (2 <= g.kind[w] <= self.last and not g.flag[w] & self.separated
                or bool(g.flag[w] & self.link))

    def _paths(self, inbound, first, junction):
        from build_fr_local_directions import SCALE
        g = self.graph
        by_name = {}
        for goal, cost, path in access_paths(g, inbound, first, self.goals, self._usable, 15_000):
            if g.flag[g.edgeway[path[-1]]] & (self.link | self.separated):
                continue
            p = (goal.xy - g.xy[junction]) * SCALE
            air = hypot(*p)
            if air < 120. or cost > max(480., air * 2.25):
                continue
            key = name_key(goal.name)
            rank = (cost, goal.ident)
            if key not in by_name or rank < by_name[key][0]:
                by_name[key] = rank, goal, path
        return by_name

    def resolve(self, node, incoming, arms):
        g = self.graph
        junction = g.node(node)
        if junction is None:
            return []
        inbound = unique(e for e in g.incoming(junction) if g.way(e) == incoming.way)
        starts = [unique(e for e in g.outgoing(junction) if g.way(e) == arm.way) for arm in arms]
        if inbound is None or any(e is None or not g.turn_allowed(inbound, e) for e in starts):
            return []
        by_arm = [self._paths(inbound, e, junction) for e in starts]
        results = []
        for i, paths in enumerate(by_arm):
            options = []
            for key, ((cost, ident), goal, path) in paths.items():
                # Use the regional planner's 6% plus 120 m tolerance. If a
                # competing branch falls in the margin, omit the legend.
                if any(key in other and other[key][0][0] <= cost * 1.06 + 120.
                       for j, other in enumerate(by_arm) if j != i):
                    continue
                ways = [int(w) for w, _ in groupby(g.way(e) for e in path)]
                proof = dict(path=ways, distance_m=round(sum(g.length[e] for e in path)),
                             destination=key, access_node=int(g.ids[goal.node]))
                rank = (goal.kind == 'village', cost, ident, key)
                item = Evidence('routed', f'place/{ident}', self.revision, (goal.name,),
                                'directed public road to a distinct local access point', proof)
                options.append((rank, item))
            results.append([item for rank, item in sorted(options)])
        return results
