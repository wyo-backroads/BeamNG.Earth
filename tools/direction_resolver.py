"""Country-neutral, offline guidance primitives. Nothing here runs upon tile load."""
from dataclasses import dataclass
from heapq import heappop, heappush


@dataclass(frozen=True)
class Evidence:
    kind: str
    record: str
    revision: str
    names: tuple
    reason: str
    details: dict


# A name appearing on a downstream sign is evidence for navigation. It is
# never proof that the same sign or even the same wording existed upstream.
ORDER = ('reviewed', 'relation', 'mapped', 'rule', 'onward', 'scheme',
         'downstream', 'continuation', 'routed', 'reference')


def reconcile(candidates, canonical):
    """Keep one record per original observation. Never vote by feed count.

    The country adapter supplies candidates for ONE legal directed movement.
    More precise scopes win. Use the latest revision only to replace an
    earlier observation from that same record. Log incompatible alternatives.
    """
    records = {}
    for item in candidates:
        if not item.names:
            continue
        key = item.kind, item.record
        if key not in records or records[key].revision < item.revision:
            records[key] = item
    ranked = sorted(records.values(), key=lambda c: (ORDER.index(c.kind), c.record))
    if not ranked:
        return None, []
    winner = ranked[0]
    keys = {canonical(s) for s in winner.names}
    conflicts = [dict(record=c.record, revision=c.revision, names=list(c.names))
                 for c in ranked[1:] if keys.isdisjoint(canonical(s) for s in c.names)]
    if any(c.kind == winner.kind and keys.isdisjoint(canonical(s) for s in c.names) for c in ranked[1:]):
        return None, [dict(record=winner.record, revision=winner.revision, names=list(winner.names)), *conflicts]
    return winner, conflicts


def unique(items):
    it = iter(items)
    first = next(it, None)
    return first if next(it, None) is None else None


def corridor(graph, before, first, allowed, onward, length, limit, max_edges=128, anchor=None):
    """Consume the required exit before following any uniquely proven continuation.

    The graph indexes directed, junction-split legs by source node. 'onward'
    can choose one legal continuation at a fork, or stop. No spatial jumps.
    """
    origin = before.nodes[-1]
    seen = {origin, before.nodes[-2]}
    trace, prior, metres = [], [before.way], 0.
    edge = first
    # After finding a source sign, give it the same confirmation horizon
    # whichever upstream junction initiated this search.
    deadline = limit
    last_edge = max_edges
    reason = 'edge_limit'
    for number in range(max_edges * 2):
        if number >= last_edge:
            break
        if edge.nodes[0] != before.nodes[-1] or not allowed(before, edge, tuple(prior)):
            reason = 'restricted'
            break
        if seen.intersection(edge.nodes[1:]):
            reason = 'return_path'
            break
        seen.update(edge.nodes[1:])
        d = length(edge)
        if d is None:
            reason = 'missing_geometry'
            break
        if metres > deadline:
            reason = 'distance_limit'
            break
        if anchor and anchor(edge):
            deadline, last_edge, anchor = metres + limit, number + max_edges, None
        trace.append((edge, round(metres)))
        metres += d
        if edge.way != prior[-1]:
            prior.append(edge.way)
        node = edge.nodes[-1]
        if node in graph.blocked:
            reason = 'unresolved_crossing'
            break
        legal = [e for e in graph.next.get(node, ()) if allowed(edge, e, tuple(prior))]
        if not legal:
            reason = 'end_of_corridor'
            break
        before, edge = edge, onward(edge, legal)
        if edge is None:
            reason = 'fork_or_route_change'
            break
    return trace, reason


def access_paths(graph, incoming, first, goals, usable, max_cost, budget=4096):
    """Bounded edge Dijkstra over the regional sign graph, including circulating lanes.

    A goal is an indexed public-road access node, never a centroid chosen by
    air distance. The caller supplies a suitable road hierarchy and rejects
    goals reached more convincingly from another movement.
    """
    if (graph.dst[incoming] != graph.src[first] or not graph.turn_allowed(incoming, first)
            or not usable(first)):
        return
    origin = graph.dst[incoming]
    costs = {first: graph.cost[first]}
    previous = {first: None}
    queue = [(costs[first], first)]
    while queue and budget:
        cost, edge = heappop(queue)
        if cost != costs[edge]:
            continue
        if cost > max_cost:
            break
        budget -= 1
        node = graph.dst[edge]
        if node == origin or node == graph.src[incoming] or node in graph.barriers:
            continue
        if node in goals:
            path = []
            step = edge
            while step is not None:
                path.append(step)
                step = previous[step]
            path.reverse()
            if len({graph.dst[e] for e in path}) == len(path):
                for goal in goals[node]:
                    yield goal, cost, path
        for out in graph.outgoing(node):
            new = cost + graph.cost[out]
            if new < costs.get(out, float('inf')) and usable(out) and graph.turn_allowed(edge, out):
                costs[out], previous[out] = new, edge
                heappush(queue, (new, out))
