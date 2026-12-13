"""Compare legal access to named towns from competing movements on the regional sign network.

Use --prepare to join same-snapshot --priority extract directories across a regional border.
Supply a buffer beyond the route you intend to check. A failed search inside the supplied
network is inconclusive. No signs are inferred or marked as delivered by this diagnostic.
"""
import argparse
from collections import defaultdict
from contextlib import nullcontext
from functools import lru_cache
from itertools import groupby
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import npyfirst  # noqa: F401 (set the repository CPU policy before importing NumPy)
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'server'))
from build_fr_local_directions import Graph, MAJOR, SCALE, _destination  # noqa: E402
from extract_fr_direction_network import ROUNDABOUT  # noqa: E402
from direction_resolver import access_paths  # noqa: E402
import frdecisiondata  # noqa: E402


def prepare(sources, output, bounds):
    """Crop complete ways by bounding box intersection. Keep every original junction ID.

    Duplicate records at a Geofabrik seam share IDs. References are interned per
    extract, so the merged array needs its own reference table. Conflicting versions
    are rejected rather than silently mixing snapshots.
    """
    west, south, east, north = (round(v * 1e7) for v in bounds)
    arrays, seen, references = defaultdict(list), {}, {'': 0}
    notes = dict(tags={}, relation_nodes={})
    records = defaultdict(dict)
    stamps = set()
    sections = ('restrictions', 'relations', 'mapped_nodes', 'targets', 'barriers', 'junction_points')

    def remember(section, ident, value):
        if section.setdefault(ident, value) != value:
            raise ValueError(f'Conflicting source records for {ident}')

    for source in sorted(sources):
        meta = json.loads((source / 'notes.json').read_text(encoding='utf-8'))
        stamps.add(meta['timestamp'])
        if not meta['timestamp'] or len(stamps) != 1:
            raise ValueError('Use extracts with matching replication timestamps')
        with np.load(source / 'roads.npz') as a:
            offsets, points = a['offsets'], a['xy']
            lo = np.minimum.reduceat(points, offsets[:-1], axis=0)
            hi = np.maximum.reduceat(points, offsets[:-1], axis=0)
            keep = ((lo[:, 0] <= east) & (lo[:, 1] <= north)
                    & (hi[:, 0] >= west) & (hi[:, 1] >= south))
            ids, nodes, kinds, dirs, flags, refs = (a[k] for k in ('wayids', 'nodes', 'kinds', 'dirs', 'flags', 'refs'))
            selected = np.flatnonzero(keep)
            for i in selected:
                wid = int(ids[i])
                ref = meta['refs'][refs[i]]
                segment = slice(offsets[i], offsets[i + 1])
                signature = (nodes[segment].tobytes(), points[segment].tobytes(), kinds[i], dirs[i], flags[i], ref)
                if wid in seen:
                    if signature != seen[wid]:
                        raise ValueError(f'Inconsistent duplicate way {wid}')
                    keep[i] = False
                else:
                    seen[wid] = signature
            selected_points = np.repeat(keep, np.diff(offsets))
            arrays['nodes'].append(nodes[selected_points])
            arrays['xy'].append(points[selected_points])
            arrays['lengths'].append(np.diff(offsets)[keep])
            for key, values in [('wayids', ids), ('kinds', kinds), ('dirs', dirs), ('flags', flags)]:
                arrays[key].append(values[keep])
            remap = np.array([references.setdefault(s, len(references)) for s in meta['refs']], dtype=refs.dtype)
            arrays['refs'].append(remap[refs[keep]])
        for key in sections:
            for value in meta[key]:
                if key in ('mapped_nodes', 'targets', 'junction_points'):
                    x, y = value[2:4] if key == 'targets' else value[1:3]
                    if not west <= x <= east or not south <= y <= north:
                        continue
                ident = (value if key == 'barriers' else tuple(value) if key == 'junction_points'
                         else value[-1] if key == 'targets' else value[0])
                remember(records[key], ident, value)
        for key, value in meta['tags'].items():
            if int(key) in seen:
                remember(notes['tags'], key, value)
        for key, value in meta['relation_nodes'].items():
            remember(notes['relation_nodes'], key, value)
    for key in sections:
        notes[key] = list(records[key].values())
    notes.update(timestamp=min(stamps), refs=list(references), bounds=list(bounds), source_timestamps=sorted(stamps))
    data = {name: np.concatenate(chunks) for name, chunks in arrays.items()}
    data['offsets'] = np.cumsum(np.r_[0, data.pop('lengths')], dtype=np.uint32)
    if not len(data['wayids']):
        raise ValueError('No ways in selection')
    output.mkdir(parents=True, exist_ok=True)
    np.savez(output / 'roads.npz', **data)
    (output / 'notes.json').write_text(json.dumps(notes, ensure_ascii=False), encoding='utf-8')
    print(len(seen), 'ways in merged network', output)


def _panel_for(graph, plan, path, i):
    """Match the exact exit of a circulating road, never just the ring entry."""
    after = path[i]
    ring = plan['junction'] == 'roundabout'
    if ring:
        while i < len(path) and graph.flag[graph.edgeway[path[i]]] & ROUNDABOUT:
            i += 1
        if i == len(path) or path[i] == after:
            return []
    exit_edge = path[i]
    return [p for p in plan['panels'] if p['way'] == graph.way(exit_edge)
            and p['out'] == graph.leave[exit_edge].tolist()
            and (not ring or (p.get('ring') == graph.leave[after].tolist()
                              and p.get('exit') == graph.xy[graph.src[exit_edge]].tolist()))]


def _priority(archive, timestamp):
    """Read only bounded cells from a locally generated regional archive."""
    def read(key):
        if archive.getinfo(key).file_size > 32 << 20:
            raise ValueError('Oversized priority cell')
        return json.loads(archive.read(key))
    meta = read('index.json')
    if meta['format'] != 1 or meta['timestamp'] != timestamp:
        raise ValueError('Priority archive must match the regional network snapshot')
    cells = set(map(tuple, meta['cells']))

    @lru_cache(maxsize=3)
    def lookup(x, y):
        if (x, y) not in cells:
            return {}
        return {plan['id']: plan for plan in read(f'{x}_{y}.json')}

    def query(g, node, before):
        x, y = g.xy[node] // meta['cell']
        ident = f'priority/{g.ids[node]}/{g.way(before)}/{g.ids[g.src[before]]}'
        return lookup(int(x), int(y)).get(ident)
    return query


def _steps(g, incoming, path, goal, tags, priority):
    """Look up each indexed choice at its exact via node, on the actual incoming way."""
    from fr_corridor_resolver import name_key

    steps = []
    station = 0.
    for i, (before, after) in enumerate(zip([incoming] + path[:-1], path)):
        node = g.dst[before]
        if i:
            station += g.length[before]
        movement = dict(node=int(g.ids[node]), incoming=g.way(before), outgoing=g.way(after),
                        station_m=round(station))
        if priority and (plan := priority(g, node, before)):
            panels = _panel_for(g, plan, path, i)
            names = [name for panel in panels for name in panel['names']]
            steps.append(dict(**movement,
                              source='regional_priority', matched=bool(panels), names=names, plan=plan['id'],
                              centre=any(p.get('centre') for p in panels),
                              named=any(name_key(goal.name) == name_key(n) for n in names)))
            continue
        legal = [e for e in g.outgoing(node) if g.turn_allowed(before, e)]
        if len(legal) < 2:
            continue
        if g.kind[g.edgeway[before]] > 1:
            signed = _destination(tags.get(str(g.way(after)), {}), g.forward[after], g.dir[g.edgeway[after]] != 0)
            if signed:
                names = signed[0]
                steps.append(dict(**movement,
                                  source='local_destination_tags', names=names,
                                  named=any(name_key(goal.name) == name_key(n) for n in names)))
            continue
        lon, lat = g.xy[node] / 1e7
        # Node coordinates can change between snapshots. This window loads
        # cells only. Require the exact decision and directed movement below.
        box = (lon - .01, lat - .01, lon + .01, lat + .01)
        for row in frdecisiondata.query(box):
            if row['id'] != g.ids[node] or row['way'] != g.way(before):
                continue
            branch = [b for b in row['branches'] if b['way'] == g.way(after)]
            unique = len(branch) == 1 and sum(g.way(e) == g.way(after) for e in legal) == 1
            names = branch[0]['names'] if unique else []
            steps.append(dict(**movement,
                              source='motorway_catalogue', matched=unique, names=names,
                              eligible=row['eligible'], reason=row['reason'],
                              named=any(name_key(goal.name) == name_key(n) for n in names)))
    return steps


def _journey(g, start, first, goal, near, via):
    """Follow explicit sign movements when supplied, including through a non-shortest exit.

    Each intermediate leg must end on the designated incoming edge. Never skip a
    control, use a prohibited movement, or revisit a node from a previous leg.
    """
    path, cost = [], 0.
    visited = {g.src[start], g.dst[start]}
    for target, approach, departure in [*via, (goal.node, None, None)]:
        def usable(edge):
            node = g.dst[edge]
            if node in visited or (node == target and approach is not None and g.way(edge) != approach):
                return False
            return g.kind[g.edgeway[edge]] <= MAJOR or near[node]

        result = next(access_paths(g, start, first, {target: [goal]}, usable,
                                   max_cost=85_000. - cost, budget=150_000), None)
        if result is None:
            return None
        _, leg_cost, leg = result
        path.extend(leg)
        cost += leg_cost
        visited.update(g.dst[e] for e in leg)
        if departure is not None:
            start = leg[-1]
            options = [e for e in g.outgoing(target) if g.way(e) == departure and g.turn_allowed(start, e)]
            if len(options) != 1:
                return None
            first = options[0]
    return cost, path


def compare(graph, node, before, destination, *, tags=None, priority=None, required=None, via=()):
    """Diagnostic only. Compare all legal exits by the same static access cost."""
    n = graph.node(node)
    incoming = [] if n is None else [e for e in graph.incoming(n) if graph.way(e) == before]
    goals = [g for g in graph.goals if g.ident == destination]
    if len(incoming) != 1 or len(goals) != 1:
        raise ValueError(f'Need a unique incoming edge and goal for {node}, {before}, {destination}')
    start, goal = incoming[0], goals[0]
    # Limit residential edges to final access, as in the priority builder.
    near = np.linalg.norm((graph.xy.astype(float) - goal.xy) * SCALE, axis=1) <= 1500.

    controls = [(graph.node(ident), incoming, outgoing) for ident, incoming, outgoing in via]
    if any(v is None for v, *_ in controls):
        raise ValueError('Unknown junction on specified route')
    exits = list(graph.outgoing(n))
    if required is not None:
        exits = [e for e in exits if graph.way(e) == required]
        if len(exits) != 1:
            raise ValueError(f'Need a unique outgoing way {required} at node {node}')
    moves = []
    for first in exits:
        move = dict(outgoing=graph.way(first), next_node=int(graph.ids[graph.dst[first]]))
        moves.append(move)
        if not graph.turn_allowed(start, first):
            move.update(status='restricted')
            continue
        result = _journey(graph, start, first, goal, near, controls)
        if result is None:
            move.update(status='no_path_in_search')
            continue
        cost, path = result
        indexed = _steps(graph, start, path, goal, tags or {}, priority)
        move.update(status='path', distance_m=round(sum(graph.length[e] for e in path)),
                    weighted_cost=round(cost, 1), ways=[w for w, _ in groupby(map(graph.way, path))],
                    nodes=[int(graph.ids[graph.dst[e]]) for e in path], indexed_decisions=indexed)
    return dict(node=node, incoming=before, name=goal.name, goal=destination,
                access_node=int(graph.ids[goal.node]), branches=moves)


def follow(graph, request, **kwargs):
    goal, node, before, required, *steps = request
    via = list(zip(steps[0::3], steps[1::3], steps[2::3], strict=True))
    return dict(compare(graph, node, before, goal, required=required, via=via, **kwargs), via=via)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--network', required=True, type=Path, help='priority road network directory')
    parser.add_argument('--prepare', nargs='+', type=Path, help='join these extracted regional networks')
    parser.add_argument('--bbox', type=float, nargs=4, metavar=('W', 'S', 'E', 'N'))
    parser.add_argument('--catalogue', type=Path, help='motorway archive to inspect, defaults to the shipped file')
    parser.add_argument('--priority', type=Path, help='local build_fr_priority_directions.py archive')
    parser.add_argument('--decision', nargs=3, type=int, action='append',
                        metavar=('NODE', 'INCOMING_WAY', 'GOAL_OSM_ID'))
    parser.add_argument('--route', nargs='+', type=int, action='append', metavar='ID',
                        help='goal ID followed by one or more ordered triples of node, incoming way, outgoing way')
    parser.add_argument('--out', type=Path, help='output JSON for the selected decisions')
    args = parser.parse_args()
    if args.prepare:
        if not args.bbox:
            parser.error('Supply a bounding box for --prepare')
        prepare(args.prepare, args.network, args.bbox)
    if args.decision or args.route:
        if any(len(r) < 4 or (len(r) - 1) % 3 for r in args.route or []):
            parser.error('Supply --route GOAL NODE IN OUT [NODE IN OUT ...]')
        if not args.out:
            parser.error('Supply an output path for --decision or --route')
        if args.catalogue:
            # Explicit offline comparison only. The first format has the same cell
            # keys and directed branch fields used here. Never relax the game reader.
            if args.catalogue.stat().st_size > frdecisiondata.MAX_ARCHIVE:
                parser.error('Oversized motorway catalogue')
            with ZipFile(args.catalogue) as archive:
                if json.loads(archive.comment)['format'] == 1:
                    frdecisiondata.FORMAT = 1
            frdecisiondata.DATA = args.catalogue
        if not frdecisiondata.version():
            parser.error('Missing or incompatible motorway catalogue')
        notes = json.loads((args.network / 'notes.json').read_text(encoding='utf-8'))
        with np.load(args.network / 'roads.npz') as arrays:
            graph = Graph(arrays, notes, include_highways=True)
        with ZipFile(args.priority) if args.priority else nullcontext() as archive:
            lookup = _priority(archive, notes['timestamp']) if archive else None
            kwargs = dict(tags=notes['tags'], priority=lookup)
            rows = [compare(graph, *req, **kwargs) for req in args.decision or []]
            routes = [follow(graph, req, **kwargs) for req in args.route or []]
        report = dict(sources=notes.get('source_timestamps', [notes['timestamp']]), catalogue=frdecisiondata.version(),
                      bounds=notes.get('bounds'), attribution='© OpenStreetMap contributors, ODbL 1.0',
                      scope='Offline branch-constrained public-road paths and indexed legends only',
                      decisions=rows, routes=routes)
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    elif not args.prepare:
        parser.error('Supply --prepare, --route or --decision')


if __name__ == '__main__':
    main()
