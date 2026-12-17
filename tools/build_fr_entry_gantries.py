"""Index signed French motorway entry forks from pinned OpenStreetMap ways and nodes."""
try:
    import npyfirst  # noqa: F401  (apply the server's numerical guard before NumPy)
except ModuleNotFoundError as exc:
    if exc.name != "npyfirst":
        raise
    if __package__:
        from . import npyfirst  # noqa: F401
    elif __name__ == "__main__":
        raise

import argparse
from collections import defaultdict
import json
from pathlib import Path
import pickle
import re

import numpy as np

from build_fr_interchanges import public
from build_fr_distanceboards import SERVER
from build_sign_tags import Places
import countrybounds
import exitsigns
import frrouterefs
import throughsigns


MAX_LINK_M = 3500.
BRANCH_PROBE_M = 55.
MIN_APPROACH_M = 25.
MAX_LINK_WAYS = 24


def _groups(tags):
    """Exact two ordered lane groups for a signed decision, never a lane-count guess."""
    direction = exitsigns._direction(tags)
    raw = tags.get('destination:lanes:' + ('backward' if direction < 0 else 'forward'),
                   tags.get('destination:lanes', ''))
    lanes = [tuple(throughsigns.values(group)) for group in raw.split('|')]
    if (str(len(lanes)) != tags.get('lanes') or not 2 <= len(lanes) <= 5
            or any(not n or len(n) > 6 for n in lanes)):
        return ()
    change = next((i for i in range(1, len(lanes)) if lanes[i] != lanes[0]), 0)
    if not change or any(n != lanes[change] for n in lanes[change:]):
        return ()
    return ((lanes[0], change), (lanes[change], len(lanes) - change))


def _route(tags):
    refs = [frrouterefs.normalize(v) for v in throughsigns.values(tags.get('ref'))]
    routes = [ref for ref in refs if re.fullmatch(r'A\d{1,4}[A-Z]?', ref or '')]
    return routes[0] if len(routes) == 1 else None


def _metres(points, anchor):
    return (points - anchor) * [111320. * np.cos(np.radians(anchor[1])), 110540.]


def _line(places, nodes):
    path = [places.point(int(n)) for n in nodes]
    return np.asarray(path) if all(p is not None for p in path) else None


def _target(places, row, outgoing, motorways, fork):
    """Follow an unambiguous public connector to its first numbered motorway."""
    points, seen, length = [], set(), 0.
    for _ in range(MAX_LINK_WAYS):
        wid, nodes, _ = row
        if wid in seen:
            return None
        seen.add(wid)
        path = _line(places, nodes)
        if path is None:
            return None
        metres = _metres(path, fork)
        steps = np.linalg.norm(np.diff(metres, axis=0), axis=1).sum()
        length += float(steps)
        if length > MAX_LINK_M:
            return None
        points.extend(metres if not points else metres[1:])
        ports = motorways[nodes[-1]]
        continuations = outgoing[nodes[-1]]
        if ports:
            if len(ports) != 1 or continuations:
                return None
            end, target_id, route, toll = ports[0]
            point = places.point(end)
            if point is None:
                return None
            heading = _metres(np.asarray(point), path[-1])
            size = np.linalg.norm(heading)
            if size < 1.:
                return None
            points = np.asarray(points)
            segment, _, _ = exitsigns._station(points, BRANCH_PROBE_M)
            return dict(route=route, motorway=target_id, toll=toll, probe=segment, heading=heading/size)
        if len(continuations) != 1:
            return None
        row, = continuations
    return None


def _review_millau(row):
    """The supplied exit 45 photograph shows a toll badge and this shorter legend."""
    if row['way'] != 476392354:
        return
    left, right = row['branches']
    if (left['route'], right['route'], tuple(left['names']), tuple(right['names'])) == (
            'A75', 'A75', ('Montpellier',), ('Clermont-Ferrand', 'Cahors', 'Mende', 'Rodez')):
        left['toll'] = True
        right['names'][0] = 'Clermont-Fᵈ'
        row['cantilever'] = True
        row['upstream'] = dict(way=754390777, lanes=1)


def catalogue(main, links, places, boundaries):
    motorways, outgoing = defaultdict(list), defaultdict(list)
    sources = []
    for wid, nodes, tags in main:
        if (tags.get('highway') != 'motorway' or not public(tags) or not (route := _route(tags))
                or not (direction := exitsigns._direction(tags))):
            continue
        path = nodes[::direction]
        for node, ahead in zip(path[:-1], path[1:]):
            motorways[node].append((int(ahead), wid, route, tags.get('toll') == 'yes'))
    for wid, nodes, tags in links:
        direction = exitsigns._direction(tags)
        if (tags.get('highway') != 'motorway_link' or not direction or not public(tags)
                or len(nodes) < 2):
            continue
        path = nodes[::direction]
        row = wid, path, tags
        outgoing[path[0]].append(row)
        if groups := _groups(tags):
            sources.append((row, groups))

    result = []
    for (wid, nodes, _), groups in sources:
        branches = outgoing[nodes[-1]]
        if len(branches) != 2 or motorways[nodes[-1]]:
            continue
        approach = _line(places, nodes)
        if approach is None:
            continue
        fork = approach[-1]
        if boundaries.at(fork[1], fork[0]) != 'FR':
            continue
        walk = _metres(approach, fork)
        step = walk[-1] - walk[-2]
        length = np.linalg.norm(step)
        if length < 1. or np.linalg.norm(np.diff(walk, axis=0), axis=1).sum() < MIN_APPROACH_M:
            continue
        travel = step / length
        right = np.array([travel[1], -travel[0]])
        targets = [_target(places, branch, outgoing, motorways, fork) for branch in branches]
        if any(t is None for t in targets):
            continue
        a, b = sorted(targets, key=lambda t: float(np.dot(t['probe'], right)))
        if (a['motorway'] == b['motorway'] or np.dot(b['probe'] - a['probe'], right) < 3.
                or a['route'] == b['route'] and np.dot(a['heading'], b['heading']) > -.2):
            continue
        # Give the flatter continuation the straight arrow. The lane order is
        # geographical and still agrees with the destination:lanes left-to-right.
        straight = int(abs(np.dot(b['probe'], right)) < abs(np.dot(a['probe'], right)))
        cols = [dict(route=target['route'], names=list(names), lanes=count, toll=target['toll'])
                for (names, count), target in zip(groups, (a, b))]
        row = dict(way=wid, approach=approach.tolist(), branches=cols, straight=straight)
        _review_millau(row)
        result.append(row)
    return sorted(result, key=lambda row: row['way'])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--ways', type=Path, required=True, help='trusted build_sign_tags way intermediate')
    cli.add_argument('--nodes', type=Path, required=True, help='matching node coordinate intermediate')
    cli.add_argument('--country-bands', type=Path, required=True)
    cli.add_argument('--snapshot', required=True, help='Geofabrik France snapshot timestamp')
    cli.add_argument('--out', type=Path, default=SERVER / 'data' / 'fr_entry_gantries.json')
    args = cli.parse_args()
    with args.ways.open('rb') as source:
        main_ways, links, *_ = pickle.load(source)
    with args.nodes.open('rb') as source:
        places = Places(*pickle.load(source))
    rows = catalogue(main_ways, links, places, countrybounds.BandIndex(args.country_bands))
    data = dict(format=1, snapshot=args.snapshot, license='OpenStreetMap contributors, ODbL 1.0',
                source='https://download.geofabrik.de/europe/france.html',
                review='A75 exit 45 route boards and toll badge from the supplied street-level photograph.',
                entries=rows)
    args.out.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'{len(rows)} signed motorway entry forks')


if __name__ == '__main__':
    main()
