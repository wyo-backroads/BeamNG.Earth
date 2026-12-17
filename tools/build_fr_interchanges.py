"""Find French motorway connections along directed OpenStreetMap ramps."""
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
import gzip
import heapq
import json
from pathlib import Path
import pickle

import numpy as np

from build_fr_distanceboards import SERVER, metres
from build_sign_tags import Places, exits, france_exits
import countrybounds
import exitsigns
from frinterchange import _motorway_refs


MAX_CONNECTOR_M = 5500.


def public(tags):
    access = next((tags[k] for k in ('motorcar', 'motor_vehicle', 'vehicle', 'access') if tags.get(k)), '')
    return access not in ('private', 'no', 'customers', 'delivery', 'permit') and tags.get('service') != 'emergency_access'


def connections(main, links, places):
    """Find the first numbered motorway reachable via public links from each signed carriageway."""
    incoming, outgoing, edges = defaultdict(set), defaultdict(set), defaultdict(list)
    for _, nodes, tags in main:
        if tags.get('highway') != 'motorway' or not public(tags) or not (direction := exitsigns._direction(tags)):
            continue
        refs = _motorway_refs(tags.get('ref'))
        path = nodes[::direction].tolist()
        if refs:
            for a, b in zip(path, path[1:]):
                outgoing[a].update(refs)
                incoming[b].update(refs)

    links = [(wid, ns[::direction], tags) for wid, ns, tags in links
             if len(ns) > 1 and tags.get('highway') == 'motorway_link' and public(tags)
             and (direction := exitsigns._direction(tags))]
    coords = places.coords(np.concatenate([ns for _, ns, _ in links])) if links else {}
    starts = []
    for wid, ns, tags in links:
        path = ns.tolist()
        if len(set(path)) != len(path) or any(n not in coords for n in path):
            continue
        road = np.asarray([coords[n] for n in path])
        lengths = metres(road[1:], road[:-1])
        for a, b, length in zip(path, path[1:], lengths):
            if length > .01:
                edges[a].append((b, float(length)))
        origin = incoming.get(path[0], ())
        if len(origin) == 1:
            starts.append((wid, path[0], path[1], float(lengths[0]), origin, ns, tags))

    for wid, start, next_node, length, origin, ns, tags in starts:
        pending, seen, destinations = [(length, next_node)], {start}, set()
        while pending:
            distance, node = heapq.heappop(pending)
            if node in seen or distance > MAX_CONNECTOR_M:
                continue
            seen.add(node)
            if node in outgoing:
                destinations.update(outgoing[node])
            else:
                for target, step in edges.get(node, ()):
                    heapq.heappush(pending, (distance+step, target))
        alternate = destinations - origin
        if len(alternate) == 1:
            yield wid, coords[start], next(iter(origin)), next(iter(alternate)), ns, tags


def catalogue(main, links, junctions, relations, places, boundaries):
    matches = [row for row in connections(main, links, places) if boundaries.at(row[1][1], row[1][0]) == 'FR']
    targets = {str(wid): [start, origin, target] for wid, start, origin, target, _, _ in sorted(matches)}
    # The ordinary sign index requires a legend. Give its existing source parser
    # a mapped route cartouche where this interchange is otherwise entirely absent.
    missing = [(wid, ns if exitsigns._direction(tags) > 0 else ns[::-1],
                dict(tags, **{'destination:ref': target}))
               for wid, _, _, target, ns, tags in matches
               if exitsigns.labels(junctions.get(int(ns[0]), {}), tags, exitsigns._direction(tags) < 0) is None]
    supplemental = []
    for obj in france_exits(exits(main, missing, junctions, relations, places, include_german=False), boundaries):
        extra = obj['ways'][0]
        row = targets[str(extra['ramp_id'])]
        if row[1] not in _motorway_refs(extra['main_tags'].get('ref')):
            continue
        supplemental.append(dict(id=obj['id'], lon=obj['lon'], lat=obj['lat'], exit=extra))
    return targets, sorted(supplemental, key=lambda row: row['id'])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--ways', type=Path, required=True, help='trusted signed-road index build intermediate')
    ap.add_argument('--nodes', type=Path, required=True, help='matching node coordinate intermediate')
    ap.add_argument('--country-bands', type=Path, required=True)
    ap.add_argument('--snapshot', required=True, help='Geofabrik France snapshot timestamp')
    ap.add_argument('--out', type=Path, default=SERVER / 'data' / 'fr_interchanges.json.gz')
    args = ap.parse_args()
    with args.ways.open('rb') as stream:
        main, links, junctions, _, relations, *_ = pickle.load(stream)
    with args.nodes.open('rb') as stream:
        places = Places(*pickle.load(stream))
    targets, supplemental = catalogue(main, links, junctions, relations, places, countrybounds.BandIndex(args.country_bands))
    data = dict(format=1, source=f'Geofabrik France OpenStreetMap snapshot {args.snapshot}',
                license='OpenStreetMap contributors, ODbL 1.0', targets=targets, supplemental=supplemental)
    args.out.write_bytes(gzip.compress(json.dumps(data, ensure_ascii=False, separators=(',', ':')).encode(), mtime=0))
    print(f'{len(targets)} directed motorway connectors, {len(supplemental)} with route-only interchange sources')


if __name__ == '__main__':
    main()
