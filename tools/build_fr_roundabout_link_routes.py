"""Build the directed French roundabout feeder supplement from a pinned OSM extract."""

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
import hashlib
import json
import math
from pathlib import Path
import pickle
import re

import numpy as np

import build_sign_tags
from countrybounds import BandIndex
from exitsigns import _direction, is_expressway


REACH_M = 650.
REF = re.compile(r'([ADMN])\s*(\d{1,4}[A-Z]?)', re.ASCII)


def _refs(value, motorway=None):
    numbers = {}
    for item in value.upper().split(';'):
        match = REF.fullmatch(item.strip().replace('\xa0', ' '))
        if match and (motorway is None or (match[1] == 'A') == motorway):
            numbers[f'{match[1]} {match[2]}'] = None
    return ';'.join(numbers)


def _kind(tags):
    hw = tags.get('highway')
    if hw == 'motorway':
        return 'motorway'
    if hw == 'trunk' or is_expressway(tags):
        return 'expressway'
    return None


def _steps(nodes, coords):
    path = [coords.get(node) for node in nodes]
    if any(p is None for p in path):
        return None
    return sum(math.hypot((b[0]-a[0])*111_320.*math.cos(math.radians((a[1]+b[1])*.5)),
                          (b[1]-a[1])*110_540.) for a, b in zip(path, path[1:]))


def _forward(incoming, at, outgoing, coords):
    a, p, b = (coords.get(i) for i in (incoming, at, outgoing))
    if a is None or p is None or b is None:
        # A branch whose direction cannot be surveyed must still count as a possible split.
        return None
    scale = math.cos(math.radians(p[1]))
    u, v = ((p[0]-a[0])*scale, p[1]-a[1]), ((b[0]-p[0])*scale, b[1]-p[1])
    length = math.hypot(*u)*math.hypot(*v)
    if length == 0.:
        return None
    return u[0]*v[0] + u[1]*v[1] >= .15*length


def build(main, links, coords, countries, source):
    directed = {}
    next_links = defaultdict(list)
    for ident, nodes, tags in links:
        direction = _direction(tags)
        if not direction or len(nodes) < 2 or nodes[0] == nodes[-1] or tags.get('access') in ('no', 'private'):
            continue
        way = int(ident)
        nodes = tuple(map(int, nodes[::direction]))
        signed_key = 'destination:ref:forward' if direction == 1 else 'destination:ref:backward'
        directed[way] = nodes, _refs(tags.get(signed_key) or tags.get('destination:ref', ''))
        next_links[nodes[0]].append(way)
    endpoints = {nodes[-1] for nodes, _ in directed.values()}
    starts = set(next_links)
    relevant_nodes = starts | endpoints

    main_at = defaultdict(list)
    on_mainline = set()
    for ident, nodes, tags in main:
        kind = _kind(tags)
        if kind is None or len(nodes) < 2 or tags.get('access') in ('no', 'private'):
            continue
        direction = _direction(tags)
        ref = _refs(tags.get('ref', ''), motorway=kind == 'motorway')
        row = kind, ref, tags.get('name', ''), int(ident)
        path = tuple(map(int, nodes))
        for i, node in enumerate(path):
            if node in relevant_nodes:
                on_mainline.add(node)
                for step in ((direction,) if direction else (-1, 1)):
                    if 0 <= i+step < len(path):
                        main_at[node].append((path[i+step], row))

    links_found = []
    lengths = {}
    for way, (nodes, destination) in sorted(directed.items()):
        # Links that already start on a mainline are exits or interchanges.
        # The ordinary-road side of a roundabout feeder starts off the trunk/motorway.
        if nodes[0] in on_mainline:
            continue
        at = coords.get(nodes[0])
        if not at or countries.at(at[1], at[0]) != 'FR':
            continue
        nxt = way
        visited = set()
        remaining = REACH_M
        for _ in range(6):
            if nxt in visited:
                break
            visited.add(nxt)
            line = directed[nxt][0]
            if nxt not in lengths:
                lengths[nxt] = _steps(line, coords)
            length = lengths[nxt]
            if length is None or length <= 0. or length > remaining:
                break
            remaining -= length
            u, v = line[-2:]
            main_targets = [(node, row) for node, row in main_at.get(v, ())
                            if _forward(u, v, node, coords) is not False]
            feeders = [candidate for candidate in next_links.get(v, ())
                       if _forward(u, v, directed[candidate][0][1], coords) is not False]
            if len(main_targets) + len(feeders) != 1:
                break
            if main_targets:
                node, row = main_targets[0]
                point = coords.get(v)
                if point and countries.at(point[1], point[0]) == 'FR' and _forward(u, v, node, coords) is True:
                    links_found.append([way, *row, destination])
                break
            nxt = feeders[0]
            if _forward(u, v, directed[nxt][0][1], coords) is not True:
                break
    doc = {
        'format': 1, 'license': 'ODbL 1.0, (c) OpenStreetMap contributors', 'source': source,
        'max_length_m': REACH_M, 'links': links_found,
    }
    return gzip.compress(json.dumps(doc, ensure_ascii=False, separators=(',', ':')).encode('utf-8'), mtime=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pbf', help='pinned French .osm.pbf file; use "-" with --snapshot-dir')
    parser.add_argument('manifest', type=Path, help='French sign-index manifest with source provenance')
    parser.add_argument('country_bands', type=Path, help='same country_bands.bin as the French sign-index')
    parser.add_argument('output', type=Path)
    parser.add_argument('--snapshot-dir', type=Path, help='reuse trusted first/second-pass ways.pickle and nodes.pickle')
    args = parser.parse_args()
    source = json.loads(args.manifest.read_text(encoding='utf-8'))['source']
    if (source.get('country_bands_sha256')
            and source['country_bands_sha256'] != hashlib.sha256(args.country_bands.read_bytes()).hexdigest()):
        parser.error('country bounds do not match the French sign-index manifest')
    if args.snapshot_dir is not None:
        with (args.snapshot_dir / 'ways.pickle').open('rb') as stream:
            main_ways, links, *_ = pickle.load(stream)
        with (args.snapshot_dir / 'nodes.pickle').open('rb') as stream:
            locations = build_sign_tags.Places(*pickle.load(stream))
    else:
        main_ways, links, *_ = build_sign_tags.first_pass(args.pbf)
        wanted = np.unique(np.concatenate([nodes for _, nodes, _ in (*main_ways, *links)]))
        locations = build_sign_tags.Places(*build_sign_tags._rail().second_pass(args.pbf, wanted))
    refs = np.unique(np.concatenate([nodes for _, nodes, _ in (*main_ways, *links)]))
    coords = locations.coords(refs)
    args.output.write_bytes(build(main_ways, links, coords, BandIndex(args.country_bands), source))


if __name__ == '__main__':
    main()
