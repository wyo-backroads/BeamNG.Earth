#!/usr/bin/env python3
"""Build a compact French OSM toll-booth index from a Geofabrik extract."""
import argparse
import gzip
import json
from pathlib import Path
import pickle
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'server'), str(ROOT / 'tools')]

import countrybounds
import exitsigns
import frtollsource
import roads
from build_sign_tags import first_pass


PUBLIC_BLOCKED = {'no', 'private', 'customers', 'permit'}
LINE_CLASSES = {'motorway', 'trunk', 'motorway_link', 'trunk_link'}
TAG_KEYS = {'access', 'lanes', 'maxspeed', 'name', 'name:fr', 'operator', 'ref'}


def booth_nodes(source):
    import osmium

    processor = osmium.FileProcessor(source, osmium.osm.NODE)
    for node in processor.with_filter(osmium.filter.KeyFilter('barrier', 'highway')):
        tags = node.tags
        if (tags.get('barrier') == 'toll_booth' or tags.get('highway') == 'toll_booth') and node.location.valid():
            yield node.id, node.location.lon, node.location.lat, dict(tags)


def crossings(points, main, links, boundaries):
    eligible = {}
    for ident, lon, lat, tags in points:
        if (tags.get('access') in PUBLIC_BLOCKED or tags.get('motor_vehicle') in PUBLIC_BLOCKED
                or tags.get('toll') == 'no'):
            continue
        if boundaries.at(lat, lon) == 'FR':
            keep = {k: v for k, v in tags.items() if k in TAG_KEYS or k.startswith('payment:')}
            eligible[ident] = [ident, round(lon, 7), round(lat, 7), keep]
    claims = {}
    wide = {}
    for group in (main, links):
        for way, refs, tags in group:
            if tags.get('highway') not in LINE_CLASSES and not exitsigns.is_expressway(tags):
                continue
            if any(tags.get(k) in PUBLIC_BLOCKED for k in ('access', 'motor_vehicle', 'motorcar')):
                continue
            lanes = str(tags.get('lanes', '')).strip()
            if lanes.isdecimal() and int(lanes) > roads.OSM_LANES[1]:
                wide[way] = int(lanes)
            for ref in refs:
                if ref in eligible:
                    claims.setdefault(ref, set()).add(way)
    output = []
    for ident in sorted(claims):
        node = eligible[ident]
        ways = sorted(claims[ident])
        node[3]['osm_toll_ways'] = [int(w) for w in ways]
        if lane_counts := {str(way): wide[way] for way in ways if way in wide}:
            node[3]['osm_toll_lanes'] = lane_counts
        output.append(node)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('extract', nargs='?', help='local OSM PBF path for both node and road passes')
    parser.add_argument('--nodes', type=Path, help='optional filtered booth points JSON with [id, lon, lat, tags] rows')
    parser.add_argument('--roads-snapshot', type=Path, help='trusted matching sign-builder ways.pickle')
    parser.add_argument('--country-bands', type=Path, required=True)
    parser.add_argument('--source', required=True, help='versioned extract identity for attribution')
    parser.add_argument('--out', type=Path, default=frtollsource.DATA)
    args = parser.parse_args()
    if not args.extract and not (args.nodes and args.roads_snapshot):
        parser.error('supply the PBF extract or both --nodes and --roads-snapshot')
    points = json.loads(args.nodes.read_bytes()) if args.nodes else list(booth_nodes(args.extract))
    if args.roads_snapshot:
        with args.roads_snapshot.open('rb') as raw:
            mainlines, links, *_ = pickle.load(raw)
    else:
        mainlines, links, *_ = first_pass(args.extract)
    rows = crossings(points, mainlines, links, countrybounds.BandIndex(str(args.country_bands)))
    index = {'format': 1, 'source': args.source, 'license': 'ODbL-1.0 (OpenStreetMap contributors)', 'crossings': rows}
    payload = json.dumps(index, ensure_ascii=False, separators=(',', ':'), sort_keys=True).encode('utf-8')
    args.out.write_bytes(gzip.compress(payload, compresslevel=9, mtime=0))
    print(f'{len(rows):,} public French toll crossings, {args.out.stat().st_size:,} bytes')


if __name__ == '__main__':
    main()
