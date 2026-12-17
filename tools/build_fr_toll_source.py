#!/usr/bin/env python3
"""Build a compact French OSM toll-booth index from a Geofabrik extract."""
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
TAG_KEYS = {'access', 'motor_vehicle', 'motorcar', 'vehicle', 'lanes', 'maxspeed', 'name', 'name:fr',
            'operator', 'operator:ref', 'ref', 'highway:ref'}
TOLL_LANE_KEYS = {'hgv:lanes', 'motorcar:lanes', 'toll:express:lanes'}


def _toll_payment_tags(tags):
    return {k: v for k, v in tags.items() if k in TOLL_LANE_KEYS or k.startswith('payment:')}


def booth_nodes(source):
    import osmium

    processor = osmium.FileProcessor(source, osmium.osm.NODE)
    for node in processor.with_filter(osmium.filter.KeyFilter('barrier', 'highway')):
        tags = node.tags
        if (tags.get('barrier') == 'toll_booth' or tags.get('highway') == 'toll_booth') and node.location.valid():
            yield node.id, node.location.lon, node.location.lat, dict(tags)


def booth_ways(source, points):
    """Read actual memberships on all classes, without retaining unrelated road ways."""
    import osmium

    point_ids = {row[0] for row in points}
    processor = osmium.FileProcessor(source, osmium.osm.WAY)
    for way in processor.with_filter(osmium.filter.KeyFilter('highway')):
        if way.tags['highway'].removesuffix('_link') not in frtollsource.ROAD_CLASSES:
            continue
        if refs := [node.ref for node in way.nodes if node.ref in point_ids]:
            yield way.id, refs, dict(way.tags)


def crossings(points, main, links, boundaries):
    eligible = {}
    for ident, lon, lat, tags in points:
        if frtollsource.public(tags) and boundaries.at(lat, lon) == 'FR':
            keep = {k: v for k, v in tags.items() if k in TAG_KEYS}
            keep.update(_toll_payment_tags(tags))
            eligible[ident] = [ident, round(lon, 7), round(lat, 7), keep]
    claims = {}
    restricted = set()
    mainline = set()
    wide = {}
    payments = {}
    for group in (main, links):
        for way, refs, tags in group:
            if tags.get('highway', '').removesuffix('_link') not in frtollsource.ROAD_CLASSES:
                continue
            if not frtollsource.public(tags):
                restricted.update(ref for ref in refs if ref in eligible)
                continue
            through = tags.get('highway') in exitsigns.MAIN_CLASSES or exitsigns.is_expressway(tags)
            lanes = str(tags.get('lanes', '')).strip()
            if lanes.isdecimal() and int(lanes) > roads.OSM_LANES[1]:
                wide[way] = int(lanes)
            toll_tags = _toll_payment_tags(tags)
            if any(k.startswith('payment:') for k in toll_tags):
                if lanes.isdecimal():
                    toll_tags['lanes'] = lanes
                payments[way] = toll_tags
            for ref in refs:
                if ref in eligible:
                    claims.setdefault(ref, set()).add(way)
                    if through:
                        mainline.add(ref)
    output = []
    for ident in sorted(eligible):
        node = eligible[ident]
        ways = sorted(claims.get(ident, ()))
        if not ways and ident in restricted:
            continue
        # Without an indexed membership, runtime must verify a nearby paved crossing.
        node[3]['osm_toll_ways'] = [int(w) for w in ways]
        if ident in mainline:
            node[3]['osm_toll_mainline'] = True
        if lane_counts := {str(way): wide[way] for way in ways if way in wide}:
            node[3]['osm_toll_lanes'] = lane_counts
        if way_payments := {str(way): payments[way] for way in ways if way in payments}:
            node[3]['osm_toll_payment'] = way_payments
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
        mainlines, links = booth_ways(args.extract, points), ()
    rows = crossings(points, mainlines, links, countrybounds.BandIndex(str(args.country_bands)))
    index = {'format': 1, 'source': args.source, 'license': 'ODbL-1.0 (OpenStreetMap contributors)', 'crossings': rows}
    payload = json.dumps(index, ensure_ascii=False, separators=(',', ':'), sort_keys=True).encode('utf-8')
    args.out.write_bytes(gzip.compress(payload, compresslevel=9, mtime=0))
    print(f'{len(rows):,} public French toll crossings, {args.out.stat().st_size:,} bytes')


if __name__ == '__main__':
    main()
