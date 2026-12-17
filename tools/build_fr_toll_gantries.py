#!/usr/bin/env python3
"""Compile active French free-flow toll points and their mapped shared spans."""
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
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'server'))

import countrybounds
import frtollsource


def records(source):
    """One pass, also usable with a streamed France PBF via /dev/stdin."""
    if str(source).endswith('.json'):
        for item in json.loads(Path(source).read_bytes())['elements']:
            tags = item.get('tags', {})
            if item['type'] == 'node' and tags.get('highway') == 'toll_gantry':
                yield [item['id'], item['lon'], item['lat'], tags]
            elif item['type'] == 'way' and tags.get('man_made') == 'gantry':
                yield ['way', item['id'], item['nodes']]
        return
    import osmium

    if source == '-':
        source = osmium.io.File('/dev/stdin', 'pbf')
    wanted = osmium.filter.TagFilter(('highway', 'toll_gantry'), ('man_made', 'gantry'))
    for item in osmium.FileProcessor(source, osmium.osm.NODE | osmium.osm.WAY).with_filter(wanted):
        if item.is_node() and item.tags.get('highway') == 'toll_gantry' and item.location.valid():
            yield [item.id, item.location.lon, item.location.lat, dict(item.tags)]
        elif item.is_way() and item.tags.get('man_made') == 'gantry':
            yield ['way', item.id, [node.ref for node in item.nodes]]


def crossings(rows, bounds):
    positions, spans = {}, {}
    for row in rows:
        if row[0] == 'way':
            for node in row[2]:
                spans[node] = min(row[1], spans.get(node, row[1]))
            continue
        ident, lon, lat, tags = row
        if (tags.get('highway') != 'toll_gantry' or not frtollsource.public(tags)
                or any(tags.get(key) == 'yes' for key in ('disused', 'abandoned', 'removed', 'demolished'))
                or bounds.at(lat, lon) != 'FR'):
            continue
        retained = {k: tags[k] for k in ('operator', 'name', 'highway:ref') if k in tags}
        positions[ident] = [ident, round(lon, 7), round(lat, 7), retained]
    for ident in sorted(positions):
        row = positions[ident]
        if ident in spans:
            row[3]['gantry'] = str(spans[ident])
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('extract', nargs='+', help='local OSM PBF/XML extract(s), or - for PBF on stdin')
    parser.add_argument('--base', type=Path, help='prior index for a disjoint supplemental OSM extract')
    parser.add_argument('--source', required=True, help='OSM snapshot and territory for attribution')
    parser.add_argument('--country-bands', type=Path, required=True)
    parser.add_argument('--out', type=Path, default=frtollsource.GANTRIES)
    args = parser.parse_args()
    rows = (item for source in args.extract for item in records(source))
    result = list(crossings(rows, countrybounds.BandIndex(str(args.country_bands))))
    if args.base:
        base = json.loads(gzip.decompress(args.base.read_bytes()))
        if base['format'] != 1 or set(r[0] for r in result).intersection(r[0] for r in base['crossings']):
            parser.error('An incremental extract must be disjoint from the base inventory')
        result = sorted([*base['crossings'], *result], key=lambda row: row[0])
    if not result:
        parser.error('No active gantry points were found')
    index = dict(format=1, source=args.source, license='ODbL-1.0 (OpenStreetMap contributors)', crossings=result)
    raw = json.dumps(index, ensure_ascii=False, separators=(',', ':'), sort_keys=True).encode('utf-8')
    args.out.write_bytes(gzip.compress(raw, compresslevel=9, mtime=0))
    print(f'{len(result)} French free-flow crossings')


if __name__ == '__main__':
    main()
