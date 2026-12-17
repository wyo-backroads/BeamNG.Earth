"""Extract explicitly mapped French traffic signs from a dated OSM snapshot.

Accepts sorted PBF extracts (including streamed URLs), OSM map XML, and
Overpass JSON with sign nodes and their containing ways. Use an exact France
boundary band file. The source tags stay intact for the runtime's sign parser.
"""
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
from datetime import datetime
import gzip
import json
import math
from pathlib import Path
import re
import sys
from urllib.parse import urlparse
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'server'))

SIGN_KEYS = ('traffic_sign', 'traffic_sign:forward', 'traffic_sign:backward')
KEEP_KEYS = (*SIGN_KEYS, 'direction', 'traffic_sign:direction')
CODES = ('A1A', 'A1B', 'A1C', 'A1D', 'A3', 'A3A', 'A3B', 'A4', 'A13A', 'A13B', 'A14', 'A15A1',
         'A15A2', 'A15B', 'A17', 'A18',
         'AB1', 'AB6', 'AB7', 'AB25', 'B0', 'B2A', 'B2B', 'B2C', 'B6A1', 'B6A2', 'B6A3', 'B6B2',
         'B6D', 'B7A', 'B7B', 'B8', 'B9A', 'B9B',
         'B9D', 'B9F', 'B9G', 'B9H', 'B15', 'B16', 'B21-1', 'B21-2', 'B21A1', 'B21A2',
         'B21B', 'B21C1', 'B21C2', 'B21D1', 'B21D2', 'B21E', 'B22A', 'B22B', 'B25', 'B26', 'B31',
         'B33', 'B34', 'B34A', 'B40', 'B41', 'B43', 'B44', 'B58', 'B59',
         'C1A', 'C4A', 'C4B', 'C12', 'C13A', 'C113', 'C114', 'CE22')
SIGN = re.compile(r'(?:^|[,;])\s*(?:FR:\s*)?(?:' + '|'.join(CODES) + r')(?=$|[\s,;\[(])', re.I)
MOTOR_ROADS = {'motorway', 'trunk', 'primary', 'secondary', 'tertiary', 'unclassified', 'residential',
               'living_street', 'service', 'road', 'motorway_link', 'trunk_link', 'primary_link',
               'secondary_link', 'tertiary_link'}


class Extract:
    def __init__(self):
        self.nodes = {}
        self.ways = defaultdict(set)

    def node(self, ident, lon, lat, tags, version=0):
        if not any(SIGN.search(tags.get(key) or '') for key in SIGN_KEYS):
            return
        values = {key: str(value) for key in KEEP_KEYS if (value := tags.get(key))}
        old = self.nodes.get(ident)
        if old is None or version > old[0]:
            self.nodes[ident] = (version, round(lon * 1e7), round(lat * 1e7), values)

    def way(self, ident, highway, refs):
        if highway in MOTOR_ROADS or highway == 'cycleway':
            for nid in refs:
                if nid in self.nodes and (highway != 'cycleway' or any(
                        re.search(r'\b(?:C113|C114|B9B)\b', value, re.I) for value in self.nodes[nid][-1].values())):
                    self.ways[nid].add(ident)


def xml_input(path, extract):
    """Map API responses have each complete node section before its parent ways."""
    parser = ET.iterparse(path, events=('start', 'end'))
    _, root = next(parser)
    for event, item in parser:
        if event != 'end':
            continue
        if item.tag == 'node':
            tags = {tag.get('k'): tag.get('v') for tag in item.iterfind('tag')}
            extract.node(int(item.get('id')), float(item.get('lon')), float(item.get('lat')), tags,
                         int(item.get('version', 0)))
        elif item.tag == 'way':
            highway = next((tag.get('v') for tag in item.iterfind('tag') if tag.get('k') == 'highway'), None)
            extract.way(int(item.get('id')), highway, (int(nd.get('ref')) for nd in item.iterfind('nd')))
        elif item.tag not in ('relation', 'bounds'):
            continue
        root.clear()


def overpass_input(path, extract):
    with open(path, encoding='utf-8') as stream:
        data = json.load(stream)
    if data.get('remark'):
        raise ValueError(f'{path} is an incomplete Overpass response')
    entries = data['elements']
    for row in entries:
        if row['type'] == 'node':
            extract.node(row['id'], row['lon'], row['lat'], row.get('tags', {}), row.get('version', 0))
    for row in entries:
        if row['type'] == 'way':
            extract.way(row['id'], row.get('tags', {}).get('highway'), row.get('nodes', ()))


def pbf_input(source, extract):
    import osmium
    from build_rail_tags import _Source

    with _Source(source) as stream:
        found_way = False
        objects = osmium.FileProcessor(stream, osmium.osm.NODE | osmium.osm.WAY)
        for obj in objects.with_filter(osmium.filter.KeyFilter(*SIGN_KEYS, 'highway')):
            tags = obj.tags
            if obj.is_way():
                found_way = True
                extract.way(obj.id, tags.get('highway'), (node.ref for node in obj.nodes))
            elif obj.location.valid():
                if found_way:
                    raise ValueError('PBF must list nodes before ways')
                extract.node(obj.id, obj.location.lon, obj.location.lat, tags, obj.version)


def rows(extract, borders):
    entries = sorted(extract.nodes.items())
    countries = borders.codes_at([(lat / 1e7, lon / 1e7) for _, (_, lon, lat, _) in entries])
    for (ident, (_, lon, lat, tags)), country in zip(entries, countries):
        if country == 'FR':
            matches = extract.ways[ident]
            yield [ident, lon, lat, tags, next(iter(matches)) if len(matches) == 1 else None]


def _angle(a, b):
    dx = (b['lon']-a['lon']) * math.cos(math.radians(a['lat']))
    return math.atan2(dx, b['lat']-a['lat'])


def priority_end_rows(entries, borders):
    """Derive the AB7 face and approach only from a way bearing OSM's end-of-priority tag."""
    candidates = {}
    for entry in entries:
        tags = entry.get('tags', {})
        geometry = entry.get('geometry', ())
        nodes = entry.get('nodes', ())
        highway = tags.get('highway', '')
        if (entry.get('type') != 'way' or highway not in MOTOR_ROADS or highway.startswith('motorway')
                or len(geometry) < 2 or len(nodes) != len(geometry)):
            continue
        oneway = {'yes': 1, 'true': 1, '1': 1, '-1': -1}.get(tags.get('oneway'), 0)
        for sense, direction in ((1, 'forward'), (-1, 'backward')):
            if oneway and oneway != sense:
                continue
            default = tags.get('priority_road') if sense == (oneway or 1) else None
            if tags.get('priority_road:'+direction, default) != 'end':
                continue
            points = geometry[::sense]
            start = points[0]
            nxt = next((p for p in points[1:] if p != start), None)
            if nxt is None:
                continue
            finish = points[-1]
            prev = next(p for p in reversed(points[:-1]) if p != finish)
            key = entry['id'], direction
            candidates[key] = (nodes[::sense][0], nodes[::sense][-1], start['lat'], start['lon'],
                               _angle(start, nxt), _angle(prev, finish))

    countries = borders.codes_at([(r[2], r[3]) for r in candidates.values()])
    french = {k: row for (k, row), country in zip(candidates.items(), countries) if country == 'FR'}
    ends = defaultdict(list)
    for _, end, _, _, _, angle in french.values():
        ends[end].append(angle)
    for (way, direction), (start, _, lat, lon, angle, _) in sorted(french.items()):
        # An end tag duplicated on contiguous subdivisions denotes one entrance.
        if any(math.cos(angle - prev) > .80 for prev in ends[start]):
            continue
        bearing = (math.degrees(angle) + 180.) % 360.
        yield [f'priority-end-w{way}-{direction}', round(lon*1e7), round(lat*1e7),
               {'traffic_sign': 'FR:AB7', 'direction': f'{bearing:.1f}'}, way]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sources', nargs='+', help='OSM XML, Overpass JSON, PBF paths or a PBF URL')
    parser.add_argument('--country-bands', type=Path, required=True)
    parser.add_argument('--snapshot', type=datetime.fromisoformat, required=True,
                        help='ISO date or timestamp of the source extraction')
    parser.add_argument('--coverage', choices=('national', 'local'), required=True)
    parser.add_argument('--source-url', help='Public URL of the snapshot or query endpoint, for provenance')
    parser.add_argument('--priority-ends', action='store_true', help='Read directed priority_road=end way geometries from Overpass JSON')
    parser.add_argument('--cycle-ends', action='store_true', help='Keep only nodes carrying the C114 cycle facility end face')
    parser.add_argument('--out', type=Path, default=ROOT / 'server/data/fr_regulatory_signs.json.gz')
    args = parser.parse_args()
    from countrybounds import BandIndex

    borders = BandIndex(args.country_bands)
    if args.priority_ends:
        entries = []
        for source in args.sources:
            with open(source, encoding='utf-8') as stream:
                data = json.load(stream)
            if data.get('remark'):
                parser.error(f'{source} is an incomplete Overpass response')
            entries.extend(data['elements'])
        sites = list(priority_end_rows(entries, borders))
    else:
        extract = Extract()
        for source in args.sources:
            if source.endswith(('.xml', '.osm')):
                xml_input(source, extract)
            elif source.endswith('.json'):
                overpass_input(source, extract)
            else:
                pbf_input(source, extract)
        sites = list(rows(extract, borders))
    if args.cycle_ends:
        sites = [row for row in sites if any(re.search(r'\bC114\b', row[3].get(key, ''), re.I) for key in SIGN_KEYS)]
    if not sites:
        parser.error('no matching French mapped sign nodes found')
    data = {'format': 1, 'license': 'ODbL-1.0', 'source': 'OpenStreetMap contributors',
            'coverage': args.coverage, 'snapshot': args.snapshot.isoformat(),
            'inputs': sorted({Path(urlparse(source).path).name for source in args.sources}), 'sites': sites}
    if args.source_url:
        data['source_url'] = args.source_url
    payload = json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode('utf-8')
    args.out.write_bytes(gzip.compress(payload, compresslevel=9, mtime=0))
    print(f'{len(sites):,} sign nodes, {sum(row[4] is not None for row in sites):,} exact road members, '
          f'{args.out.stat().st_size:,} bytes')


if __name__ == '__main__':
    main()
