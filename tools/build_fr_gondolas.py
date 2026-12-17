"""Build the French Alps gondola pilot from OpenStreetMap Overpass routes and all their nodes.

    [out:json][timeout:70];
    way["aerialway"="gondola"](44.85,5.55,46.45,7.42);
    (._;>;);
    out body;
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
import gzip
import json
import math
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'server'))
from countrybounds import BandIndex  # noqa: E402

PILOT_WAYS = (
    25277191, 187932942, 23186074, 37281908,  # Chamonix valley
    446569623, 24898714,  # Portes du Soleil
    1344604210, 1344604208,  # Transarc, Les Arcs
)
MAX_SPAN_M = 600.0
POINT_TYPES = {'station': 's', 'pylon': 'p'}
INACTIVE = ('abandoned', 'construction', 'demolished', 'disused', 'proposed', 'removed')


def snapshot(path):
    with path.open(encoding='utf-8') as source:
        feed = json.load(source)
    timestamp = feed.get('osm3s', {}).get('timestamp_osm_base')
    if feed.get('remark') or not timestamp or not feed.get('elements'):
        raise ValueError(f'{path} is missing a complete Overpass response and timestamp')
    return feed['elements'], timestamp


def active(tags, timestamp):
    opening = tags.get('opening_date', '')
    if opening and opening[:4].isdigit() and opening[:10] > timestamp[:10]:
        return False
    return all(tags.get(key) in (None, '', 'no', 'false', '0') and not tags.get(f'{key}:aerialway')
               for key in INACTIVE)


def meters(a, b):
    lon_scale = 111320. * math.cos(math.radians((a[0] + b[0]) * .5))
    return math.hypot((b[0] - a[0]) * 111132., (b[1] - a[1]) * lon_scale)


def build(path, borders):
    elements, timestamp = snapshot(path)
    nodes = {e['id']: e for e in elements if e['type'] == 'node'}
    ways = {e['id']: e for e in elements if e['type'] == 'way' and e['id'] in PILOT_WAYS}
    missing_ways = set(PILOT_WAYS) - ways.keys()
    if missing_ways:
        raise ValueError(f'Pilot gondola ways are missing: {sorted(missing_ways)}')
    routes = []
    for way_id in PILOT_WAYS:
        way = ways[way_id]
        tags = way.get('tags', {})
        if tags.get('aerialway') != 'gondola' or not active(tags, timestamp) or not tags.get('name'):
            raise ValueError(f'Pilot way {way_id} is no longer mapped as a named operating gondola')
        way_nodes = [nodes[node_id] for node_id in way['nodes']]
        points = [(p['lat'], p['lon'], POINT_TYPES.get(p.get('tags', {}).get('aerialway'), '')) for p in way_nodes]
        if not points or points[0][2] != 's' or points[-1][2] != 's':
            raise ValueError(f'Pilot way {way_id} requires mapped terminal stations')
        if any(code != 'FR' for code in borders.codes_at([(lat, lon) for lat, lon, _ in points])):
            raise ValueError(f'Pilot way {way_id} leaves France')
        supports = [(lat, lon) for lat, lon, kind in points if kind]
        if (sum(kind == 'p' for _, _, kind in points) < 2
                or any(not 0 < meters(a, b) <= MAX_SPAN_M for a, b in zip(supports, supports[1:]))):
            raise ValueError(f'Pilot way {way_id} has an unverified cable span')
        routes.append({'id': way_id, 'name': tags['name'],
                       'points': [[round(lat * 1e7), round(lon * 1e7), kind] for lat, lon, kind in points]})
    transarc_i, transarc_ii = ways[1344604210]['nodes'], ways[1344604208]['nodes']
    if len({transarc_i[0], transarc_i[-1]} & {transarc_ii[0], transarc_ii[-1]}) != 1:
        raise ValueError('The two Transarc routes must share one terminal node at Les Plagnettes')
    return {'format': 1, 'license': 'ODbL-1.0',
            'source': {'name': 'OpenStreetMap contributors', 'timestamp': timestamp},
            'routes': sorted(routes, key=lambda route: route['id'])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('routes', type=Path, help='Overpass JSON with gondola ways and all their nodes')
    parser.add_argument('--country-bands', required=True, type=Path)
    parser.add_argument('--out', type=Path, default=ROOT / 'server/data/fr_gondolas.json.gz')
    args = parser.parse_args()
    data = build(args.routes, BandIndex(args.country_bands))
    encoded = json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode('utf-8')
    args.out.write_bytes(gzip.compress(encoded, compresslevel=9, mtime=0))


if __name__ == '__main__':
    main()
