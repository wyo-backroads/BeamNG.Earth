"""Build sparse icy-road warning sites from mapped French mountain-pass approaches.

Each input is a complete Overpass JSON response in the form NAME=PATH, with
named mountain-pass nodes and the geometry of their parent road ways. Query:

    [out:json][timeout:30];
    node["mountain_pass"="yes"]["name"]["ele"](S,W,N,E)->.passes;
    .passes out body;
    way(bn.passes)["highway"~"^(primary|secondary|tertiary|unclassified)$"];
    out geom;

Only warning signs are generated. Chain and winter-zone obligations come from
explicit sign mapping in a separate bundle.
"""
import argparse
from bisect import bisect_right
from collections import defaultdict
import gzip
import json
import math
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'server'))
from countrybounds import BandIndex  # noqa: E402

MASKS = {'alps': (1450, 17), 'pyrenees': (1250, 9), 'central': (1100, 7),
         'east': (920, 11), 'corsica': (1050, 4)}  # elevation floor and maximum saddles per region
ROAD_CLASSES = frozenset(('primary', 'secondary', 'tertiary', 'unclassified'))
UNPAVED = frozenset(('unpaved', 'gravel', 'fine_gravel', 'dirt', 'ground', 'grass', 'earth', 'sand', 'mud', 'rock'))
LEADS_M = (315., 360., 270., 400., 220., 175., 135.)
ROAD_SAMPLE_M = 16.
MIN_PASS_DISTANCE_M = 8500.
WINTER_WARNING = 'FR:A4,M9z[VERGLAS FRÉQUENT]'


def scale(lat):
    return 111320. * math.cos(math.radians(lat)), 111132.


def distance(a, b, lon_scale, lat_scale):
    return math.hypot((a[0]-b[0])*lon_scale, (a[1]-b[1])*lat_scale)


def _point(line, arc, station):
    i = min(bisect_right(arc, station)-1, len(arc)-2)
    a, b = line[i:i+2]
    length = arc[i+1]-arc[i]
    ratio = (station-arc[i])/length if length else 0.
    return a[0]+ratio*(b[0]-a[0]), a[1]+ratio*(b[1]-a[1])


def _bearing(a, b, lon_scale, lat_scale):
    return math.degrees(math.atan2((b[0]-a[0])*lon_scale, (b[1]-a[1])*lat_scale)) % 360.


def approach(line):
    """Select a readable post near the preferred altitude approach distance."""
    lon_scale, lat_scale = scale(line[0][1])
    arc = [0.]
    for a, b in zip(line, line[1:]):
        arc.append(arc[-1]+distance(a, b, lon_scale, lat_scale))
    for lead in LEADS_M:
        if lead+ROAD_SAMPLE_M > arc[-1]:
            continue
        a = _point(line, arc, lead-ROAD_SAMPLE_M)
        center = _point(line, arc, lead)
        b = _point(line, arc, lead+ROAD_SAMPLE_M)
        inbound = _bearing(a, center, lon_scale, lat_scale)
        outbound = _bearing(center, b, lon_scale, lat_scale)
        if abs((outbound-inbound+180.) % 360.-180.) <= 27.:
            # The sign looks down the approach, toward an arriving driver.
            return center, round(_bearing(a, b, lon_scale, lat_scale), 1) % 360.
    return None


def _drivable(tags):
    return (tags.get('highway') in ROAD_CLASSES and tags.get('junction') != 'roundabout'
            and tags.get('surface') not in UNPAVED
            and all(tags.get(key) not in ('no', 'private') for key in ('motor_vehicle', 'motorcar', 'access')))


def candidates(elements, minimum):
    summits = {}
    for f in elements:
        if f['type'] != 'node':
            continue
        tags = f.get('tags', {})
        try:
            height = float(tags['ele'])
        except (KeyError, TypeError, ValueError):
            continue
        if math.isfinite(height) and height >= minimum and tags.get('mountain_pass') == 'yes' and tags.get('name'):
            summits[f['id']] = (height, tags['name'], (f['lon'], f['lat']))
    roads = defaultdict(list)
    for f in elements:
        if f['type'] != 'way' or not _drivable(f.get('tags', {})):
            continue
        nodes, geom = f.get('nodes', ()), f.get('geometry', ())
        if len(nodes) != len(geom) or any(not point for point in geom):
            continue
        indices = [(i, node) for i, node in enumerate(nodes) if node in summits]
        if not indices:
            continue
        line = [(point['lon'], point['lat']) for point in geom]
        one_way = f['tags'].get('oneway')
        for i, node in indices:
            if i and one_way != '-1' and (site := approach(line[i::-1])):
                roads[node].append((f['id'], *site))
            if i+1 < len(line) and one_way not in ('yes', '1', 'true') and (site := approach(line[i:])):
                roads[node].append((f['id'], *site))
    return [(node, *summits[node], roads[node]) for node in roads]


def _separate_sites(options):
    found = []
    for way, ll, bearing in sorted(options):
        if not any(abs((bearing-old+180.) % 360.-180.) < 55. for _, _, old in found):
            found.append((way, ll, bearing))
    # A saddle may have side roads. A single approach on each side is enough.
    return sorted(found, key=lambda row: row[2])[:2]


def build(inputs, borders):
    metadata = defaultdict(set)
    regions = defaultdict(dict)
    entries = []
    selected = {}
    for name, path in inputs:
        with open(path, encoding='utf-8') as f:
            source = json.load(f)
        if source.get('remark'):
            raise ValueError(f'{path} is an incomplete Overpass response')
        metadata[name].add(str(source.get('osm3s', {}).get('timestamp_osm_base', 'unknown')))
        for feature in source['elements']:
            regions[name].setdefault((feature['type'], feature['id']), feature)
    for name, elements in regions.items():
        minimum, limit = MASKS[name]
        selected_here = 0
        for node, height, label, (lon, lat), options in sorted(candidates(elements.values(), minimum),
                                                               key=lambda row: (-row[1], row[0])):
            if selected_here >= limit:
                break
            ll = (lon, lat)
            lon_scale, lat_scale = scale(lat)
            if any(distance(ll, tuple(old['lonlat']), lon_scale, lat_scale) < MIN_PASS_DISTANCE_M
                   for old in selected.values()):
                continue
            countries = borders.codes_at([(lat, lon), *((y, x) for _, (x, y), _ in options)])
            if countries[0] != 'FR':
                continue
            found = _separate_sites(site for site, country in zip(options, countries[1:]) if country == 'FR')
            if not found:
                continue
            selected[node] = {'name': label, 'elevation': height, 'lonlat': [lon, lat], 'region': name}
            selected_here += 1
            for i, (way, (x, y), bearing) in enumerate(found, start=1):
                entries.append([f'pass-{node}-{i}', round(x*1e7), round(y*1e7),
                                {'traffic_sign': WINTER_WARNING, 'direction': str(bearing)}, way])
    return {'format': 1, 'license': 'ODbL-1.0', 'source': 'OpenStreetMap contributors',
            'placement': 'Estimated icy-road warnings on mapped pass approaches',
            'sources': {name: sorted(times) for name, times in metadata.items()}, 'passes': selected, 'sites': entries}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sources', nargs='+', help='each source is a region name and Overpass JSON path joined by =')
    parser.add_argument('--country-bands', type=Path, required=True)
    parser.add_argument('--out', type=Path, default=ROOT / 'server/data/fr_winter_passes.json.gz')
    args = parser.parse_args()
    pairs = [entry.split('=', 1) for entry in args.sources]
    if any(len(pair) != 2 or pair[0] not in MASKS for pair in pairs):
        parser.error('expected alps, pyrenees, central, east or corsica followed by =PATH')
    data = build(pairs, BandIndex(args.country_bands))
    if not data['sites']:
        parser.error('no French pass approaches found')
    encoded = json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode('utf-8')
    args.out.write_bytes(gzip.compress(encoded, compresslevel=9, mtime=0))
    print(f"{len(data['sites'])} advisory signs across {len(data['passes'])} mountain passes")


if __name__ == '__main__':
    main()
