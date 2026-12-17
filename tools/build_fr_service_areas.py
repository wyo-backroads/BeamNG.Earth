#!/usr/bin/env python3
"""Build the offline French rest/service area amenity catalogue from OSM extracts."""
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
from collections import Counter, defaultdict
import gzip
import json
import math
from pathlib import Path
import pickle
import re
import sys
import unicodedata
from xml.etree import ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'server'))

import countrybounds
import exitsigns
import frservices
import signshards

AREA_CLASSES = {'rest_area', 'services'}
AMENITY = {'parking': 'parking', 'fuel': 'fuel', 'charging_station': 'charging',
           'toilets': 'toilets', 'restaurant': 'food', 'cafe': 'coffee', 'fast_food': 'food',
           'food_court': 'food', 'car_wash': 'wash'}
TOURISM = {'picnic_site': 'picnic', 'information': 'information', 'hotel': 'lodging', 'motel': 'lodging'}
ORDER = ('accessible', 'parking', 'truck_parking', 'toilets', 'fuel', 'charging', 'food', 'coffee',
         'shop', 'picnic', 'information', 'wash', 'lodging')
DEGREES = .015
MAX_CONNECTORS = 4
MAX_CONNECTOR_DISTANCE = 450.


def attrs(element):
    return {tag.get('k'): tag.get('v') for tag in element.findall('tag')}


def ll(item):
    return float(item['lon']), float(item['lat'])


def elements(path):
    if path.suffix in {'.xml', '.osm'}:
        document = ET.parse(path).getroot()
        nodes = {n.get('id'): ll(n.attrib) for n in document.findall('node')}
        for kind in ('node', 'way'):
            for obj in document.findall(kind):
                tags = attrs(obj)
                refs = [n.get('ref') for n in obj.findall('nd')]
                points = [nodes[n] for n in refs if n in nodes] if refs else [nodes[obj.get('id')]]
                if tags and points:
                    yield kind, int(obj.get('id')), tags, points
        return
    document = json.loads(path.read_bytes())
    if isinstance(document, list):
        for obj in document:
            yield 'node', obj['id'], obj['tags'], [obj['position']]
        return
    if document.get('remark'):
        raise ValueError(f'Incomplete Overpass response in {path}: {document["remark"]}')
    for obj in document['elements']:
        tags = obj.get('tags', {})
        points = obj.get('geometry') or ([obj['center']] if 'center' in obj else [])
        if not points and obj['type'] == 'relation':
            points = next((member.get('geometry', []) for member in obj.get('members', ())
                           if member.get('role') == 'outer' and member.get('geometry')), [])
        if not points and obj['type'] == 'node':
            points = [obj]
        if points:
            yield obj['type'], obj['id'], tags, list(map(ll, points))


def park_icons(tags):
    if tags.get('access') in {'private', 'no', 'permit'}:
        return set()
    icons = {AMENITY.get(tags.get('amenity')), TOURISM.get(tags.get('tourism'))}
    if tags.get('leisure') == 'picnic_table' or tags.get('picnic_table') == 'yes':
        icons.add('picnic')
    if tags.get('wheelchair') == 'yes' or tags.get('toilets:wheelchair') == 'yes':
        icons.add('accessible')
    for key in ('parking', 'toilets', 'fuel', 'car_wash'):
        if tags.get(key) in {'yes', 'surface', 'multi-storey', 'underground'}:
            icons.add(AMENITY[key])
    if tags.get('shop') in {'convenience', 'supermarket', 'general'}:
        icons.add('shop')
    if (tags.get('hgv') == 'designated' and 'parking' in icons
            or re.fullmatch(r'0*[1-9][0-9]*', tags.get('capacity:hgv', ''))):
        icons.add('truck_parking')
    if tags.get('motorcar') == 'no' or tags.get('hgv') == 'designated':
        icons.discard('parking')
    return icons - {None}


def primary(tags, icons):
    # The shop or toilets at a fuel station aren't a second building at its pump.
    key = AMENITY.get(tags.get('amenity')) or TOURISM.get(tags.get('tourism'))
    if key == 'parking' and 'truck_parking' in icons:
        return 'truck_parking'
    if key in icons:
        return key
    return next((k for k in ('shop', 'picnic') if k in icons), None)


def key(name):
    normalized = unicodedata.normalize('NFKD', str(name)).casefold()
    tokens = re.findall(r'[a-z0-9]+', ''.join(c for c in normalized if not unicodedata.combining(c)))
    if tokens[:1] == ['aire']:
        tokens = tokens[1:]
        if tokens[:2] in (['de', 'repos'], ['de', 'services']):
            tokens = tokens[2:]
        if tokens and tokens[0] in {'de', 'du', 'des', 'd'}:
            tokens = tokens[1:]
    return tuple(tokens)


def block(point):
    return tuple(math.floor(v / DEGREES) for v in point)


def neighbouring(index, point):
    x, y = block(point)
    return [row for a in range(x-1, x+2) for b in range(y-1, y+2) for row in index.get((a, b), ())]


def inside(point, ring):
    x, y = point
    fill = False
    for (a, b), (c, d) in zip(ring[:-1], ring[1:]):
        if (b > y) != (d > y) and x < (c-a) * (y-b) / (d-b) + a:
            fill = not fill
    return fill


def metres(a, b):
    return 111195. * math.hypot((b[0]-a[0]) * math.cos(math.radians(a[1])), b[1]-a[1])


def features(paths, countries, facilities=None):
    areas, amenities = {}, {}
    for filename in paths:
        for osm_type, osm_id, tags, path in elements(filename):
            ident = f'{osm_type[0]}{osm_id}'
            # Later extracts can supersede or withdraw a previous amenity.
            areas.pop(ident, None)
            amenities.pop(ident, None)
            area = tags.get('highway') in AREA_CLASSES
            icons = park_icons(tags)
            if not icons and not area:
                continue
            if tags.get('access') in {'private', 'no', 'permit'}:
                continue
            ring = path if len(path) >= 4 and path[0] == path[-1] else ()
            point = tuple(np.asarray(path[:-1] if ring else path).mean(axis=0))
            if area:
                title = tags.get('name')
                areas[ident] = (ident, point, ring, title, tags['highway'], icons)
            elif icons:
                amenities[ident] = (point, icons, primary(tags, icons))
    area_index = defaultdict(list)
    amenity_index = defaultdict(list)
    for area in areas.values():
        ident, point, ring, _, _, icons = area
        if countries.at(point[1], point[0]) != 'FR':
            continue
        area_index[block(point)].append(area)
    for point, icons, role in amenities.values():
        amenity_index[block(point)].append((point, icons, role))
    for group in area_index.values():
        for ident, point, ring, title, kind, icons in group:
            if not ring:
                continue
            pois = set()
            for amenity, more, role in neighbouring(amenity_index, point):
                if inside(amenity, ring):
                    icons.update(more)
                    if role:
                        pois.add((role, *amenity))
            if facilities is not None:
                facilities[ident] = dict(ring=ring, name=title or '', kind=kind, pois=sorted(pois),
                                         icons=[k for k in ORDER if k in icons])
    return area_index, {k: [(p, icons) for p, icons, _ in rows] for k, rows in amenity_index.items()}


def match(index, ramp, names=()):
    """Require the directed ramp to reach a mapped site, with stronger latitude for posted names."""
    end = ramp[-1]
    name_keys = {key(n) for n in names}
    candidates = []
    for ident, point, ring, name, kind, icons in neighbouring(index, end):
        distance = metres(end, point)
        reaches = bool(ring and inside(end, ring))
        named = name and key(name) and key(name) in name_keys
        if reaches or named and distance <= 700. or distance <= (75. if names else 38.):
            rank = 0 if reaches else 1 if named else 2
            candidates.append((rank, distance, ident, (name, kind, icons)))
    return min(candidates, default=None)


def terminal_icons(index, extra, names):
    """Associate nearby mapped POIs only with a directed, service-only branch."""
    label = extra['label']
    posted = label.get('fr_full_names') or label.get('names', ())
    if label.get('ref') or not posted or not set(map(key, posted)).issubset(set(map(key, names))):
        return set()
    tags = extra.get('main_tags', {})
    if (tags.get('highway') not in ('motorway', 'trunk') and not exitsigns.is_expressway(tags)) or not extra.get('side'):
        return set()
    approach = extra['approach']
    end = extra['ramp'][-1]
    lon, lat = approach[-1]
    east = math.cos(math.radians(lat))

    def offset(point):
        return ((point[0] - lon) * east * 111195., (point[1] - lat) * 111195.)

    dx, dy = offset(approach[-2])
    length = math.hypot(dx, dy)
    if not length:
        return set()
    right = (-dy/length*extra['side'], dx/length*extra['side'])

    def verge(point):
        px, py = offset(point)
        return px*right[0] + py*right[1]

    if verge(end) < 14.:
        return set()
    icons = set()
    for point, more in neighbouring(index, end):
        if metres(point, end) <= 65. and verge(point) >= 14.:
            icons.update(more)
    return icons


def station(obj, name, icons, source=None, fallback=None):
    e = obj['exit']
    lon, lat = junction = e['approach'][-1]
    a = e['approach'][-2]
    dx, dy = (lon-a[0])*math.cos(math.radians(lat)), lat-a[1]
    length = math.hypot(dx, dy)
    if not length:
        return None
    row = dict(ramp_id=e['ramp_id'], junction=junction, travel=[round(dx/length, 7), round(dy/length, 7)],
               main_ids=e['main_ids'], name=name, icons=[icon for icon in ORDER if icon in icons])
    if source:
        row['osm_site'] = source
    if fallback is not None:
        row['fallback'] = fallback
    return row


def signs(directory):
    for path in sorted(directory.rglob('*.json.gz')):
        with gzip.open(path, 'rt', encoding='utf-8') as stream:
            rows = json.load(stream)['objects']
        for row in rows:
            if row['k'] != 'exit':
                continue
            e = dict(row['d'])
            for field in ('approach', 'ramp'):
                e[field] = signshards.decode_path(e[field], row['lon'], row['lat'])
            yield dict(id=row['id'], lon=row['lon'], lat=row['lat'], exit=e)


class Coordinates:
    def __init__(self, data):
        self.ids, self.lon, self.lat = data

    def index(self, ident):
        i = np.searchsorted(self.ids, ident)
        if i == len(self.ids) or self.ids[i] != ident:
            raise KeyError(ident)
        return i

    def __contains__(self, ident):
        try:
            self.index(ident)
        except KeyError:
            return False
        return True

    def __getitem__(self, ident):
        i = self.index(ident)
        return float(self.lon[i]), float(self.lat[i])


def connected_sites(index, main, links, coords):
    """Reach the interior of a mapped site along a short, unbranched public exit chain."""
    main_nodes = {node for _, path, _ in main for node in path}
    outgoing = defaultdict(list)
    ramps = []
    for wid, path, tags in links:
        direction = exitsigns._direction(tags)
        if (not direction or len(path) < 2 or tags.get('access') in ('private', 'no')
                or tags.get('service') == 'emergency_access'):
            continue
        nodes = path if direction > 0 else path[::-1]
        if not all(node in coords for node in nodes):
            continue
        outgoing[nodes[0]].append((wid, nodes))
        if nodes[0] in main_nodes:
            ramps.append((wid, nodes))

    def length(nodes):
        points = [coords[node] for node in nodes]
        return sum(metres(a, b) for a, b in zip(points[:-1], points[1:]))

    result = {}
    for rid, nodes in ramps:
        if nodes[-1] not in outgoing or any(node in main_nodes for node in nodes[1:]):
            continue
        path, visited, total = list(nodes), {rid}, length(nodes)
        for _ in range(MAX_CONNECTORS):
            options = outgoing.get(path[-1], ())
            if len(options) != 1:
                break
            wid, following = options[0]
            if wid in visited or any(node in main_nodes for node in following[1:]):
                break
            visited.add(wid)
            total += length(following)
            if total > MAX_CONNECTOR_DISTANCE:
                break
            path.extend(following[1:])
            if total < 62.:
                continue
            hit = match(index, [coords[path[-1]]])
            if hit and hit[0] == 0:
                result[rid] = hit, path
                break
    return result


def direct_fallbacks(index, seen, main, links, junctions, coords, connected):
    """Reconstruct an unsigned approach only where mapped directed geometry reaches the site."""
    target, exact = [], {}
    for way_id, original, tags in links:
        direction = exitsigns._direction(tags)
        if way_id in seen or not direction or len(original) < 2:
            continue
        path = original if direction > 0 else original[::-1]
        if path[0] not in coords or path[-1] not in coords:
            continue
        if exitsigns.labels(junctions.get(path[0], {}), tags, direction < 0):
            continue
        hit = None
        if metres(coords[path[0]], coords[path[-1]]) >= 62.:
            hit = match(index, [coords[path[-1]]])
        if hit is None and way_id in connected:
            hit, path = connected[way_id]
        if hit is None:
            continue
        _, _, ident, (title, kind, icons) = hit
        name = title or ('Aire de services' if kind == 'services' else 'Aire de repos')
        side = ':backward' if direction < 0 else ':forward'
        target.append((way_id, path if direction > 0 else path[::-1], dict(tags, **{'destination' + side: name})))
        exact[way_id] = name, ident, icons
    for obj in exitsigns.index_records(main, target, coords, junctions, french=True):
        e, = obj['ways']
        name, ident, icons = exact[e['ramp_id']]
        fallback = {field: e[field] for field in ('ramp_id', 'approach', 'ramp', 'main_ids', 'side', 'main_tags')}
        yield station(dict(exit=e), name, icons, ident, fallback)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('features', nargs='+', type=Path, help='OSM XML, Overpass JSON, or Geofabrik tagged node extracts')
    ap.add_argument('--signs', type=Path, default=ROOT / 'server/data/fr_signs')
    ap.add_argument('--ways', type=Path, help='optional trusted Geofabrik first-pass national sign-builder cache')
    ap.add_argument('--nodes', type=Path, help='matching second-pass national sign-builder cache')
    ap.add_argument('--country-bands', type=Path, required=True)
    ap.add_argument('--source', required=True, help='source snapshots and provenance to record in the output')
    ap.add_argument('--out', type=Path, default=frservices.DATA)
    args = ap.parse_args()
    if bool(args.ways) != bool(args.nodes):
        ap.error('--ways and --nodes must be supplied together')
    index, amenity_index = features(args.features, countrybounds.BandIndex(str(args.country_bands)))
    connected = {}
    if args.ways:
        with args.ways.open('rb') as stream:
            main, links, junctions, *_ = pickle.load(stream)
        with args.nodes.open('rb') as stream:
            coords = Coordinates(pickle.load(stream))
        connected = connected_sites(index, main, links, coords)
    output, seen = [], set()
    for obj in signs(args.signs):
        extra = obj['exit']
        seen.add(extra['ramp_id'])
        names = frservices.names(extra['label'])
        direct = names or metres(extra['ramp'][0], extra['ramp'][-1]) >= 62.
        hit = match(index, extra['ramp'], names) if direct else None
        if hit is None and extra['ramp_id'] in connected:
            hit, _ = connected[extra['ramp_id']]
        if hit:
            _, _, ident, (title, kind, icons) = hit
        elif names:
            ident, icons = None, set()
        else:
            continue
        name = names[0] if names else title or ('Aire de services' if kind == 'services' else 'Aire de repos')
        if not ident or ident.startswith('n'):
            icons = icons | terminal_icons(amenity_index, extra, names)
        output.append(station(obj, name, icons, ident))
    if args.ways:
        output.extend(direct_fallbacks(index, seen, main, links, junctions, coords, connected))
    output = sorted((r for r in output if r), key=lambda row: row['ramp_id'])
    doc = dict(format=1, license='OpenStreetMap contributors, ODbL 1.0. https://www.openstreetmap.org/copyright',
               source=args.source, sites=output)
    args.out.write_text(json.dumps(doc, ensure_ascii=False, separators=(',', ':')) + '\n', encoding='utf-8')
    print(len(output), 'mapped directed approaches,', sum('osm_site' in r for r in output),
          'matched facility records,', sum('fallback' in r for r in output), 'additional linked approaches')
    print(dict(Counter(icon for r in output for icon in r['icons'])))


if __name__ == '__main__':
    main()
