"""Build advisory C50 candidates from a local Overpass JSON snapshot, never at runtime.

Reproduce by requesting QUERY from an Overpass endpoint (snapshot metadata is
saved in the output), then run build_fr_shared_routes.py INPUT.json OUTPUT.json.
A source trace indicates a shared lane, *not* a surveyed sign or legal obligation.
"""
import argparse
import json
import math
from pathlib import Path

QUERY = ('[out:json][timeout:80][maxsize:268435456];'
         'area["ISO3166-1"="FR"]["admin_level"="2"]->.fr;'
         'way["highway"~"^(tertiary|unclassified)$"]["cycleway"="shared_lane"](area.fr);out geom;')


def eligible(tags):
    if tags.get('highway') not in ('tertiary', 'unclassified') or tags.get('cycleway') != 'shared_lane':
        return False
    if any(tags.get(k, 'no') not in ('no', 'false', '0') for k in
           ('motorroad', 'expressway', 'oneway', 'bridge', 'tunnel', 'lit', 'segregated')):
        return False
    if any(tags.get(k, 'yes') not in ('yes', 'permissive', 'designated') for k in
           ('access', 'vehicle', 'motor_vehicle', 'motorcar', 'bicycle')):
        return False
    if (tags.get('name', '').lower().startswith(('rue ', 'avenue ', 'boulevard ', 'place ', 'impasse '))
            or tags.get('surface', 'asphalt') not in ('asphalt', 'paved', 'concrete')
            or any(k.endswith((':forward', ':backward')) for k in tags)):
        return False
    if (tags.get('junction') or tags.get('lanes', '2') not in ('1', '2')
            or tags.get('sidewalk', 'no') not in ('no', 'none')
            or tags.get('maxspeed', '70') not in ('60', '70', '80', 'FR:rural')
            or any(k.endswith(':conditional') or k.startswith(('cycleway:left', 'cycleway:right', 'cycleway:both'))
                   for k in tags)):
        return False
    return True


def distance(a, b):
    return 111200 * math.hypot(a[1]-b[1], (a[0]-b[0])*math.cos(math.radians(a[1])))


def trace(geometry):
    """Midpoint with 25 m either side for a two-sided live geometry check."""
    pts = [(p['lon'], p['lat']) for p in geometry]
    lengths = [distance(a, b) for a, b in zip(pts, pts[1:])]
    length = sum(lengths)
    if length < 150:
        return
    def sample(s):
        for a, b, d in zip(pts, pts[1:], lengths):
            if d > 0 and s <= d:
                return [round((x + (y-x)*s/d)*1e7) for x, y in zip(a, b)]
            s -= d
    return length, [sample(length/2+d) for d in (-25, 0, 25)]


def build(data):
    if 'remark' in data or not data['elements']:
        raise ValueError('Incomplete shared-lane snapshot')
    candidates = []
    for row in data['elements']:
        if eligible(row['tags']):
            result = trace(row['geometry'])
            if result:
                length, points = result
                candidates.append((-round(length), row['id'], points))
    centres, ways = [], {}
    # Keep the longest mapped segment first, once per km even at tile boundaries.
    for _, way, points in sorted(candidates):
        point = [i/1e7 for i in points[1]]
        if all(distance(point, other) >= 1000 for other in centres):
            centres.append(point)
            ways[way] = points
    return dict(format=1, attribution='© OpenStreetMap contributors — https://www.openstreetmap.org/copyright',
                license='ODbL-1.0', timestamp=data['osm3s']['timestamp_osm_base'], query=QUERY,
                source_ways=len(data['elements']), traces=ways)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    out = build(json.loads(args.input.read_bytes()))
    args.output.write_bytes((json.dumps(out, ensure_ascii=False, sort_keys=True, separators=(',', ':'))+'\n').encode())
    print(len(out['traces']), 'candidate traces')
