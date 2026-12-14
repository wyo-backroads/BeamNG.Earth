"""Extract French C29b stacks with explicit M2 extents from an offline Overpass JSON.

Run python tools/build_fr_allocated_signs.py input.json using this query:
[out:json][timeout:130];node["traffic_sign"~"C29B",i](41.2,-5.3,51.2,9.7);out;
"""
import json
from pathlib import Path
import re
import sys

OUT = Path(__file__).resolve().parents[1] / 'server/data/fr_allocated_signs.json'
STACK = re.compile(r'(?:^|[,;])(?:FR:)?C29B,(?:FR:)?M2\[([1-9]\d{1,4})M\](?:$|[,;])')


def extract(data):
    if data.get('remark'):
        raise ValueError('incomplete Overpass response')
    rows = []
    for node in data['elements']:
        tags = node.get('tags', {})
        sign = tags.get('traffic_sign', '').upper().replace(' ', '')
        direction = tags.get('traffic_sign:direction', tags.get('direction', ''))
        match = STACK.search(sign)
        if (node['type'] != 'node' or not match or 'FR:' not in sign
                or direction not in ('', 'forward', 'backward')):
            continue
        rows.append([node['id'], int(round(node['lat']*1.e7)), int(round(node['lon']*1.e7)),
                     int(match[1]), {'forward': 1, 'backward': -1, '': 0}[direction]])
    if not rows:
        raise ValueError('no explicit passing section lengths')
    return dict(format=1, source='© OpenStreetMap contributors, ODbL 1.0, https://www.openstreetmap.org/copyright',
                date=data['osm3s']['timestamp_osm_base'], columns='node lat_e7 lon_e7 metres direction',
                signs=sorted(rows))


if __name__ == '__main__':
    table = extract(json.loads(Path(sys.argv[1]).read_bytes()))
    OUT.write_bytes((json.dumps(table, ensure_ascii=False, indent=2)+'\n').encode())
