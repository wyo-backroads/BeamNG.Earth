"""Offline phone inference at surveyed motorway refuges. Rebuild after either OSM snapshot changes.

No nearest-road inference for ordinary bays. A supported route has at least twenty independent
refuge observations, 90% with compatible mapped phones. Require corroboration ahead AND behind.
The resulting positions are centreline anchors, never advertised as surveyed phones.
"""
import gzip
import hashlib
import json
from pathlib import Path
import math
from collections import defaultdict

DATA = Path(__file__).resolve().parents[1] / 'server' / 'data'


def delta(a, b):
    return ((b[0] - a[0]) * 111320 * math.cos(math.radians(a[1])), (b[1] - a[1]) * 111320)


def build(bays, phones):
    by_route = defaultdict(list)
    grid = defaultdict(list)
    for p in phones:
        grid[math.floor(p['lon'] * 20), math.floor(p['lat'] * 20)].append((p['lon'], p['lat']))
    for b in sorted(bays, key=lambda r: r['id']):
        if (b.get('kind') != 'pull_over' or not b.get('route', '').startswith('A') or
                not b.get('road_ids') or not any(s['tags'].get('highway') == 'emergency_bay' for s in b['source'])):
            continue
        q = b['feature_point']
        tx, ty = b['travel']
        gx, gy = (math.floor(v * 20) for v in q)
        points = [delta(q, p) for x in range(gx-1, gx+2) for y in range(gy-1, gy+2)
                  for p in grid.get((x, y), ())]
        same_side = any(2. <= x*ty - y*tx <= 22. and math.hypot(x, y) <= 60. for x, y in points)
        vacant = not any(math.hypot(x, y) <= 900. for x, y in points)
        by_route[b['route']].append((b, same_side, vacant))
    result = []
    for route, records in sorted(by_route.items()):
        supported = [b for b, match, _ in records if match]
        if len(records) < 20 or 10 * len(supported) < 9 * len(records):
            continue
        for b, _, vacant in records:
            if not vacant:
                continue
            q = b['feature_point']
            tx, ty = b['travel']
            ahead, behind = [], []
            for peer in supported:
                x, y = delta(q, peer['feature_point'])
                reach = math.hypot(x, y)
                ux, uy = peer['travel']
                if (1400 <= reach <= 12500 and abs(x*ty-y*tx) < .5*reach and tx*ux+ty*uy > .8):
                    (ahead if x*tx+y*ty > 0 else behind).append((reach, peer['id']))
            if not (ahead and behind) or any(math.hypot(*delta(q, r['anchor'])) < 900. for r in result):
                continue
            result.append(dict(id=b['id'], inferred=True, anchor=q, route=route, travel=b['travel'],
                               ways=b['road_ids'], support=[min(behind)[1], min(ahead)[1]],
                               matched=len(supported), surveyed=len(records)))
    return result


def main():
    sources = [DATA/'fr_scenery_sites.json', DATA/'fr_sos_phones.json.gz']
    bays = json.loads(sources[0].read_bytes())['sites']
    phones = json.loads(gzip.decompress(sources[1].read_bytes()))['phones']
    report = dict(attribution='© OpenStreetMap contributors, https://www.openstreetmap.org/copyright',
                  license='ODbL-1.0', source={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
                  inferred=build(bays, phones))
    (DATA/'fr_sos_bays.json').write_text(json.dumps(report, sort_keys=True, indent=2, ensure_ascii=False)+'\n',
                                         encoding='utf-8')
    print(len(report['inferred']), 'inferred refuge phones')


if __name__ == '__main__':
    main()
