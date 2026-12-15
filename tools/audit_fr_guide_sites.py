"""Select nationwide sign opportunities from source approaches, never emitted signs.

Usage from checkout: .venv/bin/python tools/audit_fr_guide_sites.py input/qa/known_cases.csv OUT
The release's decision, parking and priority catalogues are OSM-derived. See CREDITS.md.
"""
from pathlib import Path
from collections import defaultdict, Counter
import csv
import json
import gzip
import hashlib
import math
import sys
import zipfile

from fr_cliff_sample import DEPARTMENTS, REGIONS, house_regions

HELD = {'BRE', 'GES', 'PAC', 'BFC', 'HDF'}
SEED = 'FR-V4-ULT-a9cf19c5'
DATA = Path(__file__).resolve().parents[1] / 'server' / 'data'


def opportunities():
    with zipfile.ZipFile(DATA/'fr_decisions.zip') as archive:
        for file in archive.namelist():
            for r in json.loads(archive.read(file)):
                lon, lat = r['approach'][-1]
                if len(r['branches']) < 2:
                    continue
                kind = ('ramp' if r['spans'][-1]['link'] else
                        'fork' if len(r['branches']) > 2 else
                        'exit' if r['ref'].startswith('A') else 'other')
                yield kind, str(r['id']), lat, lon
    with gzip.open(DATA/'fr_road_controls.json.gz') as f:
        for lon, lat, code, key, *args in json.load(f)['controls']:
            if code == 'priority':
                yield 'priority', key, lat/1.e7, lon/1.e7
    with gzip.open(DATA/'fr_parking_approaches.json.gz') as f:
        for lon, lat, _, _, key, *_ in json.load(f)['approaches']:
            yield 'parking', str(key), lat/1.e7, lon/1.e7


def distance(a, b):
    return math.hypot((a[1]-b[1])*111.32*math.cos(math.radians(.5*(a[0]+b[0]))),
                      (a[0]-b[0])*111.32)


def sample(exclude):
    dept = {d: k for k, v in DEPARTMENTS.items() for d in v.split()}
    groups = defaultdict(list)
    inventory = Counter()
    for kind, key, lat, lon in opportunities():
        region = dept.get(house_regions.department(lat, lon))
        if not region or min((distance((lat,lon), p) for p in exclude), default=100) < 10:
            inventory['excluded:' + kind] += 1
            continue
        rank = hashlib.sha256(f"{SEED}/{kind}/{key}/{lat}/{lon}".encode()).hexdigest()
        inventory[region + ':' + kind] += 1
        groups[region, kind].append((rank, key, lat, lon))
    points = []
    for reg in sorted(REGIONS):
        for kind, n in [('exit', 4), ('fork', 1), ('ramp', 2), ('other', 1), ('parking', 2), ('priority', 5)]:
            for rank, key, lat, lon in sorted(groups[reg, kind]):
                if any(distance(p, (lat, lon)) < 4.0 for p in points):
                    continue
                points.append((lat, lon))
                yield dict(id='S'+rank[:8], source=kind, source_key=key, region=REGIONS[reg],
                           split='held' if reg in HELD else 'dev', lat=lat, lon=lon), inventory
                n -= 1
                if not n:
                    break


def main(exclusions, out):
    with open(exclusions, encoding='utf-8-sig') as f:
        exclude = [(float(r['latitude']), float(r['longitude'])) for r in csv.DictReader(f) if r['latitude']]
    root = Path(out)
    root.mkdir(parents=True, exist_ok=True)
    records, inventory = zip(*sample(exclude))
    with (root/'selection.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    (root/'inventory.json').write_text(json.dumps(dict(seed=SEED, counts=inventory[0],
        exclusions=exclude, selected=Counter(r['source']+':'+r['split'] for r in records)), indent=2, sort_keys=True))


if __name__ == '__main__':
    main(*sys.argv[1:])
