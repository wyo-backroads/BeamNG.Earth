"""Compile non-operational and unresolved French toll evidence from local OSM data.

Inputs are saved QLever OSM planet SPARQL JSON results (s, tag, kind, wkt)
and current OSM API elements, with names and identifiers only as attribution.
Current public records are supplied separately by the two operational indices.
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
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'server'))

import countrybounds
import frtollsource


def records(bindings, elements, bounds, active):
    output = {}
    for row in bindings:
        uri = row['s']['value']
        obj = uri.split('.org/')[-1]
        if obj not in elements or obj in active:
            continue
        rec = elements[obj]
        tags = rec.get('tags', {})
        k = row['tag']['value'].split('Key:')[-1]
        kind = row['kind']['value']
        if tags.get(k) != kind:
            continue
        xy = re.search(r'(-?[0-9]+[.][0-9]+) (-?[0-9]+[.][0-9]+)', row['wkt']['value'])
        if not xy:
            continue
        lon, lat = map(float, xy.groups())
        if bounds.at(lat, lon) != 'FR':
            continue
        state = frtollsource.status(tags)
        if state == 'active':
            # Outside the verified operational inventory. A mapped structure
            # alone cannot prove opening, local payment obligations or service.
            state = 'unknown'
        evidence = {'status': state, 'source_key': k, 'source_value': kind,
                    'version': rec['version'], 'updated': rec['timestamp'][:10]}
        for field in ('name', 'operator', 'payment:none'):
            if value := tags.get(field) or tags.get('disused:' + field):
                evidence[field] = value
        output[obj] = [obj, round(lon, 7), round(lat, 7), evidence]
    return [output[k] for k in sorted(output)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--query', nargs='+', type=Path, required=True)
    parser.add_argument('--osm', nargs='+', type=Path, required=True)
    parser.add_argument('--country-bands', type=Path, required=True)
    parser.add_argument('--source', required=True)
    parser.add_argument('--out', type=Path, default=frtollsource.HISTORY)
    args = parser.parse_args()
    rows = (r for p in args.query for r in json.loads(p.read_bytes())['results']['bindings'])
    elements = {f"{row['type']}/{row['id']}": row for p in args.osm
                for row in json.loads(p.read_bytes())['elements']}
    active = {f'node/{row[0]}' for p in (frtollsource.DATA, frtollsource.GANTRIES)
              for row in json.loads(gzip.decompress(p.read_bytes()))['crossings']}
    history = records(rows, elements, countrybounds.BandIndex(str(args.country_bands)), active)
    index = dict(format=1, source=args.source, license='ODbL-1.0 (OpenStreetMap contributors)', crossings=history)
    raw = json.dumps(index, ensure_ascii=False, separators=(',', ':'), sort_keys=True).encode('utf-8')
    args.out.write_bytes(gzip.compress(raw, compresslevel=9, mtime=0))
    print(f'{len(history)} historical or unresolved toll records')


if __name__ == '__main__':
    main()
