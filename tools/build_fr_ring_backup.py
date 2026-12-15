"""Pack available priority roundabout cells for use during regional outages.

Provide a manifest-backed regional directory and/or one or more zip archives
from build_fr_priority_directions.py in chronological order. Every supplied
cell is processed. A later plan with the same approach ID supersedes an
older one. No junction or region list is embedded in the generator.
"""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import zipfile


def build(regional, archives, target):
    groups = defaultdict(dict)
    sources = []

    def accept(rows):
        for row in rows:
            if row.get('junction') != 'roundabout' or not row.get('way'):
                continue
            x, y = row['at']
            groups[x // 2500000, y // 2500000][row['id']] = row

    if regional:
        manifest = json.loads((regional / 'manifest.json').read_bytes())
        sources.append(dict(build=manifest['built'], **manifest['datasets']['fr_priority']['meta']))
        for path in sorted((regional / 'fr_priority').glob('*.json.gz')):
            accept(json.loads(gzip.decompress(path.read_bytes())))
    for path in archives:
        with zipfile.ZipFile(path) as z:
            index = json.loads(z.read('index.json'))
            sources.append(dict(timestamp=index['timestamp'], routing=index['routing'],
                                sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
            for name in sorted(z.namelist()):
                if name != 'index.json':
                    accept(json.loads(z.read(name)))
    if not groups:
        raise ValueError('No mapped roundabout approaches in inputs')
    meta = dict(format=1, cell=2500000, sources=sources, approaches=sum(map(len, groups.values())),
                licence='© OpenStreetMap contributors via Geofabrik, ODbL 1.0')
    with zipfile.ZipFile(target, 'w') as z:
        z.comment = json.dumps(meta, ensure_ascii=False, sort_keys=True).encode()
        for (x, y), rows in sorted(groups.items()):
            name = zipfile.ZipInfo(f'{x}_{y}.json')
            raw = json.dumps([rows[k] for k in sorted(rows)], separators=(',', ':'), sort_keys=True, ensure_ascii=False)
            z.writestr(name, raw.encode(), zipfile.ZIP_DEFLATED, compresslevel=9)
    print(len(groups), 'cells,', meta['approaches'], 'approaches,', target.stat().st_size, 'bytes')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--regional', type=Path)
    parser.add_argument('--priority', type=Path, action='append', default=[])
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    build(args.regional, args.priority, args.out)
