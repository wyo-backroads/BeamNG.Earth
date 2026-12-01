"""Build the compact expressway supplement from the French sign-index source."""

import argparse
import gzip
import json
from pathlib import Path

import build_sign_tags


def build(main, source):
    ways = [[int(way), tags.get('ref', ''), tags.get('name', '')] for way, _nodes, tags in main
            if tags.get('highway') in ('trunk', 'primary', 'secondary')
            and any(tags.get(key) == 'yes' for key in ('motorroad', 'expressway'))]
    doc = {'format': 1, 'license': 'ODbL 1.0, (c) OpenStreetMap contributors', 'source': source,
           'ways': sorted(ways)}
    return gzip.compress(json.dumps(doc, ensure_ascii=False, separators=(',', ':')).encode('utf-8'), mtime=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pbf', help='France OSM PBF matching the specified sign-index manifest')
    parser.add_argument('manifest', type=Path, help='The French sign-index manifest with source provenance')
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    source = json.loads(args.manifest.read_text(encoding='utf-8'))['source']
    ways, *_ = build_sign_tags.first_pass(args.pbf)
    args.output.write_bytes(build(ways, source))


if __name__ == '__main__':
    main()
