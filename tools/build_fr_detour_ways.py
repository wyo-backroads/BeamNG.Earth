"""Build a compact lookup of signed S references from trusted first/second-pass files.

The passes are from tools/build_sign_tags.py for the same Geofabrik snapshot
as the specified France sign overlay manifest. The cached first pass covers
mainlines and ramps, so this lookup supplements the local catalogue rather than
claiming all detour networks were surveyed.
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
import hashlib
from itertools import chain
import json
from pathlib import Path
import pickle
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'server'))
sys.path.insert(0, str(ROOT / 'tools'))

from build_sign_tags import Places
import countrybounds
import exitsigns
import frdetourways
import frsubstitution


def records(ways, places, borders):
    for way, nodes, tags in ways:
        if not len(nodes) or tags.get('oneway') in ('reversible', 'alternating') or tags.get('oneway:conditional'):
            continue
        sense = exitsigns._direction(tags)
        for direction in (sense,) if sense else (1, -1):
            suffix = ':forward' if direction > 0 else ':backward'
            directed = tags if sense else {k: v for k, v in tags.items() if k.endswith(suffix)}
            refs = frsubstitution.source_refs(directed, direction)
            if not refs:
                continue
            point = places.point(nodes[0 if direction > 0 else -1])
            if point is not None and borders.at(point[1], point[0]) == 'FR':
                yield (int(way), direction, refs)


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def build(ways_path, nodes_path, border_path, manifest_path, out):
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    source = manifest['source']
    if manifest['overlay'] != 'france' or source['country_bands_sha256'] != sha256(border_path):
        raise ValueError('France sign source and country outlines must match')
    with ways_path.open('rb') as stream:
        mains, links, *_ = pickle.load(stream)
    with nodes_path.open('rb') as stream:
        places = Places(*pickle.load(stream))
    borders = countrybounds.BandIndex(border_path)
    rows = sorted(records(chain(mains, links), places, borders))
    doc = dict(format=1, source=source, license=manifest['license'], sign_overlay=manifest['built'],
               first_pass_sha256=sha256(ways_path), second_pass_sha256=sha256(nodes_path),
               coverage='Mapped trunk and motorway approaches and motorway, trunk and primary links', ways=rows)
    out.write_text(json.dumps(doc, ensure_ascii=False, separators=(',', ':')) + '\n', encoding='utf-8')
    return len(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ways', type=Path, required=True, help='Trusted sign-shard first-pass pickle')
    parser.add_argument('--nodes', type=Path, required=True, help='Trusted coordinate second-pass pickle')
    parser.add_argument('--country-bands', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--out', type=Path, default=frdetourways.DATA)
    args = parser.parse_args()
    count = build(args.ways, args.nodes, args.country_bands, args.manifest, args.out)
    print(f'{count} explicit directed detour legends')
