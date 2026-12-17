"""Keep a short surveyed approach for each already indexed French service exit."""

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
import hashlib
import json
from pathlib import Path

import numpy as np

# The service-area builder exposes the common compact exit decoder and sets
# the server module path for its own command-line use.
from build_fr_service_areas import ROOT, signs
import exitsigns
import frservices
import furniture
import geodesy


def approach_tail(frame, path):
    line = exitsigns._xy(frame, path)
    length = furniture._arclen(line)[-1]
    if length < 49.:
        return None
    point, _ = furniture._at(line, length - np.arange(48., -1., -12.))
    lat, lon, _ = frame.enu_to_geodetic(*point.T, 0.)
    return np.column_stack((lon, lat)).round(7).tolist()


def build(service_file, signs_dir, output):
    service = service_file.read_bytes()
    doc = json.loads(service)
    if doc['format'] != 1:
        raise ValueError('Unsupported French service area catalogue')
    by_id = {row['ramp_id']: row for row in doc['sites'] if 'fallback' not in row}
    manifest = json.loads((signs_dir / 'manifest.json').read_bytes())
    if manifest['overlay'] != 'france':
        raise ValueError('Expected the directed national French sign overlay')
    tails, ambiguous = {}, set()
    for obj in signs(signs_dir):
        extra = obj['exit']
        ramp = extra['ramp_id']
        row = by_id.get(ramp)
        if row is None or ramp in ambiguous or not set(extra['main_ids']).intersection(row['main_ids']):
            continue
        lon, lat = row['junction']
        frame = geodesy.EnuFrame(lat, lon)
        approach = extra['approach']
        if not frservices._matches(frame, extra, row) or approach[-1] != row['junction']:
            continue
        tail = approach_tail(frame, approach)
        if tail is None:
            continue
        if ramp in tails and tails[ramp] != tail:
            tails.pop(ramp)
            ambiguous.add(ramp)
        else:
            tails[ramp] = tail
    payload = {'format': 1, 'license': manifest['license'], 'source': manifest['source'],
               'service_sha256': hashlib.sha256(service).hexdigest()[:16], 'approaches': tails}
    raw = json.dumps(payload, separators=(',', ':'), sort_keys=True).encode()
    output.write_bytes(gzip.compress(raw, compresslevel=9, mtime=0))
    print(f'{len(tails):,} directed approach tails, {output.stat().st_size:,} bytes')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--services', type=Path, default=frservices.DATA)
    parser.add_argument('--signs', type=Path, default=ROOT / 'server' / 'data' / 'fr_signs')
    parser.add_argument('--out', type=Path, default=frservices.APPROACH_DATA)
    args = parser.parse_args()
    build(args.services, args.signs, args.out)
