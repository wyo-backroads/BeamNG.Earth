"""Pack the inland regional borders shared by two French regions."""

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
from collections import defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATASET = 'https://www.data.gouv.fr/datasets/contours-administratifs'
SOURCE = 'https://etalab-datasets.geo.data.gouv.fr/contours-administratifs/2026/geojson/regions-5m.geojson.gz'
SOURCE_SHA256 = '84acbadd742107a8f2906c806bffafb9259d454ad8a3877a48b529d76ee29ee6'
REGIONS = frozenset(('01', '02', '03', '04', '06', '11', '24', '27', '28', '32', '44',
                    '52', '53', '75', '76', '84', '93', '94'))
DEGREES_TO_METRES = 111_195.
SIMPLIFY_M = 5.


def region_edges(features):
    """Only retain exactly matching edges with a French region on either side."""
    pending = {}
    shared = defaultdict(list)
    for feature in sorted(features, key=lambda row: row['properties']['code']):
        code = feature['properties']['code']
        geometry = feature['geometry']
        polygons = geometry['coordinates']
        if geometry['type'] == 'Polygon':
            polygons = [polygons]
        for polygon in polygons:
            for index, outline in enumerate(polygon):
                ring = [tuple(point) for point in outline]
                # Normalize winding so the region lies to the left of both
                # its outside and hole boundaries.
                area = sum(x * yy - y * xx for (x, y), (xx, yy) in zip(ring, ring[1:]))
                if (area > 0.) != (index == 0):
                    ring.reverse()
                for a, b in zip(ring, ring[1:]):
                    if a == b:
                        continue
                    key = (a, b) if a < b else (b, a)
                    previous = pending.get(key)
                    if previous is None:
                        pending[key] = code, a
                    elif previous[0] != code:
                        other, start = previous
                        if start != b:
                            raise ValueError(f'Regions {other} and {code} lie on the same side of {key}')
                        shared[other, code].append((b, a))
    return shared


def traces(edges):
    """Walk directed chains, keeping endpoints and intersections intact."""
    outgoing = defaultdict(list)
    incoming = defaultdict(int)
    for a, b in edges:
        outgoing[a].append(b)
        incoming[b] += 1
    for choices in outgoing.values():
        choices.sort()
    remaining = set(edges)

    def follow(start, end):
        path = [start, end]
        remaining.remove((start, end))
        while incoming[end] == len(outgoing[end]) == 1:
            nxt, = outgoing[end]
            if (end, nxt) not in remaining:
                break
            remaining.remove((end, nxt))
            path.append(nxt)
            end = nxt
        return path

    for start in sorted(outgoing):
        if incoming[start] == len(outgoing[start]) == 1:
            continue
        for end in outgoing[start]:
            if (start, end) in remaining:
                yield follow(start, end)
    # A completely closed boundary has no graph endpoint.
    for start, end in sorted(remaining):
        if (start, end) in remaining:
            yield follow(start, end)


def simplify(chain):
    """Keep each chain within five metres of its simplification in local XY."""
    points = np.asarray(chain)
    scale = DEGREES_TO_METRES * np.array((math.cos(math.radians(float(points[:, 1].mean()))), 1.))
    xy = (points - points[0]) * scale
    selected = np.zeros(len(points), dtype=bool)
    selected[[0, -1]] = True
    todo = [(0, len(points) - 1)]
    while todo:
        start, end = todo.pop()
        if end - start <= 1:
            continue
        offsets = xy[start + 1:end] - xy[start]
        axis = xy[end] - xy[start]
        if (length_squared := float(np.dot(axis, axis))) > 0.:
            parameter = np.clip(np.sum(offsets * axis, axis=1) / length_squared, 0., 1.)
            offsets -= parameter[:, None] * axis
        distances = np.sum(offsets * offsets, axis=1)
        farthest = int(np.argmax(distances))
        if distances[farthest] > SIMPLIFY_M ** 2:
            at = start + 1 + farthest
            selected[at] = True
            todo.extend(((start, at), (at, end)))
    result = np.round(points[selected], decimals=6).tolist()
    return [p for i, p in enumerate(result) if i == 0 or p != result[i - 1]]


def encode(points):
    """Store microdegree coordinates as an initial position and signed increments."""
    integers = np.rint(np.asarray(points) * 1_000_000).astype(np.int64)
    return np.diff(integers, axis=0, prepend=np.zeros((1, 2), dtype=np.int64)).tolist()


def build(source, output):
    with source.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    if digest != SOURCE_SHA256:
        raise ValueError(f'Unexpected SHA-256 for the pinned 2026 source: {digest}')
    with gzip.open(source, 'rt', encoding='utf-8') as stream:
        features = [feature for feature in json.load(stream)['features']
                    if feature['properties']['code'] in REGIONS]
    regions = {f['properties']['code']: f['properties']['nom'] for f in features}
    if set(regions) != REGIONS:
        raise ValueError('The source lacks one or more French administrative regions')
    borders = [
        [left, right, encode(points)]
        for (left, right), edges in sorted(region_edges(features).items())
        for chain in traces(edges)
        if len(points := simplify(chain)) > 1
    ]
    data = {
        'format': 1,
        'encoding': 'delta-e6',
        'source': {
            'dataset': DATASET, 'url': SOURCE, 'sha256': digest, 'published': '2026-05-04',
            'attribution': 'Etalab / data.gouv.fr, IGN ADMIN EXPRESS',
            'license': 'ODbL 1.0', 'simplify_m': SIMPLIFY_M,
        },
        'regions': regions,
        'borders': borders,
    }
    payload = json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode('utf-8')
    with output.open('wb') as raw, gzip.GzipFile(filename='', fileobj=raw, mode='wb', mtime=0) as stream:
        stream.write(payload)
    print(f'{len(regions)} regions, {len(borders)} border traces, {output.stat().st_size:,} bytes')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--output', type=Path, default=ROOT / 'server/data/fr_region_borders.json.gz')
    args = parser.parse_args()
    build(args.source, args.output)
