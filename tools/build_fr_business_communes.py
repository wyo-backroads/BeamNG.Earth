"""Build the offline commune lookup for French storefront scenery."""

import argparse
import gzip
import json
from pathlib import Path
import unicodedata

from build_regional_data import band_file


OUTPUT = Path(__file__).resolve().parents[1] / 'server' / 'data'
DEPARTMENTS = {f'{i:02d}' for i in range(1, 96) if i != 20} | {'2A', '2B'}
BANDS_PER_DEGREE = 8


def read_communes(path):
    with gzip.open(path, 'rt', encoding='utf-8') as source:
        collection = json.load(source)
    names = {}
    parts = []
    for feature in sorted(collection['features'], key=lambda row: row['properties']['code']):
        properties = feature['properties']
        # Paris, Lyon and Marseille have their municipal polygons in the same
        # layer as the overlapping arrondissements. Retain the municipalities.
        if properties['departement'] not in DEPARTMENTS or properties.get('commune'):
            continue
        code = properties['code']
        name = unicodedata.normalize('NFC', properties['nom'])
        if code in names or len(code) != 5 or not code.isascii() or not name:
            raise ValueError(f'Invalid or repeated commune code {code!r}')
        geometry = feature['geometry']
        if geometry['type'] == 'Polygon':
            polygons = [geometry['coordinates']]
        elif geometry['type'] == 'MultiPolygon':
            polygons = geometry['coordinates']
        else:
            raise ValueError(f'Unsupported commune geometry for {code}: {geometry["type"]}')
        if not polygons or any(not polygon for polygon in polygons):
            raise ValueError(f'Empty commune geometry for {code}')
        names[code] = name
        parts.extend((code, polygon) for polygon in polygons)
    if not 30_000 < len(names) < 65_535:
        raise ValueError(f'Unexpected metropolitan commune count: {len(names)}')
    return names, parts


def build(source, output):
    names, parts = read_communes(source)
    # The source polygons already use a shared 100 m simplification. Avoid
    # independent simplification of the neighbouring rings at a shared edge.
    bands = band_file(parts, list(names), bpd=BANDS_PER_DEGREE, tol=0.)
    output.mkdir(parents=True, exist_ok=True)
    (output / 'fr_business_communes.bin').write_bytes(bands)
    serialized = json.dumps(names, ensure_ascii=False, separators=(',', ':'))
    (output / 'fr_business_communes.json').write_text(serialized+'\n', encoding='utf-8')
    print(f'{len(names)} communes, {len(parts)} polygon parts, {len(bands):,} bytes in the spatial index')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='Etalab communes-100m.geojson.gz')
    parser.add_argument('--out', type=Path, default=OUTPUT)
    args = parser.parse_args()
    build(args.source, args.out)
