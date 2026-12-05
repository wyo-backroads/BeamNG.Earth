"""Compile the official SNCF Réseau public road level-crossing inventory."""
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
import argparse
import csv
import gzip
import hashlib
import io
import json
import re


DATASET = 'liste-des-passages-a-niveau'
PAGE = f'https://www.data.gouv.fr/datasets/{DATASET}/'
CATALOGUE = f'https://ressources.data.sncf.com/api/explore/v2.1/catalog/datasets/{DATASET}'
EXPORT = CATALOGUE + '/exports/csv?use_labels=true'
LICENSE = 'ODbL-1.0'
BY_CLASS = {'CLASSE 17': 'sal2', 'CLASSE 18': 'sal2', 'CLASSE 19': 'sal4',
            'CLASSE 20': 'ungated', 'CLASSE 21': 'flash'}
FIELDS = ('ID_IF', 'Mnémo type IF', 'X (WGS84)', 'Y (WGS84)')
DESTINATION = Path(__file__).resolve().parents[1] / 'server' / 'data' / 'fr_sncf_crossings.json.gz'


def _timestamp(value):
    if not isinstance(value, str) or datetime.fromisoformat(value).tzinfo is None:
        raise ValueError('SNCF catalogue snapshot timestamps require a timezone')
    return value


def compile_snapshot(raw, metadata):
    """Keep one documented protection and location per public road crossing."""
    metas = metadata.get('metas') if isinstance(metadata, dict) else None
    catalogue = metas.get('default') if isinstance(metas, dict) else None
    if (not isinstance(catalogue, dict) or metadata.get('dataset_id') != DATASET
            or catalogue.get('publisher') != 'SNCF Réseau'
            or catalogue.get('license') != 'Open Database License (ODbL)'):
        raise ValueError('Expected the SNCF Réseau catalogue metadata and ODbL licence')
    modified = _timestamp(catalogue.get('modified'))
    processed = _timestamp(catalogue.get('data_processed'))
    expected = catalogue.get('records_count')
    if type(expected) is not int or expected <= 0:
        raise ValueError('SNCF catalogue metadata requires a record count')
    csv_rows = csv.DictReader(io.StringIO(raw.decode('utf-8-sig'), newline=''), delimiter=';')
    if not set(FIELDS).issubset(csv_rows.fieldnames or ()):
        raise ValueError('Expected the SNCF semicolon-separated CSV with French column labels')

    by_id = defaultdict(set)
    counts = Counter()
    for row in csv_rows:
        counts['source_rows'] += 1
        protection = BY_CLASS.get(row[FIELDS[1]])
        if protection is None:
            counts['unsupported_class'] += 1
            continue
        identifier = (row[FIELDS[0]] or '').strip()
        try:
            lon, lat = (float(row[key]) for key in FIELDS[2:])
        except (TypeError, ValueError):
            counts['invalid'] += 1
            continue
        if (not re.fullmatch(r'[1-9][0-9]{0,14}', identifier)
                or not (-6. <= lon <= 10.5 and 41. <= lat <= 52.)):
            counts['invalid'] += 1
            continue
        choices = by_id[int(identifier)]
        point = (round(lon, 6) + 0., round(lat, 6), protection)
        if point in choices:
            counts['duplicates'] += 1
        choices.add(point)
    if counts['source_rows'] != expected:
        raise ValueError(f'SNCF CSV has {counts["source_rows"]} rows but the catalogue describes {expected}')

    by_point = defaultdict(list)
    for identifier, points in sorted(by_id.items()):
        if len(points) != 1:
            counts['ambiguous_ids'] += 1
            continue
        lon, lat, protection = next(iter(points))
        by_point[lon, lat].append((identifier, protection))
    crossings = []
    for (lon, lat), choices in by_point.items():
        if len({protection for _, protection in choices}) != 1:
            counts['conflicting_points'] += 1
            continue
        counts['duplicates'] += len(choices) - 1
        identifier, protection = choices[0]
        crossings.append([identifier, lon, lat, protection])
    if not crossings:
        raise ValueError('No supported public road crossings in the SNCF snapshot')
    counts['by_protection'] = dict(sorted(Counter(row[3] for row in crossings).items()))
    return dict(format=1, source=dict(publisher='SNCF Réseau', dataset=PAGE, url=EXPORT, license=LICENSE,
                                      modified=modified, data_processed=processed,
                                      csv_sha256=hashlib.sha256(raw).hexdigest()),
                counts=dict(sorted(counts.items())), crossings=sorted(crossings))


def pack(snapshot):
    return gzip.compress(json.dumps(snapshot, ensure_ascii=False, separators=(',', ':')).encode('utf-8'), mtime=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', type=Path, help=f'Saved export from {EXPORT}')
    parser.add_argument('catalogue', type=Path, help=f'Saved JSON metadata from {CATALOGUE}')
    parser.add_argument('--out', type=Path, default=DESTINATION)
    args = parser.parse_args()
    snapshot = compile_snapshot(args.csv.read_bytes(), json.loads(args.catalogue.read_text(encoding='utf-8')))
    args.out.write_bytes(pack(snapshot))
    print(f'{len(snapshot["crossings"]):,} SNCF Réseau crossings: {snapshot["counts"]}')


if __name__ == '__main__':
    main()
