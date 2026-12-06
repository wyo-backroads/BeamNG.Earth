"""Match RRN motorway reference points to the Ministry's APRR management sections."""

import argparse
from collections import defaultdict
import csv
import gzip
import json
import math
from pathlib import Path
import re

from pyproj import Transformer


CATALOGUE = Path(__file__).resolve().parents[1] / 'server/data/fr_motorway_markers.json.gz'
OPERATOR_SOURCE = 'https://www.data.gouv.fr/datasets/gestionnaires-du-reseau-routier-national'


def csv_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        yield from csv.DictReader(stream, delimiter=';')


def operator_stations(operators, reference_points):
    sections = defaultdict(list)
    for row in csv_rows(operators):
        route = row['route']
        if re.fullmatch(r'A\d{4}', route):
            first, last = sorted((int(row['cumulD']), int(row['cumulF'])))
            sections[route].append((first, last, row['cote'], row['Gestionnaire']))

    stations = defaultdict(list)
    for row in csv_rows(reference_points):
        route = row['Route']
        if route not in sections:
            continue
        offset = int(row['Abs cumulée'])
        # Leave a buffer at concession changes. The new sign is set slightly
        # away from the published road reference point.
        owners = {owner for first, last, side, owner in sections[route]
                  if first <= offset + 25 and last >= offset - 25 and side in ('I', row['Coté'])}
        if owners:
            x, y = (float(row[k].replace(',', '.')) for k in ('X', 'Y'))
            stations[f'A {int(route[1:])}', int(row['PR'])].append((x, y, owners))
    return stations


def aprr_rows(rows, stations):
    project = Transformer.from_crs('EPSG:4326', 'EPSG:2154', always_xy=True)
    xs, ys = project.transform([row[0] * 1e-7 for row in rows], [row[1] * 1e-7 for row in rows])
    for index, ((_, _, route, pr), x, y) in enumerate(zip(rows, xs, ys)):
        owners = set().union(*(names for sx, sy, names in stations.get((route, pr), ())
                               if math.hypot(x - sx, y - sy) <= 30.))
        if owners == {'APRR'}:
            yield index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--operators', type=Path, required=True, help='Gestionnaires_RRN_2026 CSV')
    parser.add_argument('--reference-points', type=Path, required=True, help='Bornes_RRN_2026 CSV')
    parser.add_argument('--catalogue', type=Path, default=CATALOGUE)
    args = parser.parse_args()

    doc = json.loads(gzip.decompress(args.catalogue.read_bytes()))
    stations = operator_stations(args.operators, args.reference_points)
    aprr = list(aprr_rows(doc['rows'], stations))
    if not aprr:
        raise ValueError('No APRR stations matched the motorway catalogue')
    doc.update(aprr=aprr, operator_source=OPERATOR_SOURCE,
               operator_attribution='Ministère de la Transition écologique, Gestionnaires_RRN_2026')
    args.catalogue.write_bytes(gzip.compress(json.dumps(doc, separators=(',', ':')).encode(), mtime=0))


if __name__ == '__main__':
    main()
