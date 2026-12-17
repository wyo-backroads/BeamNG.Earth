"""Export a compact model catalogue from the ministry's full Mérimée MH CSV."""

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
import csv
import gzip
import io
import json
import math
from pathlib import Path
import re
import sys
from zipfile import ZIP_DEFLATED, ZipFile


SOURCE = 'https://www.data.gouv.fr/datasets/immeubles-proteges-au-titre-des-monuments-historiques-2'
NOTICE = 'https://pop.culture.gouv.fr/notice/merimee/'
LICENCE = 'https://www.etalab.gouv.fr/wp-content/uploads/2017/04/ETALAB-Licence-Ouverte-v2.0.pdf'

# Named scenery fitted to the relevant building or component. A notice can
# protect an entire site even when the tester models only one building there.
MODELS = {
    'PA00088714': ('Dôme des Invalides', None),
    'PA00088801': ('Tour Eiffel', None),
    'PA00088804': ('Arc de Triomphe', None),
    'PA00100544': ('Château d’Arques-la-Bataille', None),
    'PA00100545': ('Église Notre-Dame-de-l’Assomption d’Arques-la-Bataille', None),
    'PA00112253': ('Cathédrale Saint-Bénigne', None),
    'PA00112267': ('Église Notre-Dame de Dijon', None),
    'PA00112433': ('Porte Guillaume', None),
    'PA00117199': ('Porte de France, Grenoble', None),
    'PA00117200': ('Porte Saint-Laurent, Grenoble', None),
    'PA00117783': ('Basilique Notre-Dame de Fourvière', (45.762277, 4.822681)),
}

FIELDS = (
    'Mérimée ID', 'Monument', 'Type', 'Commune', 'Department', 'Region',
    'Protection', 'Condition', 'Building period', 'Latitude', 'Longitude',
    'Coordinate source', 'Tester model', 'Official notice',
)


def coordinates(raw):
    try:
        lat, lon = map(float, raw.split(','))
    except ValueError:
        return None
    if math.isfinite(lat) and math.isfinite(lon) and -90 <= lat <= 90 and -180 <= lon <= 180:
        return lat, lon
    return None


def make_row(row):
    ident = row['Reference']
    model, pin = MODELS.get(ident, ('', None))
    geocoded = coordinates(row['coordonnees_au_format_WGS84'])
    if geocoded:
        origin = 'Mérimée'
        lat, lon = geocoded
    elif pin:
        origin = 'Tester model footprint'
        lat, lon = pin
    else:
        origin = lat = lon = ''
    return (ident, row['Titre_editorial_de_la_notice'], row['Denomination_de_l_edifice'],
            row['Commune_forme_editoriale'] or row['Commune_forme_index'],
            row['Departement_format_numerique'], row['Region'], row['Nature_de_la_protection'],
            row['etat_de_conservation'], row['Siecle_de_la_campagne_principale_de_construction'],
            lat, lon, origin, model, NOTICE + ident)


def spreadsheet_text(value):
    # Names in source exports are data even if the spreadsheet interprets
    # their first character as the start of a formula.
    if isinstance(value, str) and value.lstrip().startswith(('=', '+', '-', '@')):
        return "'" + value
    return value


def write_ruins(rows, destination):
    """Export evidence of an open-air ruin. The runtime still needs a matching map outline."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'server'))
    from frcastleruins import catalogue_name

    records = []
    castles = {'château', 'château fort', 'forteresse', 'fort'}
    ruin_words = {'ruine', 'ruines', 'vestige', 'vestiges', 'reste', 'restes'}
    for ref, title, kind, commune, _, _, _, condition, _, lat, lon, coordinate_source, *_ in rows:
        if coordinate_source != 'Mérimée' or not set(kind.lower().split(';')) & castles:
            continue
        title_words = set(catalogue_name(title).split())
        condition_words = set(catalogue_name(condition).split())
        if not condition_words & ruin_words and not ('fragment' in condition_words and title_words & ruin_words):
            continue
        base = catalogue_name(re.sub(r'\([^()]*\)', '', title))
        base = re.sub(r'^(?:ensemble des )?(?:ruines?|vestiges?|restes?) (?:de l ancien |du |des |de la |de l |de )', '', base)
        base = re.sub(r'^ancien ', '', base)
        if not re.match(r'^(?:chateau|forteresse|fort)(?: |$)', base):
            continue
        aliases = {base, re.sub(r'^chateau (?:fort|feodal) ', 'chateau ', base)}
        if base in ('chateau', 'chateau fort', 'chateau feodal', 'forteresse', 'fort'):
            component = 'chateau' if base.startswith('chateau') else base
            place = catalogue_name(commune)
            aliases = {f'{component} {particle} {place}' for particle in ('de', 'd', 'du', 'des')} if place else set()
        records.append((ref, round(lat, 6), round(lon, 6), sorted(aliases)))
    payload = json.dumps(sorted(records), separators=(',', ':'), ensure_ascii=True).encode('ascii')
    destination.write_bytes(gzip.compress(payload, mtime=0))
    return len(records)


def build(source, destination, source_date, ruin_index=None):
    with source.open(encoding='utf-8-sig', newline='') as raw:
        rows = [make_row(row) for row in csv.DictReader(raw, delimiter='|')]
    rows.sort(key=lambda row: (row[5], row[4], row[3], row[1], row[0]))
    if not rows or len({row[0] for row in rows}) != len(rows):
        raise ValueError('Expected one record per Mérimée reference')
    missing_models = set(MODELS) - {row[0] for row in rows}
    # Some newer snapshots merge historical designations. The catalogue keeps
    # the source's row list and reports any matched model references missing.
    count_geocoded = sum(row[11] == 'Mérimée' for row in rows)
    count_modelled = sum(bool(row[12]) for row in rows)
    buffer = io.StringIO(newline='')
    writer = csv.writer(buffer)
    writer.writerow(FIELDS)
    writer.writerows(tuple(map(spreadsheet_text, row)) for row in rows)
    readme = (
        'French landmarks in BeamNG.Earth\n\n'
        f'{len(rows):,} notices from the French Ministry of Culture’s national register\n'
        f'of protected historic buildings and sites, snapshot dated {source_date}.\n'
        f'Mérimée provides coordinates for {count_geocoded:,} of these notices.\n'
        f'The Tester model column lists {count_modelled} confirmed site-specific models or\n'
        'building profiles. A blank model cell indicates an inventory entry.\n'
        'The scope is the protected historic buildings register. It includes both\n'
        'metropolitan and overseas records. Some notices cover complexes, ruins\n'
        'or former protections. Coordinates are reference points and can be absent\n'
        'or imprecise. They are independent of in-game placement.\n\n'
        'Open the UTF-8 CSV in a spreadsheet to filter by region, type, or model.\n'
        f'Source and attribution — Ministère de la Culture, Base Mérimée\n{SOURCE}\n'
        f'Licence Ouverte 2.0\n{LICENCE}\n'
    )
    if missing_models:
        readme += '\nModel references absent from this source snapshot\n' + ', '.join(sorted(missing_models)) + '\n'
    with ZipFile(destination, 'w', ZIP_DEFLATED, compresslevel=8) as archive:
        archive.writestr('French Landmarks.csv', buffer.getvalue().encode('utf-8-sig'))
        archive.writestr('Read me.txt', readme.encode())
    if ruin_index is not None:
        count = write_ruins(rows, ruin_index)
        print(f'{count:,} ruin records with Ministry coordinates')
    return len(rows), count_geocoded, count_modelled


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='Full pipe-delimited Mérimée MH export')
    parser.add_argument('destination', type=Path, help='Destination ZIP file')
    parser.add_argument('--source-date', required=True, help='Published date of the source snapshot')
    parser.add_argument('--ruin-index', type=Path, help='Optional runtime ruin evidence in JSON.GZ format')
    args = parser.parse_args()
    count, geocoded, modelled = build(args.source, args.destination, args.source_date, args.ruin_index)
    print(f'{count:,} notices, {geocoded:,} ministry coordinates, {modelled} named models')


if __name__ == '__main__':
    main()
