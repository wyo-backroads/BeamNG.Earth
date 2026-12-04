"""Write BeamNG 0.39+ templates for the separately installed French Plates pack."""
from pathlib import Path
import argparse
import gzip
import json


PLATES = 'vehicles/common/licenseplates'
OUT = Path(__file__).resolve().parents[1] / 'mod/beamng_earth' / PLATES / 'beamng_earth_fr'
OVERSEAS_INDEX = Path(__file__).resolve().parents[1] / 'server/data/fr_plate_overseas.bin'
OVERSEAS = ('971', '972', '973', '974', '976')
DEPARTMENTS = tuple(f'{n:02}' for n in range(1, 96) if n != 20) + ('2A', '2B') + OVERSEAS


def text_row(text, width, height, size):
    return {
        'type': 'text', 'text': text, 'font': 'plate', 'color': '#080808', 'fontSize': size,
        'fit': 'shrink', 'style': {'width': width, 'height': height},
    }


def plate_format(department, shape, size, children, **splits):
    return {
        'size': size,
        'background': f'{PLATES}/{shape}_plates_bg/plate_{department}_{shape}.png',
        'normal': f'{PLATES}/{shape}_plates_bg/plate_{shape}_n.png',
        'emboss': 2,
        'root': {'style': {'justifyContent': 'center', 'alignItems': 'center'}, 'children': children},
        **splits,
    }


def template(department):
    code = department.lower()
    return {
        'name': f'BeamNG.Earth France {department}', 'version': 3, 'type': 'licenseplate',
        'vars': {'plate': {'type': 'string', 'default': '{b}{c}-{d}{d}{d}-{c}{c}',
                           'charsets': {'b': 'ABCDEFGH', 'c': 'ABCDEFGHJKLMNPQRSTVWXYZ', 'd': '0123456789'},
                           'minLength': 0, 'maxLength': 9}},
        'format': {
            '52-11': plate_format(code, 'eu', [1024, 196], [text_row('{plate}', 770, 152, 130)]),
            '30-15': plate_format(code, 'us', [740, 370],
                                   [text_row('{line1}', 430, 165, 133), text_row('{line2}', 585, 165, 133)],
                                   limit=3, limit2=6),
        },
    }


def build_overseas(path):
    from build_regional_data import band_file

    with gzip.open(path, 'rt', encoding='utf-8') as source:
        features = json.load(source)['features']
    parts = []
    for feature in features:
        code = feature['properties']['code']
        if code in OVERSEAS:
            geometry = feature['geometry']
            polygons = [geometry['coordinates']] if geometry['type'] == 'Polygon' else geometry['coordinates']
            parts.extend((code, rings) for rings in polygons)
    if {code for code, _ in parts} != set(OVERSEAS):
        raise ValueError('Missing overseas departments in the IGN source')
    OVERSEAS_INDEX.write_bytes(band_file(parts, OVERSEAS))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--departments-geojson', type=Path, help='Official IGN departments-100m GeoJSON.gz for overseas plates')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for department in DEPARTMENTS:
        path = OUT / f'plate_{department.lower()}.sktemplate.json'
        path.write_text(json.dumps(template(department), separators=(',', ':')) + '\n', encoding='utf-8')
    if args.departments_geojson:
        build_overseas(args.departments_geojson)
