"""Write BeamNG 0.39+ templates for the separately installed French Plates pack."""
from pathlib import Path
import argparse
import gzip
import json
from zipfile import ZipFile


PLATES = 'vehicles/common/licenseplates'
OUT = Path(__file__).resolve().parents[1] / 'mod/beamng_earth' / PLATES / 'json'
FONT_PATH = f'{PLATES}/json/bne_fr_platefont.json'
OVERSEAS_INDEX = Path(__file__).resolve().parents[1] / 'server/data/fr_plate_overseas.bin'
OVERSEAS = ('971', '972', '973', '974', '976')
DEPARTMENTS = tuple(f'{n:02}' for n in range(1, 96) if n != 20) + ('2A', '2B') + OVERSEAS


def text_row(text, width, height, size):
    return {
        'type': 'text', 'text': text, 'font': FONT_PATH,
        'fontAtlas': f'{PLATES}/share/user_platefont_d.png',
        'fontNormalAtlas': f'{PLATES}/share/user_platefont_n.png',
        'color': '#080808', 'fontSize': size,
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


def write_font_metrics(path):
    # The pack's original BMFont glyph map uses inline // annotations.
    # Keep all numeric values and sprite coordinates for the separately mounted atlases.
    with ZipFile(path) as pack:
        source = pack.read(f'{PLATES}/share/platefont.json').decode('utf-8-sig')
    font = json.loads('\n'.join(line.partition('//')[0] for line in source.splitlines()))
    target = OUT / Path(FONT_PATH).name
    target.write_text(json.dumps(font, separators=(',', ':')) + '\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--departments-geojson', type=Path, help='Official IGN departments-100m GeoJSON.gz for overseas plates')
    parser.add_argument('--plate-pack', type=Path, help='French Plates ZIP to regenerate the Skia bitmap font character layout')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for department in DEPARTMENTS:
        # The original pack's JBeam points at the legacy JSON with this stem.
        path = OUT / f'user_license_plate_{department}.sktemplate.json'
        path.write_text(json.dumps(template(department), separators=(',', ':')) + '\n', encoding='utf-8')
    if args.plate_pack:
        write_font_metrics(args.plate_pack)
    if args.departments_geojson:
        build_overseas(args.departments_geojson)
