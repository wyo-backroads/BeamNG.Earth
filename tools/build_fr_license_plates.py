"""Write BeamNG 0.39+ templates for the separately installed French Plates pack."""
from pathlib import Path
import argparse
import gzip
import hashlib
from io import BytesIO
import json
from tempfile import TemporaryDirectory
from zipfile import ZipFile


PLATES = 'vehicles/common/licenseplates'
OUT = Path(__file__).resolve().parents[1] / 'mod/beamng_earth' / PLATES / 'json'
GLYPHS_DIR = Path(PLATES) / 'beamng_earth_fr' / 'glyphs'
STAMP = '_stamp.json'
SOURCE_LAYOUT = f'{PLATES}/share/platefont.json'
SOURCE_ATLAS = f'{PLATES}/share/user_platefont_d.png'
GLYPH_CODES = frozenset(map(ord, ' -0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ'))
OVERSEAS_INDEX = Path(__file__).resolve().parents[1] / 'server/data/fr_plate_overseas.bin'
OVERSEAS = ('971', '972', '973', '974', '976')
DEPARTMENTS = tuple(f'{n:02}' for n in range(1, 96) if n != 20) + ('2A', '2B') + OVERSEAS
DESIGNS = DEPARTMENTS + ('co', 'ww')


def plate_format(code, shape, size):
    normal = f'plate_{shape}_n_alt.png' if code == 'co' else f'plate_{shape}_n.png'
    return {
        'size': size,
        'background': f'{PLATES}/{shape}_plates_bg/plate_{code}_{shape}.png',
        'normal': f'{PLATES}/{shape}_plates_bg/{normal}',
        'emboss': 2,
        'root': {'children': [
            {'name': f'glyph{i}', 'type': 'image', 'src': '', 'style': {'position': 'absolute'}}
            for i in range(1, 10)
        ]},
    }


def template(design):
    code = design.lower()
    pattern = 'WW-{d}{d}{d}-{c}{c}' if code == 'ww' else '{b}{c}-{d}{d}{d}-{c}{c}'
    return {
        'name': f'BeamNG.Earth France {design.upper()}', 'version': 3, 'type': 'licenseplate',
        'logic': 'ge.extensions.beamngEarth.frplatefont',
        'vars': {'plate': {'type': 'string', 'default': pattern,
                           'charsets': {'b': 'ABCDEFGH', 'c': 'ABCDEFGHJKLMNPQRSTVWXYZ', 'd': '0123456789'},
                           'minLength': 0, 'maxLength': 9}},
        'format': {
            '52-11': plate_format(code, 'eu', [1024, 196]),
            '30-15': plate_format(code, 'us', [740, 370]),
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


def install_glyphs(pack_path, mod_root):
    """Generate Skia image-node glyphs locally from the separately installed plate pack."""
    from PIL import Image

    pack_path = Path(pack_path)
    if pack_path.is_dir():
        layout = (pack_path / SOURCE_LAYOUT).read_bytes()
        diffuse = (pack_path / SOURCE_ATLAS).read_bytes()
    else:
        with ZipFile(pack_path) as pack:
            layout = pack.read(SOURCE_LAYOUT)
            diffuse = pack.read(SOURCE_ATLAS)
    output = Path(mod_root) / GLYPHS_DIR
    marker = output / STAMP
    # The file version also covers the output naming and tint calculation.
    stamp = {'version': 2, 'layout': hashlib.sha256(layout).hexdigest(),
             'atlas': hashlib.sha256(diffuse).hexdigest()}
    colours = {'': 8, '-light': 248}
    try:
        if (json.loads(marker.read_text(encoding='utf-8')) == stamp
                and all((output / f'{code}{suffix}.png').is_file() for code in GLYPH_CODES for suffix in colours)):
            return False
    except (OSError, ValueError):
        pass

    # Legacy packs use comments and string-valued numbers in their BMFont layout.
    font = json.loads('\n'.join(line.partition('//')[0] for line in layout.decode('utf-8-sig').splitlines()))
    glyphs = [{key: int(g[key]) for key in ('id', 'x', 'y', 'width', 'height', 'xoffset', 'yoffset', 'xadvance')}
              for g in font['chars']['char']]
    if {g['id'] for g in glyphs} != GLYPH_CODES or len(glyphs) != len(GLYPH_CODES):
        raise ValueError('The French plate pack font has an unexpected character set')
    if (int(font['common']['lineHeight']), int(font['common']['base'])) != (112, 93):
        raise ValueError('The French plate pack font has unexpected line metrics')
    with Image.open(BytesIO(diffuse)) as image:
        atlas = image.convert('RGBA')
    if atlas.size != (int(font['common']['scaleW']), int(font['common']['scaleH'])):
        raise ValueError('The French plate pack font does not match its atlas size')

    tint_tables = {suffix: [(value * shade + 127) // 255 for value in range(256)]
                   for suffix, shade in colours.items()}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.glyphs-', dir=output.parent) as temporary:
        stage = Path(temporary)
        for glyph in glyphs:
            code, x, y, w, h, ox, oy, advance = (glyph[k] for k in ('id', 'x', 'y', 'width', 'height',
                                                                  'xoffset', 'yoffset', 'xadvance'))
            expected_width = {32: 36, 45: 22}.get(code, 58)
            expected_advance = 28 if code in (32, 45) else 58
            if (w, h, ox, oy, advance) != (expected_width, 89, 0, 0, expected_advance):
                raise ValueError(f'The French plate pack font has unexpected metrics for {chr(code)!r}')
            if x < 0 or y < 0 or x + w > atlas.width or y + h > atlas.height:
                raise ValueError('A French plate glyph falls outside its atlas')
            r, g, b, alpha = atlas.crop((x, y, x + w, y + h)).split()
            for suffix, lut in tint_tables.items():
                # The legacy renderer multiplied a solid tint by the source glyph,
                # then used the glyph again as the destination-in alpha mask.
                tint = Image.new('RGB', alpha.size, (colours[suffix],) * 3)
                painted = Image.composite(Image.merge('RGB', (r.point(lut), g.point(lut), b.point(lut))), tint, alpha)
                painted.putalpha(alpha)
                painted.save(stage / f'{code}{suffix}.png')
        output.mkdir(exist_ok=True)
        for image in stage.iterdir():
            image.replace(output / image.name)
        (stage / STAMP).write_text(json.dumps(stamp) + '\n', encoding='utf-8')
        (stage / STAMP).replace(marker)
    return True


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--departments-geojson', type=Path, help='Official IGN departments-100m GeoJSON.gz for overseas plates')
    parser.add_argument('--plate-pack', type=Path, help='Installed original French Plates ZIP')
    parser.add_argument('--mod-root', type=Path, help='Installed BeamNG.Earth mod root for generated glyphs')
    parser.add_argument('--install-glyphs', action='store_true', help='Generate the local glyph images and exit')
    args = parser.parse_args()
    if args.install_glyphs:
        if args.plate_pack is None or args.mod_root is None:
            parser.error('--install-glyphs requires --plate-pack and --mod-root')
        if install_glyphs(args.plate_pack, args.mod_root):
            print('Prepared the original French plate lettering for Skia.')
        raise SystemExit(0)
    OUT.mkdir(parents=True, exist_ok=True)
    for design in DESIGNS:
        # The original pack's JBeam points at the legacy JSON with this stem.
        path = OUT / f'user_license_plate_{design}.sktemplate.json'
        path.write_text(json.dumps(template(design), separators=(',', ':')) + '\n', encoding='utf-8')
    if args.departments_geojson:
        build_overseas(args.departments_geojson)
