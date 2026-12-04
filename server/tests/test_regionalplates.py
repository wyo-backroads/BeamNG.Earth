import json
import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from PIL import Image
from tools import build_fr_license_plates as templates

import regionalplates


class RegionalPlatesTest(unittest.TestCase):
    def test_departments_including_corsica_and_overseas(self):
        points = [48.8566, 2.3522, 45.764, 4.8357, 47.322, 5.041, 46.23264824, 6.52950406,
                  41.9192, 8.7386, 42.6973, 9.4509,
                  -20.882, 55.45, 14.604, -61.066, 16.241, -61.532, 4.938, -52.326, -12.782, 45.228,
                  51.507, -.128, 46.2, 6.15]
        self.assertEqual(regionalplates.departments(points),
                         ['75', '69', '21', '74', '2A', '2B', '974', '972', '971', '973', '976', False, False])

    def test_bad_points_keep_their_slots(self):
        self.assertEqual(regionalplates.departments(['45', 4, 2, float('nan'), 48.8566, 2.3522]), [False, False, '75'])
        self.assertEqual(regionalplates.departments([45]), [])
        self.assertEqual(regionalplates.departments([45, 4] * (regionalplates.BATCH_MAX + 1)), [])

    def test_all_pack_templates_bind_both_plate_formats(self):
        base = 'vehicles/common/licenseplates'
        path = Path(__file__).resolve().parents[2] / 'mod/beamng_earth' / base / 'json'
        codes = set(f'{n:02}' for n in range(1, 96) if n != 20) | {
            '2A', '2B', '971', '972', '973', '974', '976', 'co', 'ww'}
        self.assertEqual({f.name for f in path.glob('user_license_plate_*.sktemplate.json')},
                         {f'user_license_plate_{code}.sktemplate.json' for code in codes})
        for code in codes:
            template = json.loads((path / f'user_license_plate_{code}.sktemplate.json').read_text())
            self.assertEqual(template['version'], 3)
            self.assertEqual(template['logic'], 'ge.extensions.beamngEarth.frplatefont')
            self.assertEqual(template, templates.template(code))
            self.assertEqual(set(template['format']), {'30-15', '52-11'})
            for key, shape in (('30-15', 'us'), ('52-11', 'eu')):
                layout = template['format'][key]
                self.assertTrue(layout['background'].endswith(f'/{shape}_plates_bg/plate_{code.lower()}_{shape}.png'))
                self.assertEqual([node['name'] for node in layout['root']['children']],
                                 [f'glyph{i}' for i in range(1, 10)])
                self.assertTrue(all(node['type'] == 'image' for node in layout['root']['children']))

    def test_earth_default_is_independent_of_french_plate_artwork(self):
        path = (Path(__file__).resolve().parents[2] / 'mod/beamng_earth/vehicles/common/licenseplates'
                / 'beamng_earth/licensePlate-default.sktemplate.json')
        template = json.loads(path.read_text(encoding='utf-8'))
        self.assertEqual((template['version'], template['type']), (3, 'licenseplate'))
        self.assertEqual(set(template['format']), {'30-15', '52-11'})
        self.assertNotIn('logic', template)
        for format_key, plate_format in template['format'].items():
            width, height = map(int, format_key.split('-'))
            self.assertAlmostEqual(plate_format['size'][0] / plate_format['size'][1], width / height)
            self.assertTrue(plate_format['background'].startswith('#'))
            self.assertEqual([(node['type'], node['font'], node['text']) for node in plate_format['root']['children']],
                             [('text', 'plate', '{plate}')])

    def test_installed_glyphs_keep_atlas_alpha_and_tone_and_are_reused(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            pack_path = root / 'original_plates.zip'
            atlas = Image.new('RGBA', (58, 89), (255, 200, 25, 128))
            atlas.putpixel((0, 0), (1, 2, 3, 0))
            buffer = BytesIO()
            atlas.save(buffer, format='PNG')
            glyphs = [{'id': str(code), 'x': '0', 'y': '0',
                       'width': str({32: 36, 45: 22}.get(code, 58)), 'height': '89',
                       'xoffset': '0', 'yoffset': '0', 'xadvance': '28' if code in (32, 45) else '58'}
                      for code in templates.GLYPH_CODES]
            layout = {'common': {'lineHeight': '112', 'base': '93', 'scaleW': '58', 'scaleH': '89'},
                      'chars': {'char': glyphs}}
            with ZipFile(pack_path, 'w') as pack:
                pack.writestr(templates.SOURCE_LAYOUT, '// Pack comment\n' + json.dumps(layout))
                pack.writestr(templates.SOURCE_ATLAS, buffer.getvalue())
            self.assertTrue(templates.install_glyphs(pack_path, root))
            folder = root / templates.GLYPHS_DIR
            with Image.open(folder / '65.png') as glyph, Image.open(folder / '65-light.png') as collector:
                self.assertEqual(glyph.size, (58, 89))
                self.assertEqual(glyph.getpixel((0, 0))[3], 0)
                self.assertEqual(glyph.getpixel((1, 1)), (8, 7, 4, 128))
                self.assertEqual(collector.getpixel((1, 1)), (248, 221, 136, 128))
            self.assertFalse(templates.install_glyphs(pack_path, root))
            (folder / '65.png').unlink()
            self.assertTrue(templates.install_glyphs(pack_path, root))
