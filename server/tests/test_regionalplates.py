import json
import unittest
from pathlib import Path

import regionalplates


class RegionalPlatesTest(unittest.TestCase):
    def test_departments_including_corsica_and_overseas(self):
        points = [48.8566, 2.3522, 45.764, 4.8357, 47.322, 5.041,
                  41.9192, 8.7386, 42.6973, 9.4509,
                  -20.882, 55.45, 14.604, -61.066, 16.241, -61.532, 4.938, -52.326, -12.782, 45.228,
                  51.507, -.128, 46.2, 6.15]
        self.assertEqual(regionalplates.departments(points),
                         ['75', '69', '21', '2A', '2B', '974', '972', '971', '973', '976', False, False])

    def test_bad_points_keep_their_slots(self):
        self.assertEqual(regionalplates.departments(['45', 4, 2, float('nan'), 48.8566, 2.3522]), [False, False, '75'])
        self.assertEqual(regionalplates.departments([45]), [])
        self.assertEqual(regionalplates.departments([45, 4] * (regionalplates.BATCH_MAX + 1)), [])

    def test_all_101_department_templates_bind_both_plate_formats(self):
        path = (Path(__file__).resolve().parents[2] / 'mod/beamng_earth/vehicles/common/licenseplates/beamng_earth_fr')
        codes = set(f'{n:02}' for n in range(1, 96) if n != 20) | {'2a', '2b', '971', '972', '973', '974', '976'}
        self.assertEqual({f.name for f in path.iterdir()}, {f'plate_{code}.sktemplate.json' for code in codes})
        for code in codes:
            template = json.loads((path / f'plate_{code}.sktemplate.json').read_text())
            self.assertEqual(template['version'], 3)
            self.assertEqual(set(template['format']), {'30-15', '52-11'})
            for key, shape in (('30-15', 'us'), ('52-11', 'eu')):
                self.assertTrue(template['format'][key]['background'].endswith(f'/{shape}_plates_bg/plate_{code}_{shape}.png'))
