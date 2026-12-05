import csv
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

import build_fr_speed_survey
import frspeedsurvey
import geodesy
import mapgeom
import signroads


FRAME = geodesy.EnuFrame(46.14, 5.61)
BOX = (-128., -128., 128., 128.)
NATIVE = np.zeros((0, 12))


class FrenchSpeedSurveyTest(unittest.TestCase):
    def test_compiler_rejects_qualified_restrictions_and_rounded_collisions(self):
        output = StringIO()
        csv.writer(output).writerows([
            ['code', 'coords'],
            ['"B14"=>"110", "M9z"=>"Rappel"', '46.1400, 5.6100'],
            ['"B14"=>"110", "M9Z"=>"rappel"', '46.1400, 5.6100'],
            ['"B14"=>"70", "M4m"=>NULL', '46.1400, 5.6101'],
            ['"B14"=>"80", "M1"=>"150 m"', '46.1400, 5.6102'],
            ['"B14"=>"80"', '46.1400, 5.6103'],
            ['"B14"=>"90"', '46.1400, 5.6103'],
            ['"B14"=>"90"', '46.1400, 5.6104'],
        ])
        with TemporaryDirectory() as path:
            file = Path(path) / 'survey.zip'
            with ZipFile(file, 'w') as archive:
                archive.writestr('sign_extract_ARA_2025-11.csv', output.getvalue())
            got = build_fr_speed_survey.rows(file, '2025-11')
        self.assertEqual(got.tolist(), [(461400, 56100, -110), (461400, 56104, 90)])

    def test_placement_requires_unambiguous_current_direction_and_speed(self):
        lat, lon, _ = FRAME.enu_to_geodetic(np.array([-200., 200.]), np.zeros(2), 0.)
        roads = mapgeom.build('roads', np.array(['road']), [(mapgeom.LINE, [[np.c_[lon, lat]]])])
        speed = roads.rules['max_speed_kmh'] = mapgeom.RuleTable(np.array([0], np.int32), np.array([110.]),
                                                                np.array([0.], np.float32), np.array([1.], np.float32))
        native = NATIVE.copy()
        road = signroads.Spec(14., 'motorway', True, 1)
        geometry = np.array([[-200., 0., 0.], [200., 0., 0.]])
        pave = ('osm:w1:road', road, geometry, 14.)
        context = SimpleNamespace(pavements=lambda *_: signroads.Pavements([pave]))
        data = np.asarray([(461399, 56100, -110), (461399, 56101, 110)], dtype=frspeedsurvey.ROW)

        def place(box=BOX, signs=native):
            return frspeedsurvey.placements(FRAME, box, context, lambda lat, lon: np.zeros_like(lat),
                                            (), roads, signs, (), data)

        with patch('euguardrails.country_at', return_value='FR'):
            sign, = place()
            self.assertEqual((sign['kind'], sign['kmh']), ('rappel', 110))
            self.assertLess(sign['centre'][1], -7)
            self.assertEqual(place((-128., 0., 128., 128.)), [])
            speed.value[0] = 90
            self.assertEqual(place(), [])
            speed.value[0] = 110
            existing = np.zeros((1, 12))
            existing[0, [2, 4, 6, 9]] = (1., 90., 45., 0.)
            self.assertEqual(place(signs=existing), [])
            opposite = ('osm:w2:other', road._replace(dir=-1), geometry - [0., 15., 0.], 14.)
            with patch.object(context, 'pavements', return_value=signroads.Pavements([pave, opposite])):
                self.assertEqual(place(), [])
            twoway = ('osm:w1:road', road._replace(oneway=False, dir=0), geometry, 14.)
            with patch.object(context, 'pavements', return_value=signroads.Pavements([twoway])):
                self.assertEqual(place(), [])


if __name__ == '__main__':
    unittest.main()
