"""The French toll source indexes public motorists' toll crossings."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest

import frtollsource
import geodesy


_spec = importlib.util.spec_from_file_location(
    'build_fr_toll_source', Path(__file__).resolve().parents[2] / 'tools/build_fr_toll_source.py')
_builder = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_builder)


class FrenchTollSourceTest(unittest.TestCase):
    def test_keeps_actual_public_road_membership_and_payment_tags(self):
        points = [(1, 2., 48., {'payment:coins': 'yes', 'lanes': '2'}),
                  (2, 2., 48., {'access': 'private'}), (3, 2., 48., {}),
                  (4, 2., 48., {}), (5, 2., 46., {}), (6, 2., 48., {}),
                  (7, 2., 48., {'access': 'no', 'motor_vehicle': 'yes'})]
        roads = [(11, (1, 2, 5), {'highway': 'motorway'}), (20, (3,), {'highway': 'primary'}),
                 (14, (4,), {'highway': 'motorway', 'motor_vehicle': 'private'})]
        ramps = [(12, (1,), {'highway': 'motorway_link', 'lanes': '15'})]
        boundary = SimpleNamespace(at=lambda lat, lon: 'FR' if lat == 48. else 'ES')
        self.assertEqual(_builder.crossings(points, roads, ramps, boundary), [
            [1, 2., 48., {'payment:coins': 'yes', 'lanes': '2', 'osm_toll_ways': [11, 12],
                         'osm_toll_lanes': {'12': 15}, 'osm_toll_mainline': True}],
            [3, 2., 48., {'osm_toll_ways': [20]}],
            [6, 2., 48., {'osm_toll_ways': []}],
            [7, 2., 48., {'access': 'no', 'motor_vehicle': 'yes', 'osm_toll_ways': []}],
        ])

    def test_bundled_index_answers_local_queries(self):
        frame = geodesy.EnuFrame(48.4259098, 2.5404430)
        nearby = frtollsource.nodes(frame, (-110., -90., 110., 90.))
        self.assertTrue(frtollsource.version())
        ids = {row[4] for row in nearby}
        self.assertIn('1883772392', ids)
        self.assertEqual(frtollsource.nodes(frame, (-1750., -1750., -1740., -1740.)), [])
