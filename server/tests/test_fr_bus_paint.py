import unittest
from unittest.mock import patch

import numpy as np

import franceroads
import frbuspaint
import geodesy
import roads
from test_france_roads import french_features
from test_roads import flat, rules


class FrenchBusPaintTest(unittest.TestCase):
    def test_bus_only_word_uses_driving_direction(self):
        spec = roads.Spec(7., 'paved', True, 'secondary', oneway=True, dir=-1, lanes=2)
        [(sense, centre)] = frbuspaint.lanes(spec, {'bus:lanes': 'yes|designated'})
        self.assertEqual(sense, -1)
        self.assertAlmostEqual(centre, roads.lane_layout(spec)[0] / 4)
        self.assertEqual(frbuspaint.lanes(spec, {'bus:lanes': 'yes|yes'}), [])

    def test_tile_paints_reserved_lane_and_keeps_junction_clear(self):
        frame = geodesy.EnuFrame(49.02127, 7.80967)

        def build(crossing):
            lines = [[(20, 50), (140, 50)]] + ([[(80, 20), (80, 95)]] if crossing else [])
            feats = french_features(lines, ['secondary'] * len(lines), widths=[(0, 7.)])
            feats.attrs['osm_bus_lanes'] = np.asarray(['yes|designated'] + [''] * crossing)
            feats.attrs['osm_lanes'] = np.asarray(['2'] + [''] * crossing)
            feats.rules['oneway'] = rules([(0, 1)], 'float')
            with patch.object(franceroads, 'ON', True):
                chunks = roads.build_tile(frame, 0, 0, [feats], flat, lambda lat, lon: np.ones(np.shape(lat), bool),
                                          country='FR')
            return [c['poly'] for c in chunks if c['m'] == franceroads.PAINT_MATERIAL and 'uvq' in c]

        paint = np.concatenate(build(False))
        self.assertGreater(paint[:, 1].min(), 46.5)
        self.assertLess(paint[:, 1].max(), 50.)
        self.assertEqual(build(True), [])


if __name__ == '__main__':
    unittest.main()
