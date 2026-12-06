import unittest
from unittest.mock import patch

import numpy as np

import franceroads
import frbuspaint
import geodesy
import mapgeom
import osmtags
import roads
from test_france_roads import french_features
from test_roads import flat, rules


class FrenchBusPaintTest(unittest.TestCase):
    def test_busway_fallback_distinguishes_wide_two_way_and_one_way(self):
        bus = roads.Spec(6., 'paved', True, 'busway', france=True)
        with patch.object(franceroads, 'ON', True):
            self.assertEqual(roads.lane_layout(bus), (6., 2))
            self.assertEqual(roads.lane_layout(bus._replace(urban=False))[1], 2)
            self.assertEqual(roads.lane_layout(bus._replace(width=5.))[1], 1)
            self.assertEqual(roads.lane_layout(bus._replace(oneway=True))[1], 1)
            self.assertEqual(roads.lane_layout(bus._replace(width=9., lanes=3))[1], 3)
            self.assertEqual(frbuspaint.lanes(bus, {}), [(1, 1.5), (-1, 1.5)])
            line = np.array([(0., 0., 0.), (85., 0., 0.)])
            strokes = franceroads.paint(bus, line)
            self.assertEqual({look['kind'] for look, _, _ in strokes}, {'centre', 'edge'})
            self.assertEqual(franceroads.paint(bus, line, {'lane_markings': 'no'}), [])

    def test_fit_tight_central_busway_at_normal_road_entrypoint(self):
        frame = geodesy.EnuFrame(49.02127, 7.80967)
        urban = lambda lat, lon: np.ones(np.shape(lat), bool)
        lines = [[(20, 44), (55, 44), (90, 43), (180, 43)], [(180, 54.7), (20, 54.7)]]

        def features(*, same_name=True, width=None, measured_car=()):
            cars = french_features(lines, ['tertiary'] * 2, widths=measured_car)
            cars.rules['oneway'] = rules([(0, 1), (1, 1)], 'float')
            cars.attrs['name'] = mapgeom.text_column(['Avenue', 'Avenue' if same_name else 'Side Road'])
            bus = french_features([[(20, 50), (180, 50)]], ['busway'])
            transit = osmtags.busway_features([{'id': 100, 'name': 'Avenue', 'coords': bus.lonlat, 'width': width}])
            return mapgeom.concat(cars, transit)

        with patch.object(franceroads, 'ON', True):
            fitted = features()
            left, right, transit = roads.road_specs(fitted, urban_fn=urban)
            self.assertGreater(left.width, 3.1)
            self.assertLess(left.width, 6.)
            self.assertAlmostEqual(right.width, 3.1)
            self.assertGreaterEqual(transit.width, 5.6)
            self.assertLess(transit.width, 6.)
            self.assertFalse(left.parking or right.parking)
            self.assertTrue(roads.has_median(left) and roads.has_median(right))
            self.assertEqual(roads.road_specs(features(same_name=False), urban_fn=urban)[2].width, 7.)
            self.assertEqual(roads.road_specs(features(width='7'), urban_fn=urban)[2].width, 7.)
            measured = roads.road_specs(features(measured_car=[(1, 7.)]), urban_fn=urban)
            self.assertEqual((measured[1].width, measured[2].width), (7., 7.))
            walks = []
            chunks = roads.build_tile(frame, 0, 0, [fitted], flat, urban, country='FR', walks=walks)
        self.assertTrue(any(walk.get('median') for walk in walks))
        self.assertTrue(any(c['m'] == franceroads.PAINT_MATERIAL and 'uvq' in c for c in chunks))

    def test_existing_wide_road_markings_and_paired_medians(self):
        line = np.array([(0., 0., 0.), (85., 0., 0.)])
        for country in ('FR', 'GB', 'US'):
            with self.subTest(country=country), patch.object(franceroads, 'ON', True):
                common = roads.Spec(14., 'paved', True, 'primary', france=country == 'FR')
                self.assertEqual(roads.lane_layout(common)[1], 4)
                looks = [look for look, _, _ in roads.extras(common, line, 0., country=country)]
                self.assertTrue({'centre', 'lane'} <= {look.get('kind') for look in looks})
                expected = {'FR': franceroads.PAINT_MATERIAL, 'GB': 'line_white', 'US': 'line_yellow'}
                self.assertEqual({look['m'] for look in looks if look.get('kind') == 'centre'}, {expected[country]})
                divided = common._replace(width=7., oneway=True, dir=1, median=10., kmh=50.)
                looks = [look for look, _, _ in roads.extras(divided, line, 0., country=country,
                                                           left_hand=country == 'GB')]
                [median] = [look for look in looks if look.get('median')]
                self.assertEqual(median['side'], -1 if country == 'GB' else 1)
                self.assertIn('lane', {look.get('kind') for look in looks})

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
