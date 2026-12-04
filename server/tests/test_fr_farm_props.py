"""French farm equipment uses the existing graded world-prop stream."""

import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import frfarmprops as farm
import geodesy
import mapgeom
import worldprops
from test_worldprops import FakeMD, box, elev, feats


FRAME = geodesy.EnuFrame(50.71, 2.18)


class FarmPropsTest(unittest.TestCase):
    def fixture(self, yard=True, kind='cowshed', blocked=False):
        make = lambda key, rows, shape: feats(key, rows, shape, FRAME)
        land = [('yard', box(110., 110., 56., 43.), {'class': 'farmyard'})] if yard else []
        if blocked:
            land += [('vineyard', box(110., 110., 80., 70.), {'class': 'vineyard'})]
        return {
            'land_use': make('land_use', land, mapgeom.POLYGON),
            'buildings': make('buildings', [('barn', box(109., 110., 16., 7.), {'class': kind})], mapgeom.POLYGON),
            'roads': make('roads', [('entrance', [(83., 50.), (83., 145.)], {'class': 'service'})], mapgeom.LINE),
            'water': make('water', [('pond', box(124., 121., 4., 4.), {'class': 'water'})], mapgeom.POLYGON),
            'infrastructure': make('infrastructure', [('fence', [(112., 83.), (112., 98.)],
                                                        {'class': 'fence'})], mapgeom.LINE),
        }

    def rows(self, layers=None, *, country='FR', ground=elev, tile=(0, 0)):
        cols = layers if layers is not None else self.fixture()
        countries = SimpleNamespace(codes_at=lambda points: [country] * len(points), at=lambda lat, lon: country)
        with patch('franceroads.ON', True), patch('countrybounds.bundled', return_value=countries):
            rows, skip = worldprops.tile_props(FRAME, *tile, FakeMD(cols), ground)
        return [r for r in rows if r[0].startswith('fr_farm_')], skip

    def test_active_yard_stages_equipment_near_mapped_dairy_building(self):
        rows, skip = self.rows()
        self.assertEqual([r[0] for r in rows], [farm.TRACTOR.group, farm.TRAILER.group, farm.BALES.group, farm.CHURNS.group])
        self.assertEqual(rows, self.rows()[0])
        self.assertEqual([], self.rows(tile=(1, 0))[0])
        self.assertIn('barn', skip)
        for row in rows:
            model = next(m for m in farm.MODELS if m.group == row[0])
            x, y = row[1:3]
            self.assertGreaterEqual(x - model.radius, 83.)
            self.assertLessEqual(x + model.radius, 137.99)
            self.assertGreaterEqual(y - model.radius, 88.50)
            self.assertLessEqual(y + model.radius, 131.50)
            self.assertAlmostEqual(row[3], 4.98, delta=.02)
            self.assertEqual(row[5:7], [1., model.height])
            self.assertTrue(abs(y - 110.) > 3.5 + model.radius or abs(x - 109.) > 8. + model.radius)
            self.assertGreater(abs(x - 83.), model.radius + 3.)

    def test_slope_country_and_crop_exclusion(self):
        def steep(lat, lon):
            return 10. + (lat - FRAME.lat0) * 300000.

        self.assertFalse(self.rows(country='BE')[0])
        self.assertFalse(self.rows(ground=steep)[0])
        self.assertFalse(self.rows(self.fixture(blocked=True))[0])

    def test_farm_building_needs_local_road_access_and_open_ground(self):
        layers = self.fixture(yard=False, kind='barn')
        self.assertEqual([r[0] for r in self.rows(layers)[0]], [farm.BALES.group, farm.WOOD.group])
        layers['roads'] = None
        self.assertFalse(self.rows(layers)[0])

    def test_agricultural_outbuilding_requires_fields_and_local_access(self):
        layers = self.fixture(yard=False)
        layers['buildings'] = feats('buildings', [('shelter', box(109., 110., 17., 7.),
                                                  {'class': '', 'subtype': 'agricultural'})], mapgeom.POLYGON, FRAME)
        self.assertEqual(self.rows(layers)[0], [])
        field = [('field', box(161., 110., 48., 105.), {'class': 'farmland'})]
        layers['land_use'] = feats('land_use', field, mapgeom.POLYGON, FRAME)
        rows, _ = self.rows(layers)
        self.assertEqual([r[0] for r in rows], [farm.BALES.group, farm.WOOD.group, farm.TRACTOR.group, farm.TRAILER.group])
        self.assertEqual(rows, self.rows(layers)[0])
        self.assertTrue(all(row[1] + next(m.radius for m in farm.MODELS if m.group == row[0]) < 137. for row in rows))

        roads = layers['roads']
        layers['roads'] = None
        self.assertEqual(self.rows(layers)[0], [])
        layers['roads'] = roads
        layers['buildings'] = feats('buildings', [('farmhouse', box(109., 110., 17., 7.),
                                                  {'class': 'farm', 'subtype': 'agricultural'})], mapgeom.POLYGON, FRAME)
        self.assertEqual(self.rows(layers)[0], [])

    def test_neighboring_barns_share_one_group_and_keep_dairy_details(self):
        layers = self.fixture(yard=False)
        layers['buildings'] = feats('buildings', [('a-barn', box(112., 91., 18., 8.), {'class': 'barn'}),
                                                  ('b-dairy', box(109., 110., 16., 7.), {'class': 'cowshed'})],
                                    mapgeom.POLYGON, FRAME)
        layers['land_use'] = feats('land_use', [('field', box(161., 110., 48., 105.), {'class': 'meadow'})],
                                   mapgeom.POLYGON, FRAME)
        rows, _ = self.rows(layers)
        self.assertEqual([r[0] for r in rows], [farm.BALES.group, farm.CHURNS.group, farm.TRACTOR.group, farm.TRAILER.group])

    def test_crop_polygon_stays_clear_even_inside_a_mapped_yard(self):
        layers = self.fixture()
        layers['land_use'] = feats('land_use', [('yard', box(110., 110., 56., 43.), {'class': 'farmyard'}),
                                                ('crop', box(110., 110., 57., 44.), {'class': 'farmland'})],
                                   mapgeom.POLYGON, FRAME)
        self.assertEqual(self.rows(layers)[0], [])

    def test_ordinary_fields_and_abandoned_farm_skip_extra_layers(self):
        tags = json.dumps({'disused': 'yes'})
        land = feats('land_use', [('farmland', box(110., 110., 44., 30.), {'class': 'farmland'}),
                                 ('closed-yard', box(166., 110., 44., 30.),
                                  {'class': 'farmyard', 'tags': tags})], mapgeom.POLYGON, FRAME)
        with patch('franceroads.ON', True), patch('countrybounds.bundled') as country:
            def needless(name):
                self.fail(f'requested optional {name} for an inactive location')

            self.assertEqual([], farm.tile_rows(FRAME, (0, 0, 256, 256), [(land, None)], [], needless, elev, []))
            country.assert_not_called()

    def test_clipped_mapcell_pieces_use_the_same_original_site_owner(self):
        lat, lon, _ = FRAME.enu_to_geodetic(238., 110., 0.)
        attrs = {'class': 'farmyard', 'cx': lon, 'cy': lat}
        west = feats('land_use', [('yard', box(238., 110., 32., 36.), attrs)], mapgeom.POLYGON, FRAME)
        east = feats('land_use', [('yard', box(274., 110., 32., 36.), attrs)], mapgeom.POLYGON, FRAME)
        for layer in (west, east):
            layer.clipped = np.array([True])
        countries = SimpleNamespace(codes_at=lambda points: ['FR'] * len(points))
        world = [(west, None), (east, None)]
        with patch('franceroads.ON', True), patch('countrybounds.bundled', return_value=countries):
            ws = farm.tile_rows(FRAME, (0, 0, 256, 256), [(west, None)], [],
                                lambda name: world if name == 'land_use' else [], elev, [])
            es = farm.tile_rows(FRAME, (256, 0, 512, 256), [(east, None)], [],
                                lambda name: self.fail(f'requested {name} on adjacent tile'), elev, [])
        self.assertTrue(ws)
        self.assertEqual(es, [])

    def test_farm_errors_keep_existing_world_props(self):
        md = FakeMD(self.fixture())
        with patch('frfarmprops.tile_rows', side_effect=OSError('offline')), self.assertLogs('earthd.worldprops'):
            rows, skip = worldprops.tile_props(FRAME, 0, 0, md, elev)
        self.assertTrue(any(r[0] == 'barn' for r in rows))
        self.assertIn('barn', skip)


if __name__ == '__main__':
    unittest.main()
