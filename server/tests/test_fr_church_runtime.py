import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np

import buildings
import countrybounds
from frbuildingmaterials import replacement
from frchurchfacades import BUTTRESS_DEPTH_M
import frchurchprofiles
import geodesy
import mapgeom


class FrenchChurchRuntimeTest(unittest.TestCase):
    def setUp(self):
        self.frame = geodesy.EnuFrame(50.71266, 2.16229)
        self.ring = np.array([[0., 0.], [26., 0.], [26., 5.], [29., 5.],
                              [29., 10.], [26., 10.], [26., 15.], [0., 15.]])
        for patcher in (patch.object(buildings.francehouses, 'ON', True),
                        patch('house_regions.profile', return_value='north')):
            patcher.start()
            self.addCleanup(patcher.stop)

    def plan(self, **attrs):
        return buildings.plan(self.ring, {'class': 'church', **attrs}, lat=50.71266, lon=2.16229)

    def test_only_explicit_compatible_christian_footprints_receive_the_model(self):
        for kind in ('church', 'chapel', 'cathedral'):
            with self.subTest(kind=kind):
                self.assertEqual(self.plan(**{'class': kind, 'religion': 'christian'}).fr_church, 'north')
        for attrs in ({'class': 'religious', 'name': 'Saint-Martin Chapel'}, {'class': 'mosque'},
                      {'class': 'synagogue'}, {'religion': 'muslim'}, {'has_parts': True},
                      {'roof_shape': 'dome'}, {'min_height': 2.}, {'portal': True}):
            with self.subTest(attrs=attrs):
                self.assertIsNone(self.plan(**attrs).fr_church)
        with patch.object(buildings.francehouses, 'ON', False):
            self.assertIsNone(self.plan().fr_church)

    def test_undercounted_satellite_height_leaves_room_for_the_church_facade(self):
        inferred = self.plan(height=5., height_src='Microsoft ML Buildings')
        measured = self.plan(height=5., height_src='OpenStreetMap')
        self.assertEqual(inferred.fr_church, 'north')
        self.assertGreaterEqual(inferred.height, 4.5)
        self.assertLess(measured.height, inferred.height)

    def test_existing_footprint_ownership_and_custom_model_suppression(self):
        lat, lon, _ = self.frame.enu_to_geodetic(*np.vstack((self.ring, self.ring[0])).T, 0.)
        shape = (mapgeom.POLYGON, [[np.column_stack((lon, lat))]])
        layer = mapgeom.build('buildings', np.array(['church-1']), [shape])
        layer.attrs['class'] = np.array(['church'])
        layer.attrs['tags'] = np.array(['{"building":"church","religion":"christian"}'])
        flat = lambda lat, lon: np.full_like(lat, 120.)
        box = (-20., -20., 50., 50.)
        items = buildings.tile_buildings(self.frame, *box, [layer, layer], flat)
        (spec, gmin, gmax), = items
        self.assertEqual(spec.fr_church, 'north')
        self.assertIs(buildings.drawn_ring(spec), spec.ring)
        self.assertEqual(buildings.tile_buildings(self.frame, *box, [layer], flat, skip={'church-1'}), [])
        self.assertEqual(buildings._suppress_under_models(items, [(123, 13., 7.5, 25.)], *box[:2]), [])

        near, = buildings.build_parts(items, with_lod=True)
        lite = near[6]
        collision = buildings.collision_mesh(items)
        self.assertGreater(len(near[2]), len(lite[2]))
        self.assertTrue(len(collision[2]))
        for mesh in (near, lite, collision):
            self.assertTrue(np.isfinite(mesh[0]).all())
        self.assertIn("bne_fr_bld_roof_slate_dark", {near[4][int(i)] for i in near[3]})
        # Keep the mapped ring and silhouette when the near tile hands off to the skyline.
        skyline = buildings._sky_simplify(items, copy=True)
        np.testing.assert_array_equal(skyline[0][0].ring, spec.ring)
        far, = buildings._sky_mesh(skyline)
        np.testing.assert_allclose(lite[0][:, 2].max(), far[0][:, 2].max(), atol=.01)

        layer.attrs['tags'][0] = '{"religion":"muslim"}'
        (alternate, _, _), = buildings.tile_buildings(self.frame, *box, [layer], flat)
        self.assertIsNone(alternate.fr_church)


class FrenchChurchGeographicTest(unittest.TestCase):
    def setUp(self):
        fixture = Path(__file__).parent / 'fixtures' / 'regional' / 'country_bands.bin'
        self.ring = np.array([[-16., -8.], [16., -8.], [16., 8.], [-16., 8.]])
        for patcher in (patch.object(buildings.francehouses, 'ON', True),
                        patch.object(countrybounds, 'bundled', return_value=countrybounds.BandIndex(fixture))):
            patcher.start()
            self.addCleanup(patcher.stop)

    def plan(self, lat, lon, altitude, ring=None, **mapped):
        attrs = {'class': 'church', 'height': 11., 'seed_id': 'same-worship-footprint',
                 '_fr_altitude': altitude, **mapped}
        return buildings.plan(self.ring if ring is None else ring, attrs, lat=lat, lon=lon)

    def test_geographic_regions_use_the_mapped_site(self):
        for lat, lon, altitude, region in (
            (50.7126636, 2.1622935, 55., 'north'),
            (48.4885035, -3.9975926, 125., 'brittany'),
            (48.1784458, 7.3107149, 270., 'alsace'),
            (45.8960920, 6.6419215, 970., 'alpine'),
            (44.0, 6.6, 950., 'southern_alps'),
            (43.60, 1.44, 140., 'toulouse'),
            (43.5885288, 5.1681131, 105., 'mediterranean'),
            (43.48, -1.55, 30., 'basque'),
            (47.39, .69, 50., 'loire'),
            (45.772, 3.1, 390., 'auvergne'),
            (41.925, 8.738, 30., 'corsica'),
        ):
            with self.subTest(region=region):
                spec = self.plan(lat, lon, altitude)
                self.assertEqual(spec.fr_church, region)
                np.testing.assert_array_equal(spec.ring, self.ring)
        self.assertIsNone(self.plan(49., 8.20, 150.).fr_church)

    def test_rebasing_preserves_the_regional_church_geometry(self):
        # Simulate the same map footprint in two ENU tile origins.
        shift = np.array([512., -256., 0.])
        location = (48.1784458, 7.3107149, 270.)
        spec = self.plan(*location)
        moved = self.plan(*location, ring=self.ring + shift[:2])
        for lite in (False, True):
            base = buildings.build([(spec, -2., 0.)], lite)
            translate = buildings.build([(moved, -2., 0.)], lite)
            np.testing.assert_allclose(base[0], translate[0] - shift, rtol=0., atol=0.0001)
            for actual, expected in zip(base[2:], translate[2:]):
                np.testing.assert_array_equal(actual, expected)

    def test_distinct_regional_roofs_survive_coarse_mesh_and_collision(self):
        cases = (
            ((50.7126636, 2.1622935, 55.), 'needle', (buildings.BRICK_WALL, buildings.ROOF_SLATE_DARK)),
            ((48.4885035, -3.9975926, 125.), 'belfry', (buildings.STONE_RUBBLE, buildings.ROOF_SLATE_DARK)),
            ((48.1784458, 7.3107149, 270.), 'saddleback', (buildings.STONE, buildings.ROOF_TILES)),
            ((45.8960920, 6.6419215, 970.), 'onion', (buildings.STUCCO, buildings.ROOF_METAL)),
            ((43.60, 1.44, 140.), 'stepped_wall', (buildings.BRICK_WALL, buildings.ROOF_TILES)),
            ((43.5885288, 5.1681131, 105.), 'bell_wall', (buildings.STONE, buildings.ROOF_TILES)),
            ((43.48, -1.55, 30.), 'hip', (buildings.STUCCO, buildings.ROOF_TILES)),
            ((45.772, 3.1, 390.), 'octagon', (buildings.STONE_RUBBLE, buildings.ROOF_SLATE_DARK)),
            ((47.39, .69, 50.), 'lantern', (buildings.STONE, buildings.ROOF_SLATE_DARK)),
        )
        silhouettes = set()
        for point, crown, palette in cases:
            with self.subTest(crown=crown):
                spec = self.plan(*point)
                self.assertEqual(frchurchprofiles.for_region(spec.fr_church).crown, crown)
                items = [(spec, -3.0, 0.)]
                near, = buildings.build_parts(items, with_lod=True)
                lite = near[6]
                collision = buildings.collision_mesh(items)
                self.assertGreater(len(near[2]), len(lite[2]))
                self.assertGreater(len(near[2]), len(collision[2]))
                self.assertGreater(len(collision[2]), 0)
                for mesh, allowance in ((near, BUTTRESS_DEPTH_M+.01), (lite, .36), (collision, .36)):
                    self.assertTrue(np.isfinite(mesh[0]).all())
                    self.assertTrue(np.all(mesh[0][:, :2].min(0) >= self.ring.min(0) - allowance))
                    self.assertTrue(np.all(mesh[0][:, :2].max(0) <= self.ring.max(0) + allowance))
                    self.assertAlmostEqual(mesh[0][:, 2].max(), lite[0][:, 2].max(), places=4)
                    self.assertTrue({replacement(mat) for mat in palette} <= {mesh[4][int(i)] for i in mesh[3]})
                silhouettes.add(tuple(np.unique(lite[0][:, 2].round(3))))
        self.assertEqual(len(silhouettes), len(cases))

    def test_mapped_finishes_override_regional_nave_materials(self):
        spec = self.plan(50.7126636, 2.1622935, 55., facade_material='stone', roof_material='metal')
        self.assertEqual(spec.fr_church, 'north')
        items = [(spec, 0., 0.)]
        for lite in (False, True):
            mesh = buildings.build(items, lite)
            palette = {mesh[4][int(i)] for i in mesh[3]}
            self.assertTrue({"bne_fr_bld_stone", "bne_fr_bld_roof_metal", "bne_fr_bld_roof_slate_dark"} <= palette)
            self.assertNotIn("bne_fr_bld_brick", palette)


if __name__ == '__main__':
    unittest.main()
