import unittest
from unittest.mock import patch

import numpy as np

import buildings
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
        self.assertIn(buildings.ROOF_SLATE_DARK, {near[4][int(i)] for i in near[3]})
        # Keep the mapped ring and silhouette when the near tile hands off to the skyline.
        skyline = buildings._sky_simplify(items, copy=True)
        np.testing.assert_array_equal(skyline[0][0].ring, spec.ring)
        far, = buildings._sky_mesh(skyline)
        np.testing.assert_allclose(lite[0][:, 2].max(), far[0][:, 2].max(), atol=.01)

        layer.attrs['tags'][0] = '{"religion":"muslim"}'
        (alternate, _, _), = buildings.tile_buildings(self.frame, *box, [layer], flat)
        self.assertIsNone(alternate.fr_church)


if __name__ == '__main__':
    unittest.main()
