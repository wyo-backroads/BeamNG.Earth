"""Only mapped outdoor swimming basins are sent to the road skin."""

import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

import blockworker
import geodesy
import mapgeom
import plazas
import swimmingpoolsource
from test_sportssource import feature, rectangle


class SwimmingPoolSourceTest(unittest.TestCase):
    def test_pool_tags_deduplicate_and_leave_indoor_facilities_out(self):
        box = (-30., -30., 30., 30.)
        frame = geodesy.EnuFrame(0., 0.)
        outline = [[rectangle(-.00004, -.00003, .00004, .00003)]]
        pool = feature('water', mapgeom.POLYGON, outline, {'access': 'private'}, cls='swimming_pool')
        duplicate = feature('infrastructure', mapgeom.POLYGON, outline, {'leisure': 'swimming_pool'}, cls='other')
        other = [feature('water', mapgeom.POLYGON, outline, tags, cls=cls) for tags, cls in (
            ({'sport': 'swimming'}, 'pond'), ({'indoor': 'yes'}, 'swimming_pool'),
            ({'location': 'rooftop'}, 'swimming_pool'), ({'layer': '-1'}, 'swimming_pool'),
            ({'covered': 'yes'}, 'swimming_pool'))]
        elevated = feature('water', mapgeom.POLYGON, outline, {}, cls='swimming_pool')
        elevated.attrs['level'] = np.array([1.])
        other.append(elevated)
        self.assertEqual([swimmingpoolsource.indices(item) for item in (pool, duplicate, *other)],
                         [(0,), (0,), (), (), (), (), (), ()])
        part, = swimmingpoolsource.parts(frame, box, [pool, duplicate, *other])
        self.assertAlmostEqual(np.ptp(part[0][:, 0]), 8.9, places=1)

    def test_pool_uses_the_same_unsplit_shape_for_neighbouring_tiles(self):
        frame = geodesy.EnuFrame(0., 0.)
        parts = [[rectangle(-.00004, -.00003, .00004, .00003)]]
        fragments = [mapgeom.clip_polygon_parts(parts, clip)[0]
                     for clip in ((-1., -1., 0., 1.), (0., -1., 1., 1.))]
        water = [feature('water', mapgeom.POLYGON, side, {}, cls='swimming_pool', clipped=True)
                 for side in fragments]
        west, east = (-20., -20., 0., 20.), (0., -20., 20., 20.)
        self.assertFalse(swimmingpoolsource.parts(frame, west, water[:1]))
        a, = swimmingpoolsource.parts(frame, west, water)
        b, = swimmingpoolsource.parts(frame, east, water[::-1])
        np.testing.assert_array_equal(a[0], b[0])
        self.assertGreater(np.ptp(a[0][:, 0]), 8.8)

    def test_runtime_excavates_water_layer_pool_and_places_its_liner_in_the_skin(self):
        frame = geodesy.EnuFrame(0., 0.)
        box = (-20., -20., 20., 20.)
        outline = [[rectangle(-.00004, -.00003, .00004, .00003)]]
        feat = feature('water', mapgeom.POLYGON, outline, {}, cls='swimming_pool')
        backend = SimpleNamespace(cell=lambda key, layers, kind='demand': SimpleNamespace(layers={'water': feat}))
        parts = blockworker._swimming_pool_parts(backend, frame, box)
        self.assertEqual(len(parts), 1)
        skin = blockworker._swimming_pool_mesh(parts, frame, frame, box, lambda la, lo: np.zeros_like(la),
                                              (*box[:2], 0.), 1./32.)
        self.assertIn('bne_pool_liner', skin[3])
        level = lambda la, lo: np.zeros_like(la)
        info, post = blockworker._pool_terrain(backend, frame, 0., 0., 40, level, 1./32.)
        self.assertEqual(len(info['poolWater']), 1)
        self.assertLess(post(np.zeros((40, 40)), {})[20, 20], -1.6)

    def test_a_pool_draw_failure_preserves_the_road_skin(self):
        frame = geodesy.EnuFrame(0., 0.)
        box = (-20., -20., 20., 20.)
        road = object()
        with mock.patch('swimmingpools.mesh', side_effect=ValueError('damaged pool outline')):
            got = blockworker._swimming_pool_mesh(((rectangle(-4., -3., 4., 3.),),), frame, frame, box,
                                                 lambda la, lo: np.zeros_like(la), (*box[:2], 0.), 1./32.)
        self.assertIs(plazas.merge(road, got), road)


if __name__ == '__main__':
    unittest.main()
