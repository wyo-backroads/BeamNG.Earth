"""A pool has level water, a continuous coping, and the footprint of its mapped basin."""

import unittest

import numpy as np

import polygon
import swimmingpools as pools


def rectangle(x0, y0, x1, y1):
    return np.array(((x0, y0), (x1, y0), (x1, y1), (x0, y1)), np.float64)


def normals(points, triangles):
    u, v = np.diff(points[triangles], axis=1).transpose(1, 0, 2)
    return np.cross(u, v)


class SwimmingPoolsTest(unittest.TestCase):
    def test_basin_has_flat_water_and_tight_coping_on_a_gentle_grade(self):
        bounds = (-10., -9., 10., 9.)
        outer = rectangle(-7., -3., 7., 3.)
        ground = lambda xy: 14. + .04 * xy[:, 0]
        origin = np.array((1., -1., 12.))
        points, triangles, _uv, mats, mat = pools.mesh([(outer,)], bounds, ground, origin)
        points += origin
        water = triangles[mat == mats.index(pools.WATER)]
        self.assertGreater(len(water), 0)
        self.assertGreater(points[water, 2].min(), ground(outer).max())
        self.assertAlmostEqual(np.ptp(points[water, 2]), 0.)
        self.assertTrue((points[water, 0].max() < 7.) and (points[water, 1].max() < 3.))
        coping = triangles[mat == mats.index(pools.COPING)]
        top = normals(points, coping)[:, 2]
        water_area = normals(points, water)[:, 2].sum() / 2.
        self.assertAlmostEqual(top.sum() / 2. + water_area, 14. * 6.)
        self.assertGreater(points[coping, 2].max(), points[water, 2].max() + .12)
        self.assertLess(points[coping, 2].min(), ground(outer).min())
        self.assertIn(pools.LINER, mats)

    def test_irregular_basin_keeps_island_and_splits_at_shared_tile_edge(self):
        outer = np.array([[-7., -4.], [3., -4.], [5., -2.], [6., 1.], [3., 4.], [-7., 4.]])
        hole = rectangle(-2., -1., 2., 1.)[::-1]
        ground = lambda xy: .01 * xy[:, 1]
        whole = pools.mesh([(outer, hole)], (-8., -5., 8., 5.), ground, (0., 0., 0.))

        def surface(mesh):
            p, tri, uv, mats, mat = mesh
            ptri = tri[mat == mats.index(pools.WATER)]
            xyz, uv = p[ptri], uv[ptri]
            self.assertFalse(polygon.contains_points(hole, xyz.mean(1)[:, :2]).any())
            return xyz, uv, normals(p, ptri)[:, 2].sum()

        east = surface(pools.mesh([(outer, hole)], (0., -5., 8., 5.), ground, (0., 0., 0.)))
        west = surface(pools.mesh([(outer, hole)], (-8., -5., 0., 5.), ground, (0., 0., 0.)))
        self.assertAlmostEqual(east[2] + west[2], surface(whole)[2])
        self.assertGreaterEqual(east[0][:, :, 0].min(), 0.)
        self.assertLessEqual(west[0][:, :, 0].max(), 0.)
        a, b = [np.c_[p.reshape(-1, 3), uv.reshape(-1, 2)][p[:, :, 0].reshape(-1) == 0.]
                for p, uv, _ in (east, west)]
        self.assertTrue(np.allclose(np.unique(a.round(6), axis=0), np.unique(b.round(6), axis=0)))

    def test_extreme_terrain_or_blocked_source_footprint_is_skipped(self):
        outer = rectangle(-5., -2., 5., 2.)
        bounds = (-6., -3., 6., 3.)
        self.assertIsNone(pools.mesh([(outer,)], bounds, lambda xy: .4 * xy[:, 0], (0., 0., 0.)))
        building = rectangle(-1., -1., 1., 1.)
        self.assertIsNone(pools.mesh([(outer,)], bounds, lambda xy: np.zeros(len(xy)), (0., 0., 0.),
                                     blocked=[building]))

    def test_skew_quad_crops_water_and_vertical_walls_together(self):
        outer = rectangle(-5., -4., 5., 4.)
        quad = np.array(((-2., -6.), (7., -5.), (5., 5.), (0., 4.)))
        mesh = pools.mesh([(outer,)], (-2., -6., 7., 5.), lambda xy: np.zeros(len(xy)), (0., 0., 0.), quad=quad)
        points, tris, _uv, mats, mat = mesh
        # The pool's west edge is now a clip, still with its full walls where the actual rings cross the quad.
        self.assertEqual(points[:, 0].min(), -1.6)
        walls = tris[mat == mats.index(pools.LINER)]
        self.assertTrue(np.allclose(normals(points, walls)[:, 2], 0.))
        self.assertGreater(len(walls), 0)
