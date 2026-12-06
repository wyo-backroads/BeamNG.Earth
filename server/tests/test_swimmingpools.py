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
    def test_basin_has_a_lined_floor_and_native_water_volume(self):
        bounds = (-10., -9., 10., 9.)
        outer = rectangle(-7., -3., 7., 3.)
        ground = lambda xy: 14. + .04 * xy[:, 0]
        origin = np.array((1., -1., 12.))
        points, triangles, _uv, mats, mat = pools.mesh([(outer,)], bounds, ground, origin)
        points += origin
        basin = list(pools.basins([(outer,)], ground))
        water, = pools.native_water(basin)
        self.assertLess(water[2], ground(outer).max())
        self.assertAlmostEqual(water[6], pools.DEPTH_M)
        self.assertGreater(water[3] * water[4], 14. * 6. * .8)
        liner = triangles[mat == mats.index(pools.LINER)]
        floor = liner[normals(points, liner)[:, 2] > 0.]
        self.assertGreater(len(floor), 0)
        self.assertTrue(np.allclose(points[floor, 2], water[2] - water[6]))
        for square in (1., 2.):
            n = 32
            grid = np.tile(14. + .04 * (np.arange(n) - n // 2) * square, (n, 1))
            before = grid.copy()
            pools.carve(grid, pools.excavation(basin), 0., 0., square)
            self.assertLess(grid[n // 2, n // 2], points[floor, 2].min())
            self.assertEqual(grid[0, 0], before[0, 0])
        coping = triangles[mat == mats.index(pools.COPING)]
        self.assertGreater(points[coping, 2].max(), water[2] + .12)

    def test_irregular_basin_keeps_island_and_splits_at_shared_tile_edge(self):
        outer = np.array([[-7., -4.], [3., -4.], [5., -2.], [6., 1.], [3., 4.], [-7., 4.]])
        hole = rectangle(-2., -1., 2., 1.)[::-1]
        ground = lambda xy: .01 * xy[:, 1]
        whole = pools.mesh([(outer, hole)], (-8., -5., 8., 5.), ground, (0., 0., 0.))

        def surface(mesh):
            p, tri, uv, mats, mat = mesh
            ptri = tri[(mat == mats.index(pools.LINER)) & (normals(p, tri)[:, 2] > 1.e-8)]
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
        for x, y, _z, w, h, yaw, _depth in pools.native_water(list(pools.basins([(outer, hole)], ground))):
            axis = np.array((np.cos(yaw), np.sin(yaw)))
            corners = rectangle(-w / 2, -h / 2, w / 2, h / 2) @ np.array((axis, [-axis[1], axis[0]])) + [x, y]
            self.assertTrue(polygon.contains_points(outer, corners).all())
            self.assertFalse(polygon.contains_points(hole, corners).any())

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
        self.assertGreaterEqual(points[:, 0].min(), -2.000001)
        walls = tris[(mat == mats.index(pools.LINER)) & (np.abs(normals(points, tris)[:, 2]) < 1.e-8)]
        self.assertGreater(len(walls), 0)
