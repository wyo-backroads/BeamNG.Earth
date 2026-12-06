"""The surveyed Bayonne quay hides the grid backing on both supported terrain lattices."""

import unittest

import numpy as np

import heightmap
import quays
import roadmesh


class QuayTest(unittest.TestCase):
    def setUp(self):
        self.frame, xy, heights, _, _, water, _ = quays._bank()
        self.a, self.b = xy[10:12]
        self.normal = water[10]
        self.crest = heights[10]

    def shape(self, points, z):
        lat, lon, _ = self.frame.enu_to_geodetic(*np.asarray(points).T, 0.0)
        return quays.shape(lat, lon, z)

    def test_level_apron_and_local_backing(self):
        offsets = np.array([-12., -1., 2.9, 11.])
        points = (self.b + self.a) / 2.0 + self.normal * offsets[:, None]
        ungraded = np.array([4.0, 4.0, 3.0, -3.0])
        shaped = self.shape(points, ungraded)
        np.testing.assert_allclose(shaped, [4., self.crest, quays._TOE_M, -3.], atol=1.e-6)
        far = np.array([7., 3.])
        self.assertIs(quays.shape([2., 2.], [-1., 0.], far), far)

    def test_no_terrain_protrudes_through_water_side(self):
        for square in (1.0, 2.0):
            with self.subTest(square=square):
                size = int(320 / square)
                axis = (np.arange(size) - size / 2.0) * square
                x, y = np.meshgrid(axis, axis)
                points = np.column_stack((x.ravel(), y.ravel()))
                # Simulate an aliased high bank extending as much as 3 m into the water.
                d = (points - self.a) @ self.normal
                z = np.where(d < 2.0 + np.sin(points[:, 0] * 1.3), 3.0, -1.5)
                shaped = self.shape(points, z).reshape(size, size)
                grid = np.rint((shaped + 8.0) * 128.0).astype(np.uint16)
                edge = self.a + (self.b - self.a) * np.linspace(.18, .82, 40)[:, None]
                just_outside = edge + (quays._FACE_M + .05) * self.normal
                actual = [heightmap.height_at(grid, -8., 512., 0., 0., *p, square) for p in just_outside]
                self.assertLess(max(actual), 0.3)

    def test_mesh_meets_at_adjacent_tile_edges(self):
        x = (self.a[0] + self.b[0]) / 2.0
        west = quays.walls(self.frame, (x - 16., -100., x, 100.))[-1]
        east = quays.walls(self.frame, (x, -100., x + 16., 100.))[0]
        for name in ('base', 'top', 'foot', 'toward', 'thick', 'uv_along'):
            np.testing.assert_allclose(west[name][-1], east[name][0], atol=1.e-7)
        mesh = roadmesh.tunnel([], (0., 0., 0.), [west, east])
        self.assertEqual(set(mesh[4]), {2})
        self.assertTrue(np.isfinite(mesh[0]).all())


if __name__ == '__main__':
    unittest.main()
