import unittest

import numpy as np

import buildings
import frfourviere
import frfourvieremodel


class FourviereModelTest(unittest.TestCase):
    def setUp(self):
        east = np.array((.99, -.14))
        east /= np.linalg.norm(east)
        north = np.array((-east[1], east[0]))
        origin = (215., 70.)

        def placed(points):
            return np.asarray(points) @ np.array([east, north]) + origin

        self.stations = placed([(-29., 13.5), (-29., -13.5), (29., 13.5), (29., -13.5)])
        self.tower_heights = (38., 38., 40., 40.)
        self.plan = frfourviere.Plan(origin, tuple(-east), tuple(north),
                                     tuple((*p, h) for p, h in zip(self.stations, self.tower_heights)))
        self.ring = placed([(-32., -9.), (23., -12.), (35., -10.), (43., -5.), (43., 5.),
                            (35., 10.), (23., 12.), (-32., 9.)])
        self.spec = buildings.Spec(ring=self.ring, fr_fourviere=self.plan,
                                   gring=np.array([292., 285., 281., 280., 281., 285., 294., 293.]))

    def build(self, **kwargs):
        mesh = buildings.Mesh()
        self.assertTrue(frfourvieremodel.draw(mesh, self.spec, 280., 294., buildings._Looks(0), **kwargs))
        positions, uvs, faces, materials, colors = mesh.arrays()
        self.assertTrue(np.isfinite(positions).all())
        self.assertTrue(np.isfinite(uvs).all())
        a, b, c = positions[faces].transpose(1, 0, 2)
        normals = np.cross(b - a, c - a)
        self.assertTrue((np.linalg.norm(normals, axis=1) > 1e-6).all())
        return positions, faces, materials, normals

    def test_four_towers_and_outward_roof_at_both_detail_levels(self):
        for lite in (False, True):
            with self.subTest(lite=lite):
                positions, _, materials, normals = self.build(lite=lite)
                slate = buildings.MATERIALS.index(buildings.ROOF_SLATE_DARK)
                self.assertEqual(np.count_nonzero(materials == slate), 4)
                self.assertTrue((normals[materials == slate, 2] > 0.).all())
                for station, height in zip(self.stations, self.tower_heights):
                    at_station = np.linalg.norm(positions[:, :2] - station, axis=1) < .2
                    # The crown includes a finial above the mapped masonry,
                    # with the two front towers based on the median plaza grade.
                    self.assertAlmostEqual(positions[at_station, 2].max(), 292.5 + height + 2.95)

    def test_triangle_budgets_and_collidable_foundation(self):
        _, near, _, _ = self.build()
        _, distant, _, _ = self.build(lite=True)
        points, collision, _, _ = self.build(collision=True)
        self.assertLess(len(near), 12000)
        self.assertLess(len(distant), len(near) / 3.)
        self.assertLess(len(collision), len(distant) / 2.)
        self.assertLess(points[:, 2].min(), 280.)
