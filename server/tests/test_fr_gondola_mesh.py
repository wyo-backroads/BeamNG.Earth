"""Geometric and material contracts for the small alpine gondola scenery."""

import json
from pathlib import Path
import unittest

import numpy as np

import frgondolamesh as gondola
import signmesh


class GondolaMeshTest(unittest.TestCase):
    def mesh(self, draw, budget):
        mesh = signmesh.Mesh((10., 20., 100.))
        draw(mesh)
        points = np.asarray(mesh.p)
        faces = points[np.asarray(mesh.t)]
        self.assertLessEqual(len(faces), budget)
        self.assertTrue(np.isfinite(points).all())
        self.assertTrue(np.all(np.any(np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0]), axis=1)))
        self.assertTrue(all(0 <= index < len(gondola.MATERIALS) for index in mesh.tm))
        return points

    def test_station_placement_bounds_match_the_visible_geometry(self):
        origin = (10., 20., 100.)
        for upper in (False, True):
            for through in (False, True):
                with self.subTest(upper=upper, through=through):
                    p = self.mesh(lambda m: gondola.station(m, origin, (0., 1.), upper, through=through), 450)
                    np.testing.assert_allclose([*p.min(axis=0)[:2], *p.max(axis=0)[:2]], gondola.station_bounds(upper))
                    self.assertLess(p[:, 2].min(), -2.)
        p = self.mesh(lambda m: gondola.portal(m, origin, (0., 1.)), 110)
        np.testing.assert_allclose([*p.min(axis=0)[:2], *p.max(axis=0)[:2]], gondola.portal_bounds())
        self.assertGreater(p[:, 2].max(), gondola.STATION_ROPE_M)
        p = self.mesh(lambda m: gondola.portal(m, origin, (0., 1.), head_z=110.), 110)
        self.assertAlmostEqual(p[:, 2].min(), -1.9)
        self.assertAlmostEqual(p[:, 2].max(), 10.59)

    def test_cabins_and_pylons_align_with_the_rope(self):
        p = self.mesh(lambda m: gondola.cabin(m, (10., 20., 120.), (0., 1.)), 170)
        self.assertLessEqual(abs(p[:, 0]).max(), gondola.ROPE_OFFSET_M / 2.)
        self.assertAlmostEqual(p[:, 2].max(), 20.14)
        self.assertAlmostEqual(p[:, 2].min(), 16.72)
        p = self.mesh(lambda m: gondola.pylon(m, (10., 20., 100.), 120., (0., 1.)), 205)
        self.assertAlmostEqual(abs(p[p[:, 2] == p[:, 2].min(), 0]).max(), gondola.PYLON_FOOT_M)
        self.assertAlmostEqual(p[:, 2].max(), 20., delta=.05)

    def test_curved_cable_skips_repeated_points(self):
        path = [(10., 20., 120.), (14., 22., 119.), (14., 22., 119.), (19., 26., 126.)]
        p = self.mesh(lambda m: gondola.cable(m, path, .04), 32)
        self.assertAlmostEqual(p[:, 2].min(), 19.0, delta=.045)
        self.assertAlmostEqual(p[:, 2].max(), 26.0, delta=.045)

    def test_every_mesh_surface_has_a_unique_packaged_material(self):
        root = Path(__file__).resolve().parents[2]
        material_file = root / ('mod/beamng_earth/levels/beamng_earth/art/shapes/beamngEarth/'
                                'fr_gondolas/main.materials.json')
        materials = json.loads(material_file.read_text(encoding='utf-8'))
        self.assertEqual(set(materials), set(gondola.MATERIALS))
        self.assertEqual({name for name, props in materials.items() if props['mapTo'] == name}, set(materials))
        self.assertEqual(len({props['persistentId'] for props in materials.values()}), len(materials))
