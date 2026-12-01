"""Check the footprint, silhouette and mesh budget of French church scenery."""
import unittest

import numpy as np

import buildings as b
import frchurches
import frchurchprofiles
from polygon import contains_points


class FrenchChurchMeshTest(unittest.TestCase):
    def draw(self, ring, *, cls='church', seed=.4, lite=False, collision=False, **details):
        spec = b.Spec(ring=np.asarray(ring, float), cls=cls, seed=seed, height=8., **details)
        mesh = b.Mesh()
        self.assertTrue(frchurches.draw(mesh, spec, 5., 7., b._Looks(seed), lite=lite, collision=collision))
        vertices, _, faces, materials, _ = mesh.arrays()
        cross = np.cross(vertices[faces[:, 1]]-vertices[faces[:, 0]], vertices[faces[:, 2]]-vertices[faces[:, 0]])
        self.assertTrue(np.isfinite(vertices).all())
        self.assertTrue(np.all(np.linalg.norm(cross, axis=1) > 1e-8))
        return vertices, faces, materials

    def test_concave_nave_roof_fills_its_outline_with_a_bounded_spire(self):
        ring = np.array([(0., 0.), (20., 0.), (20., 2.), (28., 2.), (28., 10.),
                         (14., 10.), (14., 14.), (9., 14.), (9., 10.), (0., 10.)])
        vertices, faces, materials = self.draw(ring)
        slate = b.MATERIALS.index(b.ROOF_SLATE_DARK)
        roof = vertices[faces[materials == slate]]
        self.assertTrue(contains_points(ring, roof.mean(axis=1)[:, :2]).all())
        nave = roof[roof[:, :, 2].max(axis=1) < 21.]
        projected = np.cross(nave[:, 1]-nave[:, 0], nave[:, 2]-nave[:, 0])[:, 2]
        self.assertAlmostEqual(projected.sum()/2, b._area2(ring)/2, places=6)
        self.assertGreater(roof[:, :, 2].max(), 25.)
        self.assertAlmostEqual(vertices[:, 2].min(), 5.-b.SKIRT_M)
        self.assertLess(len(faces), 1300)

    def test_lite_and_collision_keep_the_silhouette_with_fewer_faces(self):
        ring = [(0., 0.), (21., 0.), (21., 8.), (0., 8.)]
        detailed, triangles, _ = self.draw(ring)
        lite, reduced, _ = self.draw(ring, lite=True)
        collision, solid, _ = self.draw(ring, collision=True)
        np.testing.assert_allclose(detailed.max(0), lite.max(0))
        np.testing.assert_allclose(detailed.max(0), collision.max(0))
        self.assertEqual(len(reduced), len(solid))
        self.assertLess(len(reduced), len(triangles)/3)
        self.assertAlmostEqual(collision[:, 2].min(), 5.-b.FOUNDATION_M)

    def test_small_chapel_can_use_a_short_bell_gable(self):
        ring = [(0., 0.), (12., 0.), (12., 5.), (0., 5.)]
        chapel, _, _ = self.draw(ring, cls='chapel')
        church, _, _ = self.draw(ring)
        self.assertGreater(chapel[:, 2].max(), 19.)
        self.assertLess(chapel[:, 2].max(), church[:, 2].max()-3.)

    def test_small_notch_cannot_slice_through_tower_footprint(self):
        ring = np.array([(-5., -4.), (5., -4.), (5., -.04), (-.20, -.04),
                         (-.20, .04), (5., .04), (5., 4.), (-5., 4.)])
        along, across = np.array([1., 0.]), np.array([0., 1.])
        self.assertFalse(frchurches._inside_rectangle(ring, np.zeros(2), along, across, 1.5, 1.5))
        self.assertTrue(frchurches._inside_rectangle(ring, np.array([-2., 0.]), along, across, 1.5, 1.5))

    def test_all_regional_crowns_keep_a_fitted_lite_silhouette(self):
        ring = np.array([(0., 0.), (26., 0.), (26., 10.), (0., 10.)])
        for region in frchurchprofiles.STYLES:
            with self.subTest(region=region):
                detailed, triangles, _ = self.draw(ring, fr_church=region)
                lite, reduced, _ = self.draw(ring, fr_church=region, lite=True)
                np.testing.assert_allclose(detailed.max(0), lite.max(0), atol=1e-6)
                self.assertLess(len(triangles), 2000)
                self.assertLess(len(reduced), len(triangles)/3)
