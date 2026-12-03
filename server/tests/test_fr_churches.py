"""Check the footprint, silhouette and mesh budget of French church scenery."""
import unittest

import numpy as np

import buildings as b
from frchurchfacades import BUTTRESS_DEPTH_M
import frchurches
import frchurchprofiles
from polygon import contains_points


class FrenchChurchMeshTest(unittest.TestCase):
    def draw(self, ring, *, cls='church', seed=.4, height=8., lite=False, collision=False, **details):
        spec = b.Spec(ring=np.asarray(ring, float), cls=cls, seed=seed, height=height, **details)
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
        self.assertAlmostEqual(detailed[:, 2].max(), lite[:, 2].max())
        np.testing.assert_allclose(lite.max(0), collision.max(0))
        self.assertTrue(np.all(detailed[:, :2].max(0) <= lite[:, :2].max(0)+BUTTRESS_DEPTH_M+1e-6))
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

    def test_taller_nave_raises_and_stretches_its_windows(self):
        ring = [(0., 0.), (26., 0.), (26., 10.), (0., 10.)]
        glass = b.MATERIALS.index('bne_fr_house_glass')
        wood = b.MATERIALS.index('bne_fr_house_wood')

        def facade(height):
            vertices, faces, materials = self.draw(ring, fr_church='southern_alps', height=height)
            glazing = vertices[faces[materials == glass]].reshape(-1, 3)
            side = glazing[(glazing[:, 1] < .5) | (glazing[:, 1] > 9.5), 2]
            front = glazing[(glazing[:, 0] < .5) | (glazing[:, 0] > 25.5), 2]
            return (side, front), vertices[faces[materials == wood]]

        short_openings, short_door = facade(8.)
        tall_openings, tall_door = facade(18.)
        for short, tall in zip(short_openings, tall_openings):
            self.assertGreater(tall.min(), short.min()+2.)
            self.assertGreater(np.ptp(tall), 2.*np.ptp(short))
        np.testing.assert_array_equal(tall_door, short_door)

    def test_all_regional_crowns_keep_a_fitted_lite_silhouette(self):
        ring = np.array([(0., 0.), (26., 0.), (26., 10.), (0., 10.)])
        for region in frchurchprofiles.STYLES:
            with self.subTest(region=region):
                detailed, triangles, _ = self.draw(ring, fr_church=region)
                lite, reduced, _ = self.draw(ring, fr_church=region, lite=True)
                self.assertAlmostEqual(detailed[:, 2].max(), lite[:, 2].max())
                self.assertTrue(np.all(detailed[:, :2].max(0) <= lite[:, :2].max(0)+BUTTRESS_DEPTH_M+1e-6))
                # Close walls carry buttresses, extra courses and mullions.
                np.testing.assert_allclose(lite[:, :2].max(0), ring.max(0), atol=1e-6)
                self.assertLess(len(triangles), 2500)
                self.assertLess(len(reduced), len(triangles)/3)

    def test_tall_church_crowns_gain_height_above_the_nave_at_every_detail_level(self):
        ring = [(0., 0.), (26., 0.), (26., 10.), (0., 10.)]
        for region in frchurchprofiles.STYLES:
            with self.subTest(region=region):
                short, _, _ = self.draw(ring, fr_church=region)
                tall, _, _ = self.draw(ring, fr_church=region, height=18.)
                lite, _, _ = self.draw(ring, fr_church=region, height=18., lite=True)
                collision, _, _ = self.draw(ring, fr_church=region, height=18., collision=True)
                self.assertGreater(tall[:, 2].max()-short[:, 2].max(), 11.)
                self.assertAlmostEqual(tall[:, 2].max(), lite[:, 2].max())
                np.testing.assert_allclose(lite.max(0), collision.max(0), atol=1e-6)
                self.assertTrue(np.all(tall[:, :2].max(0) <= lite[:, :2].max(0)+BUTTRESS_DEPTH_M+1e-6))

    def test_gothic_parish_crowns_fit_the_mapped_tip(self):
        ring = np.array([(0., 0.), (30., 0.), (30., 11.), (0., 11.)])
        profiles = []
        for flanked in (False, True):
            seed = next(i/100 for i in range(1, 100) if
                        (b._hash01(i/100, 'Gothic church crown') < .40) == flanked)
            for ground_height in (17., 29.):
                settings = dict(fr_church='paris_basin', fr_church_era='gothic', fr_church_top=ground_height,
                                seed=seed, height=12.)
                with self.subTest(flanked=flanked, total_height=ground_height):
                    near, faces, _ = self.draw(ring, **settings)
                    lite, low_faces, _ = self.draw(ring, **settings, lite=True)
                    collision, _, _ = self.draw(ring, **settings, collision=True)
                    self.assertAlmostEqual(near[:, 2].max(), 7.+ground_height)
                    np.testing.assert_allclose(lite.max(0), collision.max(0), atol=1e-6)
                    self.assertEqual(lite[:, 2].max(), near[:, 2].max())
                    self.assertLess(len(faces), 2300)
                    self.assertLess(len(low_faces), 225)
                    self.assertTrue((lite[:, :2].min(0) >= ring.min(0)-1e-6).all())
                    self.assertTrue((lite[:, :2].max(0) <= ring.max(0)+1e-6).all())
                    if ground_height == 29.:
                        profiles.append(tuple(np.unique(lite[:, 2].round(4))))
        self.assertEqual(len(set(profiles)), 2)
        low, _, _ = self.draw(ring, fr_church='paris_basin', fr_church_era='gothic', fr_church_top=5.)
        self.assertAlmostEqual(low[:, 2].max(), 12.)
