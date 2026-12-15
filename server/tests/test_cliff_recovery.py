"""Direct-source cliff completion before refinement, contouring and ownership."""
import unittest
from unittest.mock import patch

import numpy as np

import cliffrocks as cr
import cliffsettings
import clifftransition as ct
import fast
import geodesy


class SupportedFaces(unittest.TestCase):
    def setUp(self):
        # A long, still rising fold between steeper rocks. The separated
        # strips are aligned along y, so a tangent walk cannot join them.
        self.keep = np.zeros((48, 32), bool)
        self.keep[4:44, 7:12] = True
        self.keep[4:44, 16:22] = True
        self.blocked = np.zeros_like(self.keep)
        self.cover = np.full((49, 33), 30, np.uint8)
        self.rise = np.full(32, 6.)
        self.rise[12:16] = 3.

    def heights(self):
        return np.tile(300. + np.r_[0., self.rise.cumsum()], (49, 1))

    def recover(self, *, drawn=None, source=None, mid=None):
        z = self.heights()
        return fast._ef.cliff_supported_face(
            self.keep, z if source is None else source, z if drawn is None else drawn,
            (z[:-1, :-1] + z[1:, 1:]) * .5 if mid is None else mid,
            self.cover, self.blocked, 3., 4., True)

    def test_long_open_slot_uses_both_sides_without_changing_the_hole_limit(self):
        z = self.heights()
        k = cr.extend_continuous(self.keep, z, self.cover, self.blocked, (3., 4.))
        old = ct.fill_gaps(k, z, self.cover, self.blocked, (3., 4.), 64.)
        self.assertFalse(old[6:42, 12:16].any())
        recovered = self.recover()
        self.assertTrue(recovered[4:44, 12:16].all())
        self.assertFalse(recovered[:4, 12:16].any())
        self.assertTrue(recovered[self.keep].all())
        self.keep[:, 16:] = False
        self.assertFalse(self.recover()[:, 12:16].any())

    def test_breaks_are_not_shortcuts(self):
        for cover in (0, 10, 40, 50, 80):
            self.cover[:, 14] = cover
            self.assertFalse(self.recover()[:, 12:16].any())
        self.cover.fill(30)
        self.blocked[15:28, 14] = True
        self.assertFalse(self.recover()[15:28, 12:16].any())
        self.blocked.fill(False)
        z = self.heights()
        self.assertFalse(self.recover(drawn=z+3.)[:, 12:16].any())
        self.assertFalse(self.recover(mid=np.full_like(self.keep, np.nan, float))[:, 12:16].any())
        z[:, 14] = np.nan
        self.assertFalse(self.recover(source=z)[:, 12:16].any())
        for rise in (0., -6.):
            self.rise[13] = rise
            self.assertFalse(self.recover()[:, 12:16].any())

    def test_descent_requires_a_core_and_stops_at_a_shelf(self):
        self.rise.fill(6.)
        self.keep[:, :16] = False
        self.cover.fill(10)
        out = self.recover()
        self.assertTrue(out[6:42, 11:16].all())
        self.assertFalse(out[:, :11].any())  # 18 m from the last confirmed cell
        self.rise[13] = 0.
        self.assertFalse(self.recover()[:, :14].any())
        self.keep.fill(False)
        self.assertFalse(self.recover().any())

    def test_rounded_original_boundary_can_reach_only_its_adjacent_core(self):
        self.keep[:, :16] = False
        self.cover.fill(10)
        self.rise.fill(4.7)
        self.rise[17:] = 6.
        self.assertTrue(self.recover()[6:42, 11:16].all())
        self.rise[17] = 4.7
        self.assertFalse(self.recover()[:, :16].any())

    def test_invalid_evidence_shapes_are_rejected(self):
        with self.assertRaises(ValueError):
            self.recover(mid=np.ones((49, 33)))
        with self.assertRaises(ValueError):
            self.recover(source=np.ones_like(self.keep, float))

    def test_oblique_and_bending_spines_reach_the_owned_mesh(self):
        x, y = np.arange(-24., 24.01, .4), np.arange(-24., 24.01, .5)
        xx, yy = np.meshgrid(x, y)
        for bend in (0., .006):
            for phase in (0., .2):
                def across(u, v):
                    return u - v - bend * (v*v - 16.) + phase

                z = 2. * across(xx, yy)
                k = np.abs(across(xx[:-1, :-1] + .2, yy[:-1, :-1] + .25)) < 1.68
                args = (z, k, x, y, np.zeros_like(k, np.uint8), (-12., -10., 12., 10.), (0., 0., 0.))
                self.assertIsNone(cr.mesh(*args))  # unchanged axis-only contour
                a = {}
                rock = cr.mesh(*args, curved=True, audit=a)
                self.assertGreater(len(rock.tris), 0)
                self.assertEqual(a['after_clip'], len(rock.tris))
                self.assertTrue(np.isfinite(rock.normals).all())
                # Surviving the contour is insufficient if the entire
                # narrow mesh is buried under the receiver.
                px, py, pz = rock.positions.T
                self.assertGreater((pz - 2.*across(px, py)).max(), .35)
                self.assertTrue(np.all(a['contour'][29:68].max(axis=1) > 0))
                # An omitted cell may never have a positive contour vertex.
                field = a['contour']
                for corners in (field[:-1, :-1], field[1:, :-1], field[:-1, 1:], field[1:, 1:]):
                    self.assertFalse((corners[~k] >= 0.).any())

    def test_forest_above_settlement_extends_to_mesh_on_direct_source_only(self):
        frame = geodesy.EnuFrame(45., 2.)

        def east(lon):
            return (lon-frame.lon0)*78720.

        def elev(lat, lon):
            return 300. + 2.4*np.clip(east(lon)+36., 0., 140.)

        class Cover:
            def classes(self, lat, lon):
                return np.where(east(lon) < -52., 50, 10).astype(np.uint8), True

            def urban(self, lat, lon):
                return east(lon) < -52.

        def build(box, spacing=1., audit=None):
            return cr.build(frame, box, elev, Cover(), features=(True, False, False),
                settings=cliffsettings.CliffSettings(True, False), source_elev=elev,
                building_rings=[], source_spacing=spacing, audit=audit)

        boxes = [(-10., -14., 26., 0.), (-10., 0., 26., 14.)]
        with patch.object(cr, '_french_cliff_tile', return_value=True), \
                patch('surface._roads_list_enu', return_value=[]):
            a = {}
            old = build(boxes[0], spacing=5.)
            south, north = build(boxes[0], audit=a), build(boxes[1])
            self.assertTrue((a['supported'] & ~a['continued']).any())
            self.assertLess(south.positions[:, 0].min(), old.positions[:, 0].min()-10.)
            self.assertEqual(a['after_clip'], len(south.tris))
            # The shared helpers do not opt another country into recovery.
            with patch.object(cr, '_french_cliff_tile', return_value=False):
                non_fr = build(boxes[0])
                np.testing.assert_array_equal(non_fr.positions, old.positions)
                np.testing.assert_array_equal(non_fr.tris, old.tris)
            for box, rock in zip(reversed(boxes), (north, south)):
                repeat = build(box)
                np.testing.assert_array_equal(rock.positions, repeat.positions)
                np.testing.assert_array_equal(rock.tris, repeat.tris)
                np.testing.assert_array_equal(rock.normals, repeat.normals)

            def edge(rock, offset):
                p = rock.positions
                return np.unique(p[np.abs(p[:, 1]-offset) < 1e-7, :][:, (0, 2)], axis=0)

            self.assertGreater(len(edge(north, 0.)), 10)
            np.testing.assert_allclose(edge(north, 0.), edge(south, 14.), atol=1e-7)
