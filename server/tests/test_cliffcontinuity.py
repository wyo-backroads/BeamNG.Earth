"""Deterministic geographic cliff continuation and local coastal evidence."""
import unittest
from unittest.mock import patch

import numpy as np

import cliffrocks as cliffs
import cliffsettings


class CliffContinuityTest(unittest.TestCase):
    def setUp(self):
        # The face rises to the east, so its crest and toe run north–south.
        self.heights = np.broadcast_to(np.arange(33) * 3., (41, 33)).copy()
        self.classes = np.full(self.heights.shape, 30, np.uint8)
        self.kept = np.zeros((40, 32), bool)
        self.blocked = np.zeros_like(self.kept)

    def extend(self):
        return cliffs.extend_continuous(self.kept, self.heights, self.classes, self.blocked, (4., 4.))

    def test_fills_an_open_sided_long_gap_only_along_the_same_face(self):
        self.kept[4:12, 14] = True
        self.kept[20:29, 14] = True
        expected = self.kept.copy()
        expected[12:20, 14] = True
        np.testing.assert_array_equal(self.extend(), expected)

        self.blocked[16, :] = True
        np.testing.assert_array_equal(self.extend(), self.kept)
        self.blocked.fill(False)
        self.classes[15:19, :] = 10
        self.heights[15:19, :] = self.heights[15:19, ::-1]
        np.testing.assert_array_equal(self.extend(), self.kept)

    def test_shoulder_ends_need_a_steeper_face_and_stop_after_fourteen_metres(self):
        self.kept[12:21, 14] = True
        np.testing.assert_array_equal(self.extend(), self.kept)
        self.heights *= 1.6
        expected = self.kept.copy()
        expected[9:24, 14] = True
        np.testing.assert_array_equal(self.extend(), expected)
        self.classes[23:25, :] = 40
        expected[22:24, 14] = False
        np.testing.assert_array_equal(self.extend(), expected)

    def test_overlapping_tile_halos_agree_at_a_shared_boundary(self):
        self.kept[4:12, 14] = True
        self.kept[20:29, 14] = True
        whole = self.extend()
        for start, stop in ((1, 31), (3, 37)):
            sub = cliffs.extend_continuous(self.kept[start:stop], self.heights[start:stop + 1],
                self.classes[start:stop + 1], self.blocked[start:stop], (4., 4.))
            np.testing.assert_array_equal(sub[14 - start:20 - start], whole[14:20])

    def test_coastal_face_under_cropland_and_town_leaves_beach_and_crest_clear(self):
        coast = 2. + np.clip(np.arange(33) - 10, 0., 4.) * 10.
        self.heights[:] = coast
        self.classes[:, :8] = 80
        self.classes[:, 8:] = 40
        self.classes[9:28, 13:] = 50
        selected = self.extend()
        self.assertTrue(selected[3:37, 11:14].all())
        self.assertFalse(selected[:, :10].any())
        self.assertFalse(selected[:, 14:].any())
        self.blocked[10:20, 11:14] = True
        self.assertFalse(self.extend()[self.blocked].any())

        # A reservoir above sea level cannot grant this coastal exception.
        self.heights += 100.
        self.assertFalse(self.extend().any())

    def test_sea_label_gap_needs_two_aligned_dry_shoulders(self):
        # Cropland above a continuous 40 m coastal face. Behind a little
        # intertidal projection the local descent ray misses the sea label.
        self.heights[:] = 2. + np.clip(np.arange(33) - 10, 0., 4.) * 10.
        self.classes.fill(40)
        self.classes[:, :8] = 80
        self.classes[14:18, :8] = 60
        full = self.extend()
        self.assertTrue(full[12:20, 11:14].all())
        self.assertFalse(full[:, :10].any())
        self.assertFalse(full[:, 14:].any())
        self.blocked[16, :] = True
        self.assertFalse(self.extend()[15:17, 11:14].any())
        self.blocked.fill(False)
        self.classes[14:18, 11:14] = 0
        self.assertFalse(self.extend()[15:17, 11:14].any())
        self.classes[14:, :] = 40
        self.assertFalse(self.extend()[18:, 11:14].any())

    def test_coastal_rims_fit_oblique_toe_and_crest_but_leave_access_clear(self):
        x, y = np.arange(113)*.5, np.arange(65)*.5
        xx, yy = np.meshgrid(x, y)
        h = 2. + 2. * np.clip(xx - .35*yy - 8., 0., 12.)
        cx, cy = np.meshgrid(x[:-1]+.25, y[:-1]+.25)
        coarse = (np.floor(cx/4)*4+2) - .35*(np.floor(cy/4)*4+2) - 8.
        seed = (coarse >= 1.) & (coarse <= 11.)
        domain = np.ones_like(seed)
        fitted = cliffs._fit_coastal_rims(h, seed, domain, .5, .5)
        row = np.arange(8, 56)
        for keep, limit in ((seed, None), (fitted, .6)):
            lo = cx[row, keep[row].argmax(axis=1)] - .35*cy[row, 0]
            hi = cx[row, -1-keep[row, ::-1].argmax(axis=1)] - .35*cy[row, 0]
            if limit is None:
                self.assertGreater(min(np.ptp(lo), np.ptp(hi)), 3.)
            else:
                self.assertLess(max(np.ptp(lo), np.ptp(hi)), limit)
                self.assertLess(max(abs(lo-8.).max(), abs(hi-20.).max()), limit)
        sub = cliffs._fit_coastal_rims(h[4:61], seed[4:60], domain[4:60], .5, .5)
        np.testing.assert_array_equal(fitted[18:46], sub[14:42])
        domain[:, 36:40] = False
        seed &= domain
        h[:, :28] = .1
        protected = cliffs._fit_coastal_rims(h, seed, domain, .5, .5)
        self.assertFalse(protected[~domain].any())
        self.assertFalse(protected[:, :28].any())

    def test_oblique_coastal_mesh_has_continuous_dry_foot_and_crest(self):
        # Synthetic 40 m cliff under farmland at a Normandy grid phase. Probe
        # the exported triangles, including displacement and contact trimming.
        import geodesy

        frame = geodesy.EnuFrame(49.88766, .83012)
        def across(lat, lon):
            return ((lon - frame.lon0) * .644 - .35 * (lat - frame.lat0)) * cliffs.WORLD_M_PER_DEG

        def elev(lat, lon):
            return 2. + 2.5 * np.clip(across(lat, lon), 0., 16.)

        class Surface:
            def classes(self, lat, lon):
                return np.where(across(lat, lon) < -10., 80, 40).astype(np.uint8), True

            def urban(self, lat, lon):
                return np.zeros_like(lat, bool)

        box = (-16., -24., 32., 24.)
        with patch.object(cliffs, '_french_cliff_tile', return_value=True), \
             patch('surface._roads_list_enu', return_value=[]):
            mesh = cliffs.build(frame, box, elev, Surface(), features=(True, False, False),
                                settings=cliffsettings.CliffSettings(True, False, 'extreme'))
        xyz = mesh.positions + [box[0], box[1], 0.]
        lat, lon, z = frame.enu_to_geodetic(*xyz.T)
        q = across(lat, lon)
        interior = (q > 2.) & (q < 14.)
        self.assertTrue(np.all(z[interior] > elev(lat, lon)[interior]))
        tri = np.column_stack((q, xyz[:, 1]))[mesh.tris]
        a = tri.reshape(-1, 2)
        b = np.roll(tri, 1, axis=1).reshape(-1, 2)
        for y in np.arange(-20., 21.):
            m = (a[:, 1] < y) & (b[:, 1] >= y)
            x = a[m, 0] + (y - a[m, 1]) * (b[m, 0] - a[m, 0]) / (b[m, 1] - a[m, 1])
            self.assertTrue(0. <= x.min() < .8 and 15.2 < x.max() <= 16., (y, x.min(), x.max()))

    def test_road_cut_can_cross_a_supported_fold_without_borrowing_a_crest(self):
        import cliffcuts
        from test_cliffcuts import RoadCutTests

        cut = RoadCutTests()
        cut.setUp()
        blend = np.clip((26. - np.abs(cut.yy)) / 8., 0., 1.)
        fold = np.maximum(0., cut.xx - 10.) * .8
        z = cut.h * (1. - blend) + fold * blend
        baseline = cut.select(h=z)
        selected = cliffcuts.select(z, cut.classes, cut.x, cut.y, 1., cut.centers, cut.segs,
                                    cut.blocked, cut.labels, continuity=True)
        self.assertGreater(int(selected.sum()), int(baseline.sum()))
        self.assertTrue(selected[baseline].all())
        self.assertFalse(selected[cut.blocked].any())

    def test_offshore_tile_can_share_the_continuity_of_its_french_edge(self):
        import geodesy

        frame = geodesy.EnuFrame(49., 1.)
        box = (-100., -100., 100., 100.)
        with patch('franceroads.ON', True), patch('frsurfaces.frame_in_france', return_value=False), \
             patch('frsurfaces.in_france', side_effect=lambda la, lo: lo > frame.lon0):
            with patch('frsurfaces._country', return_value=None):
                self.assertTrue(cliffs._french_cliff_tile(frame, box, coastal=True))
                self.assertFalse(cliffs._french_cliff_tile(frame, box, coastal=False))
            with patch('frsurfaces._country', return_value='BE'):
                self.assertFalse(cliffs._french_cliff_tile(frame, box, coastal=True))

    def test_enabled_cache_distinguishes_the_rebuilt_module(self):
        on = cliffsettings.CliffSettings(True, True)
        off = cliffsettings.CliffSettings()
        with patch.object(cliffsettings, 'continuity_available', return_value=False):
            old = on.cache_parts
            disabled = off.cache_parts
        with patch.object(cliffsettings, 'continuity_available', return_value=True):
            self.assertNotEqual(on.cache_parts, old)
            self.assertEqual(off.cache_parts, disabled)
