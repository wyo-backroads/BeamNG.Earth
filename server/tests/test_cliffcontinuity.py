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
