"""French motorway median clearance, support and replacement on rendered roads."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import franceroads
import geodesy
import medians
from test_medians import BOX, pair


class MedianSupport(unittest.TestCase):
    def setUp(self):
        self.frame = geodesy.EnuFrame(47., 1.)
        flag = patch.object(franceroads, "ON", True)
        flag.start()
        self.addCleanup(flag.stop)

    @staticmethod
    def motorway(apart):
        return [(fid, sp._replace(france=True), points, lon)
                for fid, sp, points, lon in pair(apart-14., width=14., lanes=2)]

    def place(self, near, *, box=BOX, **kwargs):
        return np.asarray(medians.tile_rows(self.frame, near, box, lambda lat, lon: 0. * lat,
                                            country="FR", **kwargs))

    def test_overlap_of_estimated_shoulders_keeps_running_lanes_and_stripes_clear(self):
        near = self.motorway(10.2)
        self.assertEqual(franceroads.paint_layout(near[0][1]), (8., 2))
        rows = self.place(near)
        self.assertGreater(len(rows), 80)
        self.assertTrue((np.abs(rows[:, 1]) < .01).all())
        # Each base must fit between the two 3u inner edges with a margin.
        self.assertFalse(len(self.place(self.motorway(8.8))))
        self.assertEqual(sorted(rows.tolist()), sorted(self.place(near[::-1]).tolist()))
        tiles = [self.place(near, box=(-128., y, 128., y+128.)) for y in (-128., 0.)]
        self.assertEqual(sorted(rows.tolist()), sorted(np.concatenate(tiles).tolist()))

    def test_deck_gap_uses_physical_edges_but_checks_painted_edges_for_traffic(self):
        for apart, expected in ((10.2, True), (18., True), (21., False)):
            with self.subTest(apart=apart):
                decks = [(fid, sp, line[:, :2], np.full(len(line), 9.), lon)
                         for fid, sp, line, lon in self.motorway(apart)]
                rows = self.place([], decks=decks)
                self.assertEqual(bool(len(rows)), expected)
                if expected:
                    np.testing.assert_allclose(rows[:, 3], 9., atol=.2)

    def test_only_actual_widening_cuts_a_long_section(self):
        near = self.motorway(10.2)
        pts = np.array([[5.1, y, 0.] for y in (-400., -75., -50., -25., 25., 50., 75., 400.)])
        widths = np.array([14., 14., 17., 14., 14., 17., 14., 14.])
        checks = list(medians.widened_segments(pts, widths, 14.))
        self.assertEqual(len(checks), 2)
        rows = self.place(near, widened=checks)
        self.assertTrue((np.abs(rows[:, 2]) < 20.).any())
        self.assertTrue((np.abs(rows[:, 2]) > 90.).any())
        self.assertFalse(((np.abs(rows[:, 2]) > 25.) & (np.abs(rows[:, 2]) < 75.)).any())

    def test_long_one_sided_taper_preserves_both_rails_and_clearance_across_tiles(self):
        near = self.motorway(17.1)
        line = near[0][2]
        widths = 14. + np.clip((line[:, 1] + 55.) / 28., 0., 4.)
        widened = list(medians.widened_segments(line, widths, 14.))
        rows = self.place(near, widened=widened)
        self.assertEqual(len(rows), len(self.place(near)))
        # A 3.1 m reserve narrows to 1.1 m on the right. Two 40 cm steel
        # sections fit only after shifting the entire pair a metre left.
        tips = rows[rows[:, 2] > 70., 1]
        self.assertGreater(len(tips), 30)
        np.testing.assert_allclose([tips.min(), tips.max()], [-1.25, -.75], atol=.01)
        self.assertEqual(sorted(rows.tolist()), sorted(self.place(near[::-1], widened=widened).tolist()))
        tiles = [self.place(near, box=(-128., y, 128., y+128.), widened=widened) for y in (-128., 0.)]
        self.assertEqual(sorted(rows.tolist()), sorted(np.concatenate(tiles).tolist()))
        self.assertFalse(len(self.place(near, widened=widened, mapped_rows=rows.tolist())))
        # A separate opening is still authoritative, even at the shifted centre.
        crossing = [(3., np.array([[-25., 86.], [25., 86.]]))]
        cut = self.place(near, widened=widened+crossing)
        self.assertGreater(np.abs(cut[:, 2]-86.).min(), 4.)

    def test_taper_with_no_remaining_reserve_stays_clear(self):
        near = self.motorway(17.1)
        line = near[0][2]
        wide = list(medians.widened_segments(line, np.full(len(line), 20.), 14.))
        self.assertFalse(len(self.place(near, widened=wide)))

    def test_paired_trunk_stripes_clear_an_actual_deck_median(self):
        roads = [(fid, sp._replace(france=True, median=8.6, kmh=90.), line, lon)
                 for fid, sp, line, lon in pair(.4, width=8., cls="trunk", lanes=2)]
        _, sp, line, _ = roads[0]
        self.assertEqual(franceroads.paint_layout(sp), (6.5, 2))
        inner = [p for look, w, p in franceroads.paint(sp, line) if look.get("side") == 1]
        self.assertEqual(len(inner), 1)
        np.testing.assert_allclose(inner[0][:, 0], 1.1)
        for _, spec, p, _ in roads:
            marks = franceroads.paint(spec, p)
            inside = [q for look, w, q in marks if look.get("side") == spec.dir][0]
            divider = [q for look, w, q in marks if look.get("kind") == "lane"][0]
            np.testing.assert_allclose(np.abs(inside[:, 0]), 1.10)
            np.testing.assert_allclose(np.abs(divider[:, 0]), 4.35)
        self.assertFalse(franceroads.narrow_expressway(sp._replace(france=False)))
        self.assertFalse(franceroads.narrow_expressway(sp._replace(median=None)))
        self.assertFalse(franceroads.narrow_expressway(sp._replace(oneway=False)))
        self.assertFalse(franceroads.narrow_expressway(sp._replace(urban=True)))
        decks = [(fid, spec._replace(france=False), p[:, :2], np.full(len(p), 9.), lon)
                 for fid, spec, p, lon in roads]
        for rows in (self.place(roads), self.place([], decks=decks)):
            self.assertGreater(len(rows), 80)
            self.assertTrue((np.abs(rows[:, 1]) < .01).all())

    def test_wide_level_centre_remains_if_both_replacements_hit_outer_crossings(self):
        near = pair(10.)
        widened = [(3., np.array([[x, -150.], [x, 150.]])) for x in (-6., 6.)]
        rows = self.place(near, widened=widened)
        self.assertGreater(len(rows), 80)
        self.assertTrue((np.abs(rows[:, 1]) < 1.).all())
        # A real opening at the centre still cuts the fallback.
        widened.append((4., np.array([[0., -150.], [0., 150.]])))
        rejected = []
        self.assertFalse(len(self.place(near, widened=widened, diagnostics=rejected)))
        self.assertGreater(len(rejected), 80)
        self.assertTrue(all(r["outcome"] == "unresolved" and r["reason"] == "widened" for r in rejected))

    def test_unsupported_replacements_do_not_turn_into_an_unsupported_centre(self):
        near = pair(10.)
        def ground(xy):
            return np.where(xy[:, 0] <= -5., 15., np.where(xy[:, 0] >= 5., 10., 2.))
        rejected = []
        self.assertFalse(len(self.place(near, french_ground=ground, diagnostics=rejected)))
        self.assertGreater(len(rejected), 80)
        self.assertTrue(all(r["outcome"] == "unresolved" and not any(r["supported"]) for r in rejected))

    def test_mapped_barrier_on_another_level_cannot_replace_an_edge_rail(self):
        near = pair(10.)
        rails = self.place(near)
        upper = rails.copy()
        upper[:, 3] += 8.
        self.assertEqual(sorted(rails.tolist()), sorted(self.place(near, mapped_rows=upper.tolist()).tolist()))
        self.assertFalse(len(self.place(near, mapped_rows=rails.tolist())))
