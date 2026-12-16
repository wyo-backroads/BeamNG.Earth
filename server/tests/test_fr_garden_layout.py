"""Production garden layout, including the native interval and lot fit pass."""
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

# The Alpine and Corsican profiles require country borders even in a fresh checkout.
os.environ.setdefault("BNE_REGIONAL_DIR", str(Path(__file__).parent / "fixtures" / "regional"))

import fast
import fences
import frbackyarddecor
import frbackyards
import frgarden
import geodesy
import mapgeom
import roads
import streetfront


FRAME = geodesy.EnuFrame(46., 2.)
BOX = (-10., -16., 52., 68.)
EDGE = [[0., 0.], [10., 0.]]
OWNER = [5., -5.]
STREET = [("road", roads.Spec(6., "paved", True, "residential"),
           np.array([[-10., 0., 0.], [50., 0., 0.]]), 0.)]


def rectangle(x0, y0, x1, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=float)


def level(x, y):
    return np.zeros_like(x)


def layout(lines=(), *, plots=(), gates=(), trees=(), homes=()):
    return fast._ef.GardenLayout(lines, plots, gates, trees, homes)


class IntervalTest(unittest.TestCase):
    def test_reversed_outer_edge_and_one_crossing(self):
        self.assertFalse(layout([[[10., 1.15], [0., 1.15]]]).runs(EDGE, OWNER, True, False))
        # A crossing protects only the intersection, never the whole side.
        lines = [[[5., -2.], [5., 2.]], [[10., 6.], [0., 6.]]]
        left, right = layout(lines).runs(EDGE, OWNER, True, False)
        self.assertLess(left[1][0], 5.)
        self.assertGreater(right[0][0], 5.)
        self.assertEqual([left[0], right[1]], EDGE)

    def test_partial_wall_preserves_unexplained_opening_and_original_ends(self):
        half = [[0., 1.], [5., 1.]]
        self.assertFalse(layout([half]).runs(EDGE, OWNER, True, False))
        self.assertFalse(layout([half, [[8., 1.], [10., 1.]]]).runs(EDGE, OWNER, True, False))
        joined, = layout([half, [[10., -6.], [10., 0.]]]).runs(EDGE, OWNER, True, False)
        self.assertGreater(joined[0][0], 5.)
        self.assertLess(joined[1][0], 10.)
        self.assertGreater(joined[1][0] - joined[0][0], 3.)
        self.assertEqual(half, [[0., 1.], [5., 1.]])

    def test_mapped_private_edge_and_dense_control(self):
        plot = [[4., 1.], [10., 1.]]
        index = layout([[[0., 1.], [4., 1.]]], plots=[plot])
        tail, = index.runs(EDGE, OWNER, False, False)
        self.assertGreater(tail[0][0], 4.)
        self.assertEqual(tail[1][0], 10.)
        dense = layout([[[0., y], [10., y]] for y in (4., 5., 6.)], plots=[plot])
        self.assertFalse(dense.runs(EDGE, OWNER, True, False))

    def test_gate_route_and_mapped_tree_row(self):
        index = layout(gates=[[5., 0., 1.65]], trees=[[[0., 7.], [8., 7.]]])
        left, right = index.runs(EDGE, OWNER, True, False)
        self.assertGreater(right[0][0] - left[1][0], 4.)
        self.assertFalse(index.free([4., 7.], .5))
        self.assertTrue(index.free([4., 5.], .5))
        lawn = rectangle(0., 0., 10., 10.)
        self.assertFalse(index.free([5., 5.], .5, [5., 10.], lawn))
        self.assertTrue(index.free([2., 5.], .5, [5., 10.], lawn))

    def test_party_edge_has_one_owner_in_either_generation_order(self):
        pair = [OWNER, [5., 5.]]
        for homes in (pair, pair[::-1]):
            index = layout(homes=homes)
            self.assertTrue(index.runs(EDGE, OWNER, False, True))
            self.assertFalse(index.runs(EDGE[::-1], pair[1], True, True))

    def test_enclosure_requires_all_sides(self):
        lawn = rectangle(0., 0., 8., 8.)
        sides = [[[-2., 0.], [-2., 20.]], [[10., 20.], [10., 0.]]]
        self.assertFalse(layout(sides).enclosed(lawn))
        self.assertTrue(layout(sides + [[[-2., 20.], [10., 20.]]]).enclosed(lawn))


class Source:
    def __init__(self, xy, cls, fid="one", tags="", kind=mapgeom.LINE, layer="infrastructure", level=0.):
        self.layer = layer
        self.raw = np.asarray(xy, dtype=float)
        self.ids = [fid]
        self.attrs = {"class": np.array([cls]), "tags": np.array([tags]), "level": np.array([level])}
        self.kind = np.array([kind])

    def __len__(self):
        return 1

    def boxes(self, frame):
        return np.array([[*self.raw.min(0), *self.raw.max(0)]])

    def parts(self, i):
        return [[self.raw]]


class GroundInputsTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("mapgeom.enu_xy", side_effect=lambda f, frame, xy: xy.T))

    def test_seam_fragment_identity_preserves_real_pairs(self):
        left = Source([[0., 1.], [4., 1.]], "wall")
        layers = [left, Source(left.raw[::-1], "wall"), Source([[4., 1.], [10., 1.]], "wall"),
                  Source([[0., 1.5], [10., 1.5]], "hedge", "other")]
        for order in (layers, layers[::-1]):
            index, obstacles, blockers, _ = frgarden.prepare(FRAME, order, BOX, [])
            self.assertEqual((len(obstacles), len(blockers)), (0, 3))
            self.assertFalse(index.runs(EDGE, OWNER, True, False))

    def test_tagged_level_and_tunnel_cannot_claim_a_side(self):
        for tags, level in (('{"bridge":"yes"}', 0.), ('{"tunnel":"yes"}', 0.),
                            ('{"layer":"-1"}', 0.), ("", -1.), ("", 1.)):
            source = Source(EDGE, "wall", tags=tags, level=level)
            index, _, blockers, _ = frgarden.prepare(FRAME, [source], BOX, [])
            self.assertFalse(blockers)
            self.assertEqual(index.runs(EDGE, OWNER, True, False), [EDGE])

    def test_gate_lines_and_points_reserve_openings_on_both_sides(self):
        point = Source([[5., 0.]], "gate", kind=mapgeom.POINT)
        segment = Source([[4., 0.], [6., 0.]], "other", tags='{"barrier":"gate"}')
        for gate in (point, segment):
            index, _, _, _ = frgarden.prepare(FRAME, [gate], BOX, [])
            left, right = index.runs(EDGE, OWNER, True, False)
            self.assertLess(left[1][0], 4.)
            self.assertGreater(right[0][0], 6.)

    def test_shared_court_and_structure_remain_obstacles_only(self):
        poly = rectangle(0., 0., 10., 10.)
        court = Source(poly, "courtyard", layer="land_use", kind=mapgeom.POLYGON)
        structure = Source(EDGE, "wall", tags='{"wall":"retaining"}')
        index, obstacles, blockers, reserved = frgarden.prepare(FRAME, [court, structure], BOX, [])
        self.assertEqual((len(obstacles), len(blockers), len(reserved)), (1, 1, 1))
        self.assertEqual(index.runs(EDGE, OWNER, True, False), [EDGE])

    def test_ground_tracks_have_separate_reservation(self):
        rail = Source(EDGE, "standard_gauge", layer="roads")
        rail.attrs["subtype"] = np.array(["rail"])
        with (patch("roads.unbuilt", return_value=False), patch("roads.ground_parts", return_value=[rail.raw])):
            (line, half), = frgarden.paths(FRAME, [rail], BOX, lines_only=True)
        self.assertEqual(half, 3.)
        np.testing.assert_equal(line, EDGE)


class PlotTest(unittest.TestCase):
    ring = rectangle(4., 10., 15., 20.)
    lot = [[[4., 20.], [2., 51.]], [[15., 20.], [16., 51.]], [[2., 51.], [16., 51.]]]

    def yard(self, lines, **kwargs):
        spec = SimpleNamespace(cls="house", seed=10, door=None)
        return frbackyards.plan([(spec, self.ring)], [self.ring], [], STREET, list(map(np.asarray, lines)),
                                [], [], [], level, box=BOX, plots=layout(lines), **kwargs)

    def test_splayed_deep_lawn_follows_sides_without_an_inner_fence(self):
        yard, = self.yard(self.lot)
        self.assertTrue(yard.fitted)
        self.assertGreater(yard.poly[2, 1] - yard.poly[1, 1], 28.)
        self.assertGreater(yard.poly[2, 0] - yard.poly[3, 0], yard.poly[1, 0] - yard.poly[0, 0] + 2.)
        reverse, = self.yard([line[::-1] for line in reversed(self.lot)])
        np.testing.assert_equal(yard.poly, reverse.poly)
        with patch("furniture._h01", return_value=.1):
            rows = frbackyarddecor.rows(FRAME, [yard], level)
        self.assertEqual(len(rows), 3)
        self.assertTrue(all(r[0].startswith("fr_bed_") or r[0] == "fr_stone_planter" for r in rows))
        self.assertTrue(all(abs(r[1] - 9.5) > 2. for r in rows))
        self.assertFalse(frbackyarddecor.rows(FRAME, [yard], lambda x, y: x + y))

    def test_same_plot_uses_alpine_and_corsican_planting_profiles(self):
        gardens = self.yard(self.lot)
        alpine = geodesy.EnuFrame(45.923, 6.87)
        corsica = geodesy.EnuFrame(42.13, 9.17)
        def high(x, y):
            return np.full_like(x, 850.)
        with patch("furniture._h01", return_value=.1):
            cold = frbackyarddecor.rows(alpine, gardens, high)
            warm = frbackyarddecor.rows(corsica, gardens, high)
        self.assertIn("fr_bed_sedge", [row[0] for row in cold])
        self.assertIn("fr_bed_gold", [row[0] for row in warm])
        self.assertEqual([row[1:3] for row in cold], [row[1:3] for row in warm])

    def test_court_pool_and_tile_constraints(self):
        court = rectangle(-5., 33., 40., 54.)
        yard, = self.yard(self.lot, public=[court])
        self.assertLess(yard.poly[:, 1].max(), 33.)
        self.assertFalse(self.yard(self.lot, public=[rectangle(-6., 2., 30., 62.)]))

    def test_path_profile_width_and_only_ground_pieces(self):
        line = np.array([[0., 30.], [20., 30.]])
        cell = Source(line, "cycleway", layer="roads")
        with (patch("frpaths.profile", return_value=SimpleNamespace(width=2.6)),
              patch("mapgeom.enu_xy", side_effect=lambda f, fr, xy: xy.T),
              patch("roads.ground_parts", return_value=[line]) as parts):
            polygon, = frgarden.paths(FRAME, [cell, cell], BOX)
            self.assertAlmostEqual(np.ptp(polygon[:, 1]), 3.2)
            parts.return_value = []
            self.assertFalse(list(frgarden.paths(FRAME, [cell], BOX)))

    def test_actual_front_runs_at_gate_have_clearance(self):
        ring = rectangle(0., 10., 20., 20.)
        spec = SimpleNamespace(cls="house", seed=10, door=(0, 10.))
        index = layout(gates=[[4., 4., 1.5]])
        lawn = [rectangle(-2., 3., 25., 10.)]
        with patch("furniture._h01", return_value=.1):
            rows = fences.inferred_rows(FRAME, [(spec, ring)], [ring], [], STREET, [], [], lawn,
                                        [], level, None, plots=index)
        self.assertTrue(rows)
        self.assertTrue(all(row[0] == "fr_fence_trim" for row in rows))
        for row in rows:
            half = .5 * fences.PANEL_M * row[6] / fences.FR_HEIGHTS["trim"]
            self.assertGreater(abs(row[1] - 4.) - half, 1.5)
            self.assertGreater(abs(row[1] - 10.) - half, 1.5)

    def test_non_french_tile_skips_garden_index(self):
        spec = SimpleNamespace(deck=None, min_h=0., cls="house", roof="gabled", floors=2, shop=False)
        props, grass = [], []
        with (patch("buildings.drawn_ring", return_value=self.ring - BOX[:2]),
              patch("streetfront.chunks", return_value=[]),
              patch("streetparking.tile_layout", return_value=([], [])),
              patch("frgarden.prepare", side_effect=AssertionError("unexpected French dispatch"))):
            streetfront.tile(FRAME, BOX, [], [], [self.ring], [(spec, 0., 0.)], STREET, [], [], level,
                             "ES", False, props=props, grass=grass)
        self.assertFalse(props or grass)

    def test_ground_layers_reach_both_planners_and_unknown_tiles_stay_empty(self):
        path = Source(EDGE, "cycleway", layer="roads")
        md = SimpleNamespace(cell=Mock(return_value=SimpleNamespace(layers={"roads": path})))
        sources = (np.zeros((1, 2)), np.ones((1, 2)))
        args = (FRAME, 0, 0, md, [], [self.ring], [object()], STREET, [], [], level, "FR", False)
        with (patch("roads.cells_of_tile", return_value=[1]),
              patch("natural.mapped_tile", return_value=True),
              patch("natural.mapped_tree_xy", return_value=sources),
              patch("streetfront.tile", return_value=([], [])) as dispatch):
            streetfront.finish(*args, props=[])
            self.assertIn("roads", md.cell.call_args.kwargs["layers"])
            self.assertIs(dispatch.call_args.args[-2], sources)
            self.assertEqual(dispatch.call_args.args[-1], [path])
            md.cell.side_effect = OSError("absent layer")
            self.assertEqual(streetfront.finish(*args, props=[]), ([], []))
            self.assertEqual(dispatch.call_count, 1)


if __name__ == "__main__":
    unittest.main()
