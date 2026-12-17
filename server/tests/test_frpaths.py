"""French path terrain, bridge approaches, clearance, collision and isolation."""
import os
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import fast  # noqa: E402
import footbridges  # noqa: E402
import franceroads  # noqa: E402
import frpaths  # noqa: E402
import grading  # noqa: E402
import railways  # noqa: E402
import roads  # noqa: E402
import surface  # noqa: E402
from test_roads import FRAME, features  # noqa: E402


def coords(e, n):
    return FRAME.enu_to_geodetic(np.asarray(e, float), np.asarray(n, float), 0.)[:2]


def sloping(la, lo):
    e, n, _ = FRAME.geodetic_to_enu(la, lo, 0.)
    return 20. + .02 * e + .08 * n


def planner(f, elev=sloping):
    md = mock.Mock()
    md.cell.return_value = SimpleNamespace(layers={"roads": f})
    pl = grading._Planner(FRAME, md, elev)
    pl._plan_set = lambda *args: ([], grading.PlanPack([]))
    pl._keys = lambda *args: [Cell()]
    pl._deck_ground = lambda la, lo, base, *a, **k: base
    return pl


class Cell:
    def bounds(self):
        return 2., 48., 2.1, 48.1


class FrenchPaths(unittest.TestCase):
    def setUp(self):
        for patch in (mock.patch.object(franceroads, "ON", True),
                      mock.patch.object(franceroads, "french_feature", return_value=True),
                      mock.patch.object(grading, "RACEWAY_SMOOTH_ON", False),
                      mock.patch.object(grading.racedig, "ON", False)):
            patch.start()
            self.addCleanup(patch.stop)

    def test_ground_influence_materials_and_isolation(self):
        f = features([[(0., y), (40., y)] for y in (0., 8., 16., 24., 32., 40., 48.)],
                     ["footway", "path", "cycleway", "steps", "footway", "footway", "path"],
                     surfaces=[(0, "asphalt"), (1, "ground"), (2, "fine_gravel")],
                     subclasses=[(4, "sidewalk"), (5, "crossing")], flags=[(6, "is_under_construction")])
        self.assertEqual([frpaths.profile(f, i).kind for i in range(3)], ["paved", "dirt", "gravel"])
        self.assertTrue(all(frpaths.profile(f, i) is None for i in range(3, 7)))
        self.assertTrue(all(spec is None for spec in roads.road_specs(f)))
        y = np.arange(7.) * 8. + .4
        x = np.full_like(y, 20.)
        la, lo = coords(x, y)
        base = sloping(la, lo)
        pl = planner(f)
        z = pl.apply(la, lo, base)
        self.assertTrue((z[:3] < base[:3] - .002).all())
        self.assertGreater(base[0] - z[0], base[1] - z[1])
        np.testing.assert_array_equal(z[3:], base[3:])
        np.testing.assert_array_equal(pl.apply(la, lo, base, roads_only=True), base)
        np.testing.assert_array_equal(pl.apply(la, lo, base, planned_only=True), base)
        with mock.patch.object(franceroads, "ON", False):
            np.testing.assert_array_equal(pl.apply(la, lo, base), base)
        with mock.patch.object(franceroads, "french_feature", return_value=False):
            self.assertIsNone(frpaths.index(FRAME, f))

    def test_natural_surfaces_keep_material_and_light_grade(self):
        f = features([[(0., y), (20., y)] for y in (0., 8.)], ["path", "footway"],
                     surfaces=[(0, "bedrock"), (1, "grass")])
        p, q = (frpaths.profile(f, i) for i in (0, 1))
        self.assertEqual((p.kind, q.kind), ("rock", "grass"))
        self.assertLess(max(p.gain, q.gain), frpaths.GAIN["dirt"])

    def test_no_terrain_caps_under_mapped_spans_or_underpasses(self):
        f = features([[(0., 0.), (400., 0.)]], ["cycleway"], flags=[(0, "is_bridge", .2, .4),
                     (0, "is_tunnel", .6, .8)])
        idx = frpaths.index(FRAME, f)
        x = np.arange(40., 400., 40.)
        ix, _ = fast._ef.frpath_hits([idx], x, np.full_like(x, .5))
        self.assertIn(0, ix)
        self.assertIn(4, ix)
        self.assertIn(8, ix)
        self.assertNotIn(2, ix)
        self.assertNotIn(6, ix)

    def test_whole_way_layer_hint_does_not_override_mapped_ranges(self):
        f = features([[(0., n), (60., n)] for n in range(5)], ["path"] * 5,
                     levels=[(3, 1., .25, .75)])
        f.attrs["osm_layer"] = np.array([-1., 1., 0., 1., np.nan])
        f.attrs["osm_tunnel"] = np.array(["", "", "yes", "", "no"])
        for i in range(3):
            self.assertIsNone(frpaths.profile(f, i))
        self.assertIsNotNone(frpaths.profile(f, 3))
        self.assertIsNotNone(frpaths.profile(f, 4))

    def test_paint_narrow_and_road_first(self):
        f = features([[(0., y), (40., y)] for y in (0., 8., 16.)] + [[(20., -5.), (20., 21.)]],
                     ["footway", "path", "cycleway", "secondary"],
                     surfaces=[(0, "asphalt"), (1, "ground"), (2, "fine_gravel"), (3, "asphalt")],
                     flags=[(2, "is_bridge", .6, .9)])
        x, y = np.meshgrid(np.arange(42.), np.arange(-4., 23.))
        la, lo = coords(x, y)
        src = np.full(x.shape, surface.GRASS)
        src[4, 5] = surface.MUD
        out = surface.paint_roads(src, la, lo, [f], 1.)
        self.assertEqual(out[4, 10], surface.ASPHALT)
        self.assertEqual(out[4, 5], surface.MUD)
        self.assertEqual(out[7, 10], surface.GRASS)
        self.assertEqual(out[12, 10], surface.DIRT)
        self.assertEqual(out[12, 20], surface.ASPHALT)
        self.assertEqual(out[20, 10], surface.LOOSE)
        self.assertEqual(out[20, 30], surface.GRASS)

    def test_wet_water_race_bank_and_tunnel_priorities(self):
        f = features([[(0., 0.), (40., 0.)]], ["cycleway"])
        pl = planner(f)
        idx = frpaths.index(FRAME, f)
        x, y = np.arange(5., 35., 4.), np.full(8, .5)
        la, lo = coords(x, y)
        z = sloping(la, lo)
        z[1] += .7
        out = z.copy()
        out[4] -= .2
        before = out.copy()
        pl.water = lambda lat, lon: (np.arange(len(lat)) == 0, 25.)
        mask = np.arange(len(x))
        pack = grading.PlanPack([grading.Plan(np.array([[25., -5.], [25., 5.]]), np.array([10., 10.]), 2.)])
        frpaths.apply(pl, [idx], pack, x, y, la, lo, z, out, mask == 2, mask == 3)
        np.testing.assert_array_equal(before[:6], out[:6])
        self.assertLess(out[-1], z[-1])

    def test_order_duplicates_and_reentry(self):
        f = features([[(0., 0.), (40., 0.)]], ["path"])
        g = features([[(0., .7), (40., .7)]], ["cycleway"])
        pl = planner(f)
        a, b = (frpaths.index(FRAME, h) for h in (f, g))
        x, y = np.arange(1., 40.), np.full(39, .2)
        la, lo = coords(x, y)
        z = sloping(la, lo)

        def visit(cells):
            out = z.copy()
            frpaths.apply(pl, cells, grading.PlanPack([]), x, y, la, lo, z, out)
            return out
        np.testing.assert_array_equal(visit([a, b]), visit([b, a, b]))
        first = Cell()
        for key in [first] + [Cell() for _ in range(frpaths.MAX_CELLS + 1)]:
            frpaths.indexes(pl, [key])
        self.assertEqual(len(pl._path_indexes), frpaths.MAX_CELLS)
        self.assertNotIn(first, pl._path_indexes)
        np.testing.assert_array_equal(visit([a]), visit(frpaths.indexes(pl, [first])))

    def test_rebased_frame_preserves_profile_and_bridge_ownership(self):
        import geodesy
        f = features([[(5., 0.), (120., 0.)]], ["footway"], flags=[(0, "is_bridge", .3, .7)])
        origin = coords(1150., -680.)
        shifted = geodesy.EnuFrame(*origin)
        la, lo = coords([15., 60., 105.], [.5, .5, .5])
        raw = sloping(la, lo)
        outputs = []
        for frame in (FRAME, shifted):
            pl = planner(f)
            pl.frame = frame
            east, north, _ = frame.geodetic_to_enu(la, lo, 0.)
            out = raw.copy()
            cells = [frpaths.index(frame, f)]
            frpaths.apply(pl, cells, grading.PlanPack([]), east, north, la, lo, raw, out)
            outputs.append(out)
            parts = footbridges.parts(frame, [f, f], (-2048., -2048., 2048., 2048.))
            self.assertEqual(len(parts), 1)
        self.assertEqual(outputs[0][1], raw[1])
        self.assertLess(outputs[0][0], raw[0])
        self.assertLess(outputs[0][2], raw[2])
        np.testing.assert_allclose(outputs[0], outputs[1], atol=1.e-5, rtol=0.)

    def test_short_reads_retry_and_partial_indices_expire(self):
        import revisit
        f = features([[(0., 0.), (40., 0.)]], ["path"])
        pl, key = planner(f), Cell()
        pl.md.cell.side_effect = OSError("offline")
        with revisit.scope() as attempt:
            self.assertEqual(frpaths.indexes(pl, [key]), [])
        self.assertFalse(attempt.complete)
        pl.md.cell.side_effect = None

        def provisional(frame, feats):
            revisit.fault(lidar=True)
            return object()
        with mock.patch.object(frpaths, "index", side_effect=provisional):
            first = frpaths.indexes(pl, [key])
        with revisit.scope() as reused:
            self.assertEqual(frpaths.indexes(pl, [key]), first)
        self.assertFalse(reused.complete)
        with mock.patch.object(frpaths.time, "monotonic", return_value=float("inf")):
            self.assertNotEqual(frpaths.indexes(pl, [key]), first)
        self.assertEqual(pl.md.cell.call_count, 3)

    def test_each_deck_end_keeps_ground_tangent_and_crossfall(self):
        x = np.arange(0., 42., 2.)
        xy = np.column_stack((x, np.zeros_like(x)))
        z = np.where((x > 4.) & (x < 36.), 5., 12. + .04*x)
        extra = np.array([11.88, 12.03, 11.97, 13.51, 13.58, 13.62])
        road = [(np.array([[20., -8.], [20., 8.]]), 3., None)]
        deck, fall = frpaths.fitted_deck(xy, 2., z, extra, road)
        np.testing.assert_array_equal(deck[[0, -1]], z[[0, -1]])
        np.testing.assert_allclose(np.diff(deck)[[0, -1]] / 2., [.08, -.06], atol=1.e-10)
        np.testing.assert_allclose(fall[[0, -1]], [.03, -.02])
        flat = np.full_like(z, 12.)
        flat[3:-3] -= 6.
        flat_fit = frpaths.fitted_deck(xy, 2., flat, np.full(6, 12.), road)
        np.testing.assert_array_equal(flat_fit[0], np.full_like(z, 12.))
        # An approach terminates at a lane edge, beside a parallel road.
        outside = [(np.array([[39., 1.], [39., 5.]]), 1.5, None)]
        self.assertIsNotNone(frpaths.fitted_deck(xy, 2., flat, np.full(6, 12.), outside))
        z[x == 20.] = 11.
        self.assertIsNone(frpaths.fitted_deck(xy, 2., z, extra, road))

    def test_split_landing_hits_supported_corners_and_keeps_centre(self):
        xy = np.column_stack((np.arange(0., 42., 2.), np.zeros(21)))
        part = frpaths.bridge(FRAME, [], ("bridge", xy, 2., footbridges.Footbridge(None, False)))

        def ground(q):
            x, y = q.T
            return 10. - np.where((x >= 4.) & (x <= 36.), 6., 0.) + y * y * np.where(x < 20., .06, .9)

        mesh = railways._Mesh((0., 0., 0.))
        footbridges.add(mesh, [part], ground, [], (-1., -1., 41., 1.), mesh.mat(railways.CONCRETE), [])
        built = mesh.result()
        col = railways.collision_mesh(built)
        p, faces, _, materials, ids = built
        self.assertEqual({materials[i] for i in ids}, {railways.CONCRETE})
        np.testing.assert_array_equal(col[1], faces)
        self.assertEqual(len(faces), 16 * (len(xy) - 1) + 4 + 6)
        for corner in ((0., 1., 10.06), (0., -1., 10.06), (0., 0., 10.), (40., -1., 10.)):
            self.assertTrue((np.abs(p - corner) < 1.e-5).all(axis=1).any())
        self.assertLessEqual(np.abs(p[:, 1]).max(), 1. + footbridges.PARAPET_T + 1.e-6)
        a, b, c = p[faces].transpose(1, 0, 2)
        normal = np.cross(b - a, c - a)
        self.assertTrue((np.linalg.norm(normal, axis=1) > 1.e-6).all())
        heights = p[faces][:, :, 2]
        top = ((heights >= 9.95) & (heights < 10.1)).all(axis=1)
        under = ((heights >= 9.5) & (heights < 9.7)).all(axis=1)
        self.assertTrue(top.any() and under.any())
        self.assertTrue((normal[top, 2] > 0.).all())
        self.assertTrue((normal[under, 2] < 0.).all())

    def test_short_french_bridge_keeps_mapped_surface_rails_and_fitted_landings(self):
        f = features([[(241., 128.), (271., 128.)]], ["footway"],
                     flags=[(0, "is_bridge")], surfaces=[(0, "asphalt")])
        parts = footbridges.parts(FRAME, [f, f], (0., 0., 256., 256.))
        self.assertEqual(len(parts), 1)
        self.assertIsInstance(parts[0], frpaths.Bridge)
        style = parts[0][3]
        self.assertTrue(style.light)
        self.assertEqual(style.material, "bne_bridge_asphalt")

        def ground(xy):
            x, y = xy.T
            return 10. + .03*(y - 128.) - np.where((x > 245.) & (x < 267.), 7., 0.)
        seams = []
        for tile in (0, 1):
            mesh = railways.tile_mesh(FRAME, tile, 0, [f], ground)
            p, _, _, materials, ids = mesh
            self.assertTrue({style.material, footbridges.RAIL_MATERIAL} <= {materials[i] for i in ids})
            self.assertIsNotNone(railways.collision_mesh(mesh))
            world = p + np.array([256.*tile, 0., 0.])
            edges = parts[0].landing_probes.reshape(2, 3, 2)[tile, 1:]
            for corner in np.column_stack((edges, ground(edges))):
                self.assertTrue((np.abs(world - corner) < 1.e-4).all(axis=1).any())
            seams.append(np.unique(world[np.abs(world[:, 0] - 256.) < 1., 2]))
        self.assertTrue(len(seams[0]))
        np.testing.assert_allclose(seams[0], seams[1], atol=1.e-5)

    def test_tile_seam_visible_and_colliding(self):
        f = features([[(226., 128.), (286., 128.)], [(216., 122.), (226., 128.)], [(286., 128.), (298., 128.)]],
                     ["footway"]*3, flags=[(0, "is_bridge")])
        parts = footbridges.parts(FRAME, [f], (0., 0., 256., 256.))
        self.assertIsInstance(parts[0], frpaths.Bridge)
        self.assertLess(parts[0].landing_probes[0, 1], parts[0][1][0, 1] - .4)

        def ground(xy):
            x, y = xy.T
            return 12. + .02*(x - 256.) + .03*(y - 128.) - np.where((x > 232.) & (x < 280.), 7., 0.)
        vertices = []
        for tile in (0, 1):
            mesh = railways.tile_mesh(FRAME, tile, 0, [f], ground)
            col = railways.collision_mesh(mesh)
            self.assertIsNotNone(col)
            vertices.append(mesh[0] + np.array([256.*tile, 0., 0.]))
        for v in vertices:
            self.assertTrue((np.abs(v[:, 0] - 256.) < 2.).any())
        shared = np.abs(vertices[0][:, 0] - 256.) < 1.
        np.testing.assert_allclose(np.unique(vertices[0][shared, 2]),
                                   np.unique(vertices[1][np.abs(vertices[1][:, 0] - 256.) < 1., 2]), atol=1.e-5)


if __name__ == "__main__":
    unittest.main()
