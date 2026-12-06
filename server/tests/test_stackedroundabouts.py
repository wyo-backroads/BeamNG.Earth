import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import geodesy
import roads
import stackedroundabouts


class StackedRoundaboutTest(unittest.TestCase):
    def setUp(self):
        self.ring = roads.Spec(7., 'paved', True, 'primary', True, 3., 1)
        self.two_way = roads.Spec(7., 'paved', True, 'primary', False)
        self.arcs = []
        for i in range(4):
            theta = np.linspace(i * math.pi / 2, (i + 1) * math.pi / 2, 10)
            line = np.column_stack((20 * np.cos(theta), 20 * np.sin(theta), 6. + .35 * np.sin(theta)))
            self.arcs.append((f'arc{i}', self.ring, line, 0.))
        self.cross_xy = np.column_stack((np.linspace(-27., 27., 19), np.zeros(19)))
        self.lower = [('tunnel', self.two_way, self.cross_xy, np.ones(19), 0.)]

    def test_recovers_mixed_ring_and_curb_follows_upper_road(self):
        found, flow = stackedroundabouts.find(self.arcs[2:], self.arcs[:2], self.lower)
        self.assertEqual(flow, {f'arc{i}': 1 for i in range(4)})
        self.assertEqual(len(found), 1)
        self.assertGreater(float(np.ptp(found[0]['ring'][:, 2])), .65)
        self.assertTrue(found[0]['layered'])
        self.assertTrue(np.isfinite(found[0]['rim']).all())

    def test_rejects_missing_structure_and_same_level_crossing(self):
        crossing = ('at_grade', self.two_way, np.c_[self.cross_xy, np.full(19, 6.)], 0.)
        self.assertFalse(stackedroundabouts.find(self.arcs, [], self.lower)[0])
        self.assertFalse(stackedroundabouts.find(self.arcs[2:], self.arcs[:2], [])[0])
        self.assertFalse(stackedroundabouts.find([*self.arcs[2:], crossing], self.arcs[:2], self.lower)[0])
        sparse = (*crossing[:2], crossing[2][[0, -1]], crossing[3])
        self.assertFalse(stackedroundabouts.find([*self.arcs[2:], sparse], self.arcs[:2], self.lower)[0])

    def test_planter_requires_both_tunnel_portals_beyond_the_curb(self):
        [island], _ = stackedroundabouts.find(self.arcs[2:], self.arcs[:2], self.lower)
        self.assertTrue(stackedroundabouts.covered_planter(island, self.lower))
        fid, spec, xy, z, lon = self.lower[0]
        self.assertFalse(stackedroundabouts.covered_planter(island, [(fid, spec, xy[3:], z[3:], lon)]))
        self.assertFalse(stackedroundabouts.covered_planter(island, [(fid, spec, xy[6:], z[6:], lon)]))
        self.assertTrue(stackedroundabouts.open_road_inside(island['ring'][:, :2], [xy]))
        self.assertFalse(stackedroundabouts.open_road_inside(island['ring'][:, :2], [xy + [0., 30.]]))

    def test_planter_finish_smooths_interior_keeps_vault_and_leaves_outside_untouched(self):
        [island], _ = stackedroundabouts.find(self.arcs[2:], self.arcs[:2], self.lower)
        x = np.array([0., 0., 0., 0., 23., -24.])
        y = np.array([0., 7., -7., 19., 0., 1.])
        terrain = np.array([1., 8., 2., 9., 0., 10.])
        out = stackedroundabouts.finish_planter(x, y, terrain, island, self.lower, {'tunnel': 4.8})
        self.assertGreaterEqual(out[0], 1. + 4.8 + roads.ARCH_SOIL_MIN)
        self.assertLess(out[1], 6.5)
        self.assertGreater(out[2], 5.3)
        np.testing.assert_equal(out[3:], terrain[3:])
        np.testing.assert_equal(terrain, [1., 8., 2., 9., 0., 10.])

    def test_reviewed_planter_strip_stays_inside_the_lawn(self):
        import signplacement

        frame = geodesy.EnuFrame(*stackedroundabouts.MARINES)
        theta = np.arange(64) * (2 * math.pi / 64)
        lawn = np.c_[19. * np.cos(theta), 19. * np.sin(theta), np.full(len(theta), 6.)]
        ring, _, mat, _, _ = stackedroundabouts.planter_path(frame, lawn)
        self.assertEqual(mat, stackedroundabouts.PLANTER_PATH_MAT)
        self.assertTrue(all(signplacement.inside(p[:2], lawn[:, :2]) for p in ring))
        self.assertAlmostEqual(np.linalg.norm(ring[0] - ring[1]), 3.)
        self.assertIsNone(stackedroundabouts.planter_path(frame, lawn + [0., 40., 0.]))

    def test_draped_planter_is_textured_ground_without_a_second_collider(self):
        import sidewalks

        ring = np.array([(0., 0., 0.), (5., 0., 0.), (5., 5., 0.), (0., 5., 0.)])

        def ground(x, y):
            return .03 * (x * x + y * y)

        disc = {'ring': ring, 'apex': ring.mean(0), 'h': .08, 'dome': 0., 'mat': 8, 'drape': True}
        walk = {'disc': disc, 'fid': 'island'}
        surface = sidewalks.Builder((0., 0., 0.), collision=True, ground=ground)
        surface.add_walk(walk, 1.2)
        xyz, faces, _, mat = surface.arrays()
        self.assertGreater(len(faces), 4)
        self.assertTrue(np.all(mat == 8))
        np.testing.assert_allclose(xyz[:, 2], ground(xyz[:, 0], xyz[:, 1]) + .08)
        self.assertEqual(len(surface.col.arrays()[1]), 0)
        self.assertEqual(roads.collider_boxes([walk], None), {})

    def test_does_not_snap_same_xy_endpoints_between_levels(self):
        fid, spec, line, lon = self.arcs[2]
        low_arc = (fid, spec, line - [0., 0., 5.], lon)
        self.assertFalse(stackedroundabouts.find([low_arc, self.arcs[3]], self.arcs[:2], self.lower)[0])

    def test_caps_upper_clipping_and_preserves_lower_road_and_surroundings(self):
        bridge = [('upper', self.two_way, np.array([[0., -15.], [0., 15.]]), np.full(2, 6.), 0.)]
        caps = list(stackedroundabouts.deck_crossings(bridge, self.lower))
        self.assertEqual(len(caps), 1)
        x = np.array([0., 2.8, 4.9, 12., 0.])
        y = np.array([0., 0., 0., 0., 25.])
        raw = np.array([1., 6.5, 6.5, 6.5, 6.5])
        corrected = stackedroundabouts.cap_ground(x, y, raw, caps, 1.)
        self.assertEqual(raw[1], 6.5)
        np.testing.assert_allclose(corrected[[0, 1, 3, 4]], [1., 5.84, 6.5, 6.5])
        self.assertTrue(5.84 < corrected[2] < 6.5)

    def test_ignores_nearby_parallel_or_same_level_structure(self):
        lower = self.lower
        parallel = [('upper', self.two_way, self.cross_xy + [0., 2.], np.full(19, 6.), 0.)]
        same_level = [('upper', self.two_way, self.cross_xy[:, ::-1], np.ones(19), 0.)]
        self.assertEqual(list(stackedroundabouts.deck_crossings(parallel, lower)), [])
        self.assertEqual(list(stackedroundabouts.deck_crossings(same_level, lower)), [])

    def test_shared_terrain_sample_is_independent_of_bridge_order(self):
        decks = [stackedroundabouts.DeckCap(2., np.array([[x, -10., z], [x, 10., z]]), ((x, 0., 18.),))
                 for x, z in ((-4.25, 4.), (4.25, 2.))]
        coords = np.array([0.])
        raw = np.array([10.])
        left_first = stackedroundabouts.cap_ground(coords, coords, raw, decks, 1.)
        right_first = stackedroundabouts.cap_ground(coords, coords, raw, decks[::-1], 1.)
        np.testing.assert_array_equal(left_first, right_first)

    def test_terrain_cap_stops_a_short_distance_from_the_crossing(self):
        upper = [('upper', self.two_way, np.array([[0., -58.], [0., 58.]]), np.full(2, 6.), 0.)]
        caps = list(stackedroundabouts.deck_crossings(upper, self.lower))
        z = np.full(3, 7.)
        capped = stackedroundabouts.cap_ground(np.zeros(3), np.array([0., 21.5, 58.]), z, caps, 1.)
        self.assertAlmostEqual(capped[0], 5.84)
        self.assertTrue(5.84 < capped[1] < 7.)
        self.assertEqual(capped[2], z[2])

    def test_compact_slab_clears_tunnel_vault_without_moving_deck(self):
        z = np.full(2, 5.5)
        xy = np.array([[0., -12.], [0., 12.]])
        decks = [('compact', self.two_way, xy, z, 0.),
                 ('unrelated', self.two_way, xy + [40., 0.], z, 0.)]
        depths = stackedroundabouts.deck_depth_limits(decks, self.lower, {'tunnel': 3.6})
        self.assertAlmostEqual(depths['compact'], .76)
        self.assertNotIn('unrelated', depths)
        np.testing.assert_array_equal(z, [5.5, 5.5])

    def test_uses_connected_bridge_approach_at_same_level(self):
        stub = ('stub', self.two_way, np.array([[20., 0., 6.], [25., 0., 6.]]), 0.)
        bridge = ('upper', self.two_way, np.array([[25., 0., 6.], [160., 0., 6.]]), 0.)
        disconnected = ('lower', self.two_way, np.array([[25., 0., 1.], [160., 0., 1.]]), 0.)
        got = stackedroundabouts.bridge_approaches([*self.arcs, stub], [bridge, disconnected], {'arc0': 1})
        self.assertEqual([r[0] for r in got], ['upper'])

    def test_wall_cover_and_arch_raise_survive_failed_upper_profile(self):
        frame = geodesy.EnuFrame(43.5, -1.5)
        lat, lon, _ = frame.enu_to_geodetic(np.array([[0., 12.]]), np.array([[0., 0.]]), 0.)
        tunnel = SimpleNamespace(parts=lambda *_: self.lower, heights={'tunnel': 3.6}, mouths={})
        upper = [('upper', self.two_way, np.array([[0., -12.], [0., 12.]]), np.full(2, 5.), 0.)]
        with patch('mapcells.cells_for_bbox', return_value=[]):
            cleared = roads._block_arch_raise(
                tunnel, None, frame, lat, lon, np.full((1, 2), 6.), (-16., -16., 16., 16.),
                bridges=lambda: SimpleNamespace(parts=lambda *_: upper))
            with patch('revisit.fault'):
                failed = roads._block_arch_raise(
                    tunnel, None, frame, lat, lon, np.zeros((1, 2)), (-16., -16., 16., 16.),
                    bridges=lambda: SimpleNamespace(parts=lambda *_: self._failed_bridge()))
        self.assertAlmostEqual(cleared[0, 0], 5.2)
        np.testing.assert_allclose(failed, [[5.2, 5.2]], atol=1e-6)

    @staticmethod
    def _failed_bridge():
        raise OSError('offline')


if __name__ == '__main__':
    unittest.main()
