import unittest
from types import SimpleNamespace

import numpy as np

import geodesy
import roadmesh
import roads
import tunnelapproaches


class TunnelApproachTest(unittest.TestCase):
    def test_clearance_holds_pavement_and_keeps_cover_and_surrounding_land(self):
        line = np.array([[0., 0., 1.], [64., 0., 1.]])
        x = np.array([-2., 8., 8., 8., 8., 65.])
        y = np.array([0., 0., 5.8, 10., 2., 0.])
        z = np.array([5., 4., 4., 4., .5, 5.])
        out = tunnelapproaches.clear_ground(x, y, z, [(4., line)], 2.)
        np.testing.assert_allclose(out, [5., 1.015, 1.015, 4., .5, 5.])

    def test_upper_pavement_gets_its_original_height_and_separate_wall(self):
        left = np.column_stack((np.arange(65.), np.zeros(65), np.ones(65)))
        upper = left + np.array([0., 7.1, 4.])
        sp = roads.Spec(7., 'paved', True, 'secondary', False)
        parts, walls = tunnelapproaches.upper_supports([(4., left)], [(sp, upper)], (-1., -20., 70., 20.), 2.)
        self.assertEqual(len(parts), 1)
        self.assertTrue(walls)
        np.testing.assert_allclose(parts[0]['deck_z'], 5.)
        self.assertGreater(np.min(parts[0]['xy'][:, 1]), 4.35)
        self.assertTrue(all(np.min(w['base'][:, 1]) >= 4.15 for w in walls))
        self.assertIsNotNone(roadmesh.deck(parts, (0., 0., 0.)))
        self.assertIsNotNone(roadmesh.tunnel([], (0., 0., 0.), walls=walls))
        high_mark = np.array([[4., 7.1, 5.], [12., 7.1, 5.]])
        lower_mark = high_mark - [0., 4., 4.]
        self.assertTrue(all(fixed for _, fixed in tunnelapproaches.marking_runs(high_mark, parts)))
        self.assertFalse(any(fixed for _, fixed in tunnelapproaches.marking_runs(lower_mark, parts)))
        look = {**roads.CENTRE, 'm': 'line_white'}
        overlay = tunnelapproaches.deck_marking(look, .12, high_mark)
        self.assertIsNone(roadmesh.deck([overlay], (0., 0., 0.)))
        frame = geodesy.EnuFrame(43.5, -1.48)
        drawn = roadmesh.build(frame, [*parts, overlay], lambda lat, lon: np.ones(np.shape(lat)), (0., 0., 0.))
        self.assertIn(look['m'], drawn[3])

    def test_only_vertically_separate_corners_release_a_mouth_hole(self):
        frame = geodesy.EnuFrame(43.5, -1.48)
        low = roads.Spec(8., 'paved', True, 'secondary', False)
        xy = np.array([[0., 0.], [30., 0.]])
        parts = [('bore', low, xy, np.ones(2), 0.)]
        profile = SimpleNamespace(heights={'bore': 3.6}, mouths={})
        road = [('ramp', 2., np.array([[0., -5.], [25., -5.]]))]
        marginal = [(0, 0, (1., -3.3), (2., -2.3))]
        for surface, expected in ((5.5, True), (1.1, False)):
            mask = np.zeros((1, 1), bool)
            tunnelapproaches.retain_mouth_holes(
                mask, marginal, parts, profile, road, frame, 2., lambda lat, lon: np.full(len(lat), surface))
            self.assertEqual(bool(mask[0, 0]), expected)

    def test_a_crossing_cannot_be_mistaken_for_a_side_terrace(self):
        lower = np.array([[0., 0., 1.], [60., 0., 1.]])
        upper = np.column_stack((np.full(20, 12.), np.linspace(-9., 9., 20), np.full(20, 5.)))
        sp = roads.Spec(7., 'paved', True, 'secondary', False)
        road = [(sp, upper)]
        self.assertEqual(tunnelapproaches.upper_supports([(4., lower)], road, (-1., -25., 70., 25.), 2.), ([], []))
        guarded = tunnelapproaches.crossing_roads([(4., lower)], road)
        self.assertEqual(len(guarded), 1)
        height = tunnelapproaches.clear_ground(np.array([12., 20.]), np.zeros(2), np.full(2, 5.),
                                               [(4., lower)], 2., guarded)
        np.testing.assert_allclose(height, [5., 1.015])
