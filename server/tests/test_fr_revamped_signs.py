"""Sign clearance follows generated pavement independently of approach IDs."""
import unittest
from unittest.mock import Mock, patch
from types import SimpleNamespace

import numpy as np

import dem
import exitsigns
import frgantries
import frsigndecks
import frsignsurface
import grading
import pools
import revisit
import roadsurf3
import roadsys
import signroads
from test_bumps import line, spec
from test_sign_layout import FRAME, flat


class RevampedGroundTest(unittest.TestCase):
    def setUp(self):
        self.line = np.array([[-100., 0., 0.], [100., 0., 0.]])
        self.row = ('osm:w7:main', signroads.Spec(10., 'motorway', True, 1), self.line, 10.)
        self.rows = signroads.Pavements([self.row])
        self.near = exitsigns._nearest(np.zeros(2), self.rows)
        self.match = (0., self.row[0], self.near, np.array([1., 0.]), 10.)
        # The merge carries an added lane 4 m past the ordinary right shoulder.
        self.extra = np.array([[-25., -9.], [25., -9.], [25., 5.], [-25., 5.], [-25., -9.]])

    def test_auxiliary_lane_moves_only_the_affected_footing(self):
        def mount():
            return frgantries.fit_ground(FRAME, self.rows, self.match, flat, (), (-3., 3.))

        normal = mount()
        self.rows.welded = lambda at: (self.extra,)
        adapted = mount()
        self.assertAlmostEqual(normal[0][0], adapted[0][0])
        self.assertGreaterEqual(adapted[0][1], 9. + frgantries.POLE_GAP)
        self.assertGreaterEqual(adapted[3] - adapted[2], frgantries.ROAD_CLEARANCE)
        self.assertEqual([row[0] for row in self.rows], ['osm:w7:main'])
        # A bridge entering the same neighbourhood must not erase the ground check.
        combined = frsigndecks.pavements(self.rows, [{'sign_road': self.row}])
        self.assertFalse(exitsigns._clear(np.array([0., -8.]), .35, frsignsurface.outlines(combined, np.zeros(2))))

    def test_missing_neighbor_retries_then_reuses_only_bounded_outlines(self):
        surface = frsignsurface.Ground(lambda k: None, None, None)
        projected = {'outlines': [self.extra[:-1]]}
        with patch.object(roadsurf3, 'tile_surface', side_effect=[OSError('offline'), projected]) as draw:
            with revisit.scope() as read:
                self.assertEqual(surface.boundaries(FRAME, False, [0., 0.]), ())
            self.assertFalse(read.inputs_complete)
            first = surface.boundaries(FRAME, False, [0., 0.])
            self.assertIs(first, surface.boundaries(FRAME, False, [2., 2.]))
            np.testing.assert_array_equal(first[0], self.extra)
            self.assertEqual(draw.call_count, 2)
            self.assertTrue(draw.call_args.kwargs['outlines_only'])
        with patch.object(roadsurf3, 'tile_surface', return_value=None):
            for i in range(1, frsignsurface.MAX_CELLS + 5):
                surface.boundaries(FRAME, False, [i * frsignsurface.CELL_M, 0.])
        self.assertEqual(len(surface.cache), frsignsurface.MAX_CELLS)

    def test_interrupted_queries_propagate(self):
        surface = frsignsurface.Ground(None, None, None)
        for problem in (MemoryError, pools.Abandoned):
            with patch.object(roadsurf3, 'tile_surface', side_effect=problem), self.assertRaises(problem):
                surface.boundaries(FRAME, False, [0., 0.])

    def test_unavailable_neighbour_is_read_once_per_tile_and_retried_next_tile(self):
        surface = frsignsurface.Ground(None, None, None)
        with patch.object(roadsurf3, 'tile_surface', side_effect=[OSError('offline'), {'outlines': [self.extra]}]) as draw:
            with frsignsurface.sign_tile():
                for i in range(25):
                    with revisit.scope() as attempt:
                        self.assertEqual(surface.boundaries(FRAME, False, [i * 5., 0.]), ())
                    self.assertFalse(attempt.inputs_complete)
                self.assertEqual(draw.call_count, 1)
                self.assertFalse(surface.cache)
            with frsignsurface.sign_tile(), revisit.scope() as attempt:
                self.assertEqual(len(surface.boundaries(FRAME, False, [0., 0.])), 1)
            self.assertTrue(attempt.inputs_complete)
            self.assertEqual(draw.call_count, 2)

    def test_adjacent_stations_share_lane_graph_only_within_the_tile(self):
        surface = frsignsurface.Ground(None, None, None)
        seen = []

        def draw(*args, build_memo, **kwargs):
            seen.append(build_memo)
            if len(seen) == 1:
                revisit.fault(here=True)
            return {'outlines': [self.extra]}

        with patch.object(roadsurf3, 'tile_surface', side_effect=draw):
            with frsignsurface.sign_tile():
                for x in (0., frsignsurface.CELL_M):
                    with revisit.scope() as read:
                        surface.boundaries(FRAME, False, [x, 0.])
                    self.assertFalse(read.inputs_complete)
                self.assertFalse(surface.cache)
                self.assertIs(seen[0], seen[1])
            with frsignsurface.sign_tile(), revisit.scope() as read:
                surface.boundaries(FRAME, False, [0., 0.])
            self.assertTrue(read.inputs_complete)
            self.assertIsNot(seen[1], seen[2])

    def test_missing_return_and_partial_layers_do_not_stick(self):
        cell = Mock(side_effect=[None, SimpleNamespace(_bnge_fallback=True), object()])
        surface = frsignsurface.Ground(cell, None, None)

        def solve(frame, box, road_cell, *args, **kwargs):
            road_cell(1)
            return {'outlines': [self.extra]}

        with patch.object(roadsurf3, 'tile_surface', side_effect=solve):
            for complete in (False, False, True, True):
                with revisit.scope() as read:
                    surface.boundaries(FRAME, False, [0., 0.])
                self.assertEqual(read.inputs_complete, complete)
                self.assertEqual(bool(surface.cache), complete)
            self.assertEqual(cell.call_count, 3)

    def test_auxiliary_lane_under_beam_also_needs_vertical_clearance(self):
        def shoulder(lat, lon):
            _, y, _ = FRAME.geodetic_to_enu(lat, lon, 0.)
            return np.where((y < -6.) & (y > -9.), 1.2, 0.)

        self.rows.welded = lambda at: (self.extra,)
        result = frgantries.fit_ground(FRAME, self.rows, self.match, shoulder, (), (-3., 3.))
        self.assertAlmostEqual(result[3], frgantries.ROAD_CLEARANCE + 1.2, places=4)

    def test_full_frame_clears_twin_when_ordinary_arm_would_be_too_long(self):
        twin = ('osm:w8:twin', self.row[1]._replace(dir=-1), self.line+[0., 11., 0.], 10.)
        rows = signroads.Pavements([self.row, twin])
        extra = self.extra.copy()
        extra[extra[:, 1] < 0., 1] = -14.
        rows.welded = lambda at: (extra,)
        offsets, bases, z, bottom, arm = frgantries.fit_ground(FRAME, rows, self.match, flat, (), (-3., 3.))
        self.assertFalse(arm)
        self.assertLessEqual(offsets[0], -16. - frgantries.POLE_GAP)
        self.assertGreaterEqual(offsets[1], 14. + frgantries.POLE_GAP)
        self.assertLessEqual(offsets[1] - offsets[0], frgantries.MAX_SPAN)
        self.assertGreaterEqual(bottom - z, frgantries.ROAD_CLEARANCE)


class LandingRecoveryTest(unittest.TestCase):
    def test_missing_optional_landing_preserves_measured_road_and_requests_retry(self):
        parts = [(line(300., frame=FRAME), spec('motorway'))]
        landing = [(np.array([[0., 0.], [200., 0.]]), 'motorway', (), (), (), np.array([1., 0.]))]
        expected = grading.plan_roads(FRAME, parts, flat)[0]

        def partial(problem):
            attempts = iter([None, problem])

            def elev(la, lo):
                if failure := next(attempts, None):
                    raise failure
                return flat(la, lo)
            return elev

        with revisit.scope() as read:
            got = grading.plan_roads(FRAME, parts, partial(dem.DemUnavailable()), landings=landing)[0]
        self.assertFalse(read.inputs_complete)
        np.testing.assert_array_equal(got.z, expected.z)
        with self.assertRaises(pools.Abandoned):
            grading.plan_roads(FRAME, parts, partial(pools.Abandoned()), landings=landing)
        with self.assertRaises(dem.DemUnavailable):
            grading.plan_roads(FRAME, parts, Mock(side_effect=dem.DemUnavailable), landings=landing)


class RevampedDeckTest(unittest.TestCase):
    def test_banked_deck_edges_define_brackets_and_clearance(self):
        line = np.array([[-80., 0., 20.], [80., 0., 20.]])
        row = ('osm:w7:deck', signroads.Spec(10., 'motorway', True, 1, deck=True), line, 10.)
        near = exitsigns._nearest(np.zeros(2), [row])
        match = (0., row[0], near, np.array([1., 0.]), 10.)
        bridge = SimpleNamespace(cell_fn=Mock())
        deck = dict(sign_road=row, fid='deck', widths=None, w=10., bridge_id=row[0], deck=True,
                    drawn_top=frsignsurface.Deck(FRAME, bridge))
        # The true slab varies across the section, alongside a separate twin and below an overpass.
        road = np.array([[-15., -8., 20.4], [15., -8., 20.4], [15., 5., 19.8], [-15., 5., 19.8]])
        vertices = np.vstack([road, road+[0., 18., 0.], road+[0., 0., 6.]])
        tri = np.array([[0, 1, 2], [0, 2, 3]])
        faces = np.vstack([tri, tri + 4, tri + 8])
        with patch.object(roadsys, 'deck_tops', return_value=('ok', vertices, faces, 'stamp')) as top:
            poles, bases, _, bottom = frsigndecks.supports(match, [deck], 3.)
            np.testing.assert_allclose(poles, [-5.-frsigndecks.EDGE_MARGIN_M, 8.+frsigndecks.EDGE_MARGIN_M])
            np.testing.assert_allclose(bases, [19.8, 20.4])
            self.assertAlmostEqual(bottom, 20.4 + frsigndecks.CLEARANCE_M)
            self.assertEqual(frsigndecks.supports(match, [deck], 3., side=1)[1], [20.4])
            self.assertEqual(top.call_count, 1)

    def test_incomplete_slab_not_retained(self):
        surface = frsignsurface.Deck(FRAME, object())
        with patch.object(roadsys, 'deck_tops', return_value=('short', 'stamp')), revisit.scope() as read:
            self.assertIsNone(surface.section('x', np.zeros(2), np.ones(2), 0.))
        self.assertFalse(read.inputs_complete)
        self.assertFalse(surface.cache)
