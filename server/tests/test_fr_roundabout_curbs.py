import unittest
from unittest.mock import patch

import numpy as np

import franceroads
import frroundaboutcurbs as curbs
import frroundaboutjoins
import frontage_geometry
import islands
import roundabouts
from test_fr_roundabout_joins import split_mouth


class RoundaboutCurbTest(unittest.TestCase):
    def setUp(self):
        self.rows = split_mouth()
        self.ring = next(r for r in islands.find(self.rows) if r['round'])
        with patch.object(franceroads, 'ON', True):
            _, self.joins = frroundaboutjoins.plan(self.rows)
        self.taper = {id(self.rows[2][2]): np.array([1.75, 2.45, 1.75])}

    def plan(self, reserved=()):
        return curbs.plan(self.ring, self.rows, self.joins, {'in', 'out'},
                          roundabouts.OUTER_W, roundabouts.OUTER_H, self.taper, reserved)

    def test_mitred_curb_sweeps_from_ring_toward_split_around_a_widening(self):
        paths, road, affected = self.plan()
        self.assertEqual(affected, {'in', 'out'})
        # This corridor goes from the ring itself along the feeder, rather
        # than a disjoint block starting and stopping at the circle's edge.
        self.assertTrue(any(line[:, 0].min() < -22. and line[:, 0].max() > 37. for line in paths))
        for line in paths:
            quads = curbs._quads(line, -1, roundabouts.OUTER_W, roundabouts.OUTER_H)
            self.assertFalse(any(road.overlaps_any(quad) for quad in quads))
        for lo, hi in ((-40., 21.), (21., 55.)):
            records = list(curbs.records(paths, (lo, -50., hi, 50.), roundabouts.OUTER_W, roundabouts.OUTER_H))
            self.assertTrue(records)
            for run in records:
                self.assertTrue(run['roundabout_curb'])
                self.assertTrue(all(not cap for q, cap in zip(run['pts'][[0, -1]], run['caps'])
                                    if abs(q[0] - 21.) < 1e-6))

    def test_crossing_and_mapped_paths_reserve_their_full_width(self):
        crossing = np.array([[38., -15., 0.], [38., 15., 0.]])
        mapped = np.array([[36., -13., 0.], [49., -9., 0.]])
        reserved = [(crossing, 3.4), (mapped, 1.5)]
        paths, _, _ = self.plan(reserved)
        self.assertTrue(paths)
        blockers = frontage_geometry.Coverage((-50., -50., 60., 50.))
        for line, width in reserved:
            curbs._reserve(blockers, line, width / 2, (-50., -50., 60., 50.))
        for line in paths:
            self.assertFalse(any(blockers.overlaps_any(q) for q in
                                 curbs._quads(line, -1, roundabouts.OUTER_W, roundabouts.OUTER_H)))

    def test_existing_inferred_walk_is_trimmed_only_at_actual_overlap(self):
        _, pavement, _ = self.plan()
        line = np.array([[-2., 0., 0.], [26., -.15, 0.], [63., -.15, 0.]])
        ordinary = dict(pts=line, side=-1, w=1.5, j=(False, False), open=(True, True))
        pieces = curbs.safe_ordinary(ordinary, pavement)
        self.assertGreater(len(pieces), 1)
        np.testing.assert_array_equal(pieces[0]['pts'][0], line[0])
        np.testing.assert_array_equal(pieces[-1]['pts'][-1], line[-1])
        for piece in pieces:
            self.assertFalse(any(pavement.overlaps_any(q) for q in
                                 curbs._quads(piece['pts'], piece['side'], piece['w'], roundabouts.OUTER_H)))
