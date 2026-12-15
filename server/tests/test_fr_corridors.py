"""Cross-cell paint ownership, source gaps, alignment and full pier solids."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).parent)]
from test_fr_allocated import FRAME, LINE, PLUS, MINUS, lines, paint, tagged
from test_france_roads import french_features, spec
from test_roads import flat, rules
import franceroads
import lanesections
import rampmerges
import roadmesh
import roads
import roadsmooth


class Corridors(unittest.TestCase):
    def setUp(self):
        enabled = patch.object(franceroads, 'ON', True)
        enabled.start()
        self.addCleanup(enabled.stop)

    def test_partial_copy_does_not_erase_the_intact_parent(self):
        road = french_features([[(0., 50.), (210., 50.)]], ['motorway'])
        part = french_features([[(0., 50.), (130., 50.)]], ['motorway'])
        pid = str(road.ids[0])
        child = pid + '~lanes0-650000000'
        part.ids = np.array([child], object)
        part.attrs[lanesections.PROFILE] = np.array([{'extra': 0.}], object)
        for cells in ([road, part], [part, road]):
            self.assertEqual(lanesections.replaced_roads(cells), {child})
        self.assertEqual(lanesections.replaced_roads([part]), set())
        road.clipped = np.array([True])
        self.assertEqual(lanesections.replaced_roads([road, part]), set())
        road.clipped = None
        with patch.object(franceroads, 'ON', False):
            self.assertEqual(lanesections.replaced_roads([road, part]), set())

    def test_final_paint_with_clipped_ghost_copy_and_reversed_tile_order(self):
        def road():
            f = french_features([[(0., 45.), (90., 45.), (310., 46.)]], ['motorway'], widths=[(0, 12.)])
            f.attrs['osm_lanes'] = np.array([2])
            f.rules['oneway'] = rules([(0, 1)], 'float')
            return f

        parent, ghost = road(), road()
        ghost.ids = np.array([str(parent.ids[0]) + '~lanes0-750000000'], object)
        ghost.clipped = np.ones(len(ghost), bool)
        ghost.attrs[lanesections.PROFILE] = np.array([dict(extra=0., shift=0., offset=0., phase=0.)], object)

        def ink(cells, tx):
            chunks = roads.build_tile(FRAME, tx, 0, cells, flat, country='FR', mph=False)
            return [chunk for chunk in chunks if chunk['m'] == franceroads.PAINT_MATERIAL]

        baseline = [ink([parent], i) for i in (0, 1)]
        self.assertTrue(all(baseline))
        for cells in ([parent, ghost], [ghost, parent]):
            self.assertEqual([ink(cells, i) for i in (1, 0)], baseline[::-1])

    def test_explicit_no_markings_on_motorway(self):
        for tag in ('none', 'False', '0', 'no'):
            road = spec(13., 'motorway', oneway=True, lanes=3, dir=1)
            self.assertFalse(franceroads.paint(road, LINE, {'lane_markings': tag}))

    def test_source_gap_bracketed_by_known_allocation_only(self):
        for a, b, last, expected in ((.4, .6, PLUS, 3), (.4, .6, MINUS, 2), (.1, .8, PLUS, 2)):
            f = tagged([LINE[:, :2]], [[(0., a, PLUS), (b, 1., last)]])
            centre = lines(paint(f, 0, LINE), 'centre')
            self.assertEqual(len(centre), expected)
            if expected == 3:
                for left, right in zip(centre, centre[1:]):
                    np.testing.assert_allclose(left[1][-1], right[1][0], atol=.001)

    def test_tangent_entry_side_comes_from_branch_in_both_directions(self):
        for sign in (-1, 1):
            main = np.array([[-50., 0., 0.], [150., 0., 0.]])
            slip = np.array([[0., 0., 0.], [2., 0., 0.], [8., .1, 0.], [30., 4., 0.]])
            ms = spec(13., 'motorway', oneway=True, lanes=2, dir=sign)
            ls = spec(7., 'motorway', oneway=True, lanes=1, dir=sign, link=True)
            for mirror in (-1, 1):
                q = slip * [1., mirror, 1.]
                rows = [('main', ms, main[::sign], 0.), ('link', ls, q[::sign], 0.)]
                self.assertEqual(rampmerges.connections(rows), {('main', 'link'): mirror * sign})
                q[:, 2] += 9.
                self.assertFalse(rampmerges.connections(rows))

    def test_g2_keeps_pin_and_orientation_on_a_banked_s_bend(self):
        for sign in (-1, 1):
            xy = np.array([[0., 0.], [120., 0.], [240., 18.], [360., 35.], [480., 35.]]) * [1., sign]
            f = french_features([xy], ['motorway']).localize(FRAME)
            arc = np.r_[0., np.linalg.norm(np.diff(f.en, axis=0), axis=1).cumsum()]
            p = arc[2] / arc[-1]
            f.rules['connectors'] = rules([(0, 'node', p, p)])
            saved = f.en[[0, 2, 4]].copy()
            roadsmooth.smooth(f, FRAME)
            for point in saved:
                self.assertTrue(np.any(np.all(f.en == point, axis=1)))
            self.assertGreater(len(f.en), len(xy))
            for side in (-1, 1):
                edge = roads.offset_polyline(np.c_[f.en, f.en[:, 0] * .04 + side * .16], side * 4.)
                pieces = np.diff(roads.simplify(edge, tol=roadsmooth.EDGE_TOL_M)[:, :2], axis=0)
                angles = np.diff(np.unwrap(np.arctan2(*pieces.T)))
                self.assertLess(np.max(np.abs(angles)), .025)


class Supports(unittest.TestCase):
    def test_wall_flare_and_clear_cap(self):
        # An original three-sample, 7 m centreline test passed at x=8.2.
        road = np.array([[8.2, -60., 0.], [8.2, 60., 0.]])
        pier = (0., 0., 1., 0., 10., -1., 9.)
        self.assertFalse(roadmesh.pier_clear(pier, roadmesh.pier_segments([(road, 7.)])))
        self.assertTrue(roadmesh.pier_clear(pier, roadmesh.pier_segments([(road, 3.)])))
        road[:, 0] = 0.
        road[:, 2] = 14.
        self.assertTrue(roadmesh.pier_clear(pier, roadmesh.pier_segments([(road, 3.)])))
        road[:, 2] = 0.
        self.assertFalse(roadmesh.pier_clear(pier, roadmesh.pier_segments([(road, 3.)])))

    def test_relocate_and_final_widening_veto(self):
        xy = np.array([[0., 0.], [80., 0.]])
        path = np.array([[40., -50.], [40., 50.]])
        moved = roads.pier_sites(xy, np.full(2, 10.), 8., lambda p: np.zeros(len(p)), [path], half_widths=[9.])
        self.assertEqual(len(moved), 1)
        self.assertGreater(abs(moved[0][0]-40.), 10.)
        keep = dict(fixed=True, pier_paths=[(path, 9.)])
        widened = dict(fixed=True, pier_paths=[(path, np.array([9., 18.]))])
        self.assertEqual(roadmesh._piers_clear(moved, [], [keep]), moved)
        self.assertFalse(roadmesh._piers_clear(moved, [], [widened]))
        chunk = dict(roads.DECK, deck=True, fixed=True, n=np.c_[xy, np.full(2, 10.)], w=8., fid='span')
        base = roadmesh.deck([chunk], (0., 0., 0.))
        clear = roadmesh.deck([chunk], (0., 0., 0.), moved, ground=[widened])
        for i in (0, 1):
            np.testing.assert_array_equal(base[i], clear[i])

    def test_negative_level_without_tunnel_is_kept_as_clearance_evidence(self):
        f = french_features([[(10., 10.), (110., 10.)]], ['trunk'])
        f.rules['level'] = rules([(0, -1., 0., 1.)], 'float')
        with patch.object(franceroads, 'ON', True):
            rows = list(roads.pier_underpasses(f, FRAME))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0][0][1], 'under')
            f.rules['flags'] = rules([(0, 'is_tunnel', 0., 1.)])
            self.assertFalse(list(roads.pier_underpasses(f, FRAME)))
        with patch.object(franceroads, 'ON', False):
            self.assertFalse(list(roads.pier_underpasses(f, FRAME)))


if __name__ == '__main__':
    unittest.main()
