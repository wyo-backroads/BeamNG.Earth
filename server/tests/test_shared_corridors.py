"""Shared carriageway links, paired shoulders and rendered centre guidance."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import franceroads
import frmedians
import geodesy
import medians
import railtags
import roads
from test_france_roads import french_features
from test_fr_link_medians import FRAME, flat
from test_fr_motorway_infrastructure import site
from test_fr_urban_medians import _road
from test_roads import rules

BOX = (-180., -160., 180., 160.)


def link(fid, a, b, nodes, cls='motorway', **tags):
    spec = roads.Spec(13.1, 'paved', False, cls, oneway=False, dir=0, france=True,
                      link=True, lanes=tags.get('lanes', 2))
    points = [(a, 0.), (b, 0.)]
    f = _road('reserve', points, kind=cls, width=spec.width, oneway=False, lanes=spec.lanes)
    for key, value in tags.items():
        f.attrs[railtags.lane_attr(key)] = np.array([value])
    f.rules['connectors'] = rules([(0, node, t, t) for node, t in nodes])
    return (fid, spec, np.c_[points, [0., 0.]], 2.), (f, 0, spec)


class SharedCorridorTest(unittest.TestCase):
    def setUp(self):
        index = SimpleNamespace(codes=['FR'], codes_at=lambda pts: ['FR'] * len(pts))
        self.enterContext(patch('countrybounds.bundled', return_value=index))
        self.enterContext(patch.object(franceroads, 'ON', True))
        self.enterContext(patch('euguardrails.enabled', return_value=True))

    def test_side_access_opens_locally_without_erasing_whole_connector(self):
        original, seen = site()
        path, seen['reserve'] = link('reserve', -80., 80., [('joint', 0.), ('access', .5), ('other', 1.)])
        road = roads.Spec(6., 'paved', False, 'service')
        drive = ('drive', road, np.array([[0., 0., 0.], [0., 40., 0.]]), 2.)
        paths, shared = frmedians.context([*original[:2], path, drive], seen)
        self.assertIn('reserve', shared)
        rows = np.array(medians.tile_rows(FRAME, paths, BOX, flat, country='FR'))
        self.assertGreater((rows[:, 1] < -5).sum(), 18)
        self.assertGreater((rows[:, 1] > 5).sum(), 18)
        self.assertTrue((abs(rows[:, 1]) > 4.5).all())
        centres = [q for k, _, q in franceroads.paint(shared['reserve'], path[2]) if k['kind'] == 'centre']
        np.testing.assert_allclose(sorted(q[0, 1] for q in centres), [-.65, .65])

    def test_mixed_ids_reversed_trunk_continuation_and_tile_order(self):
        original, seen = site()
        a, seen['a'] = link('a', -80., 0., [('joint', 0.), ('join', 1.)])
        b, seen['b'] = link('b', 80., 0., [('far', 0.), ('join', 1.)], 'trunk')
        del seen['reserve']
        paths, shared = frmedians.context([*original[:2], a, b], seen)
        self.assertEqual(set(shared), {'a', 'b'})
        def rows(paths, lo, hi):
            return medians.tile_rows(FRAME, paths, (lo, -160., hi, 160.), flat, country='FR')
        full = sorted(rows(paths, -160., 160.))
        self.assertEqual(full, sorted(rows(paths[::-1], 0., 160.) + rows(paths[::-1], -160., 0.)))
        self.assertLess(np.diff(np.sort(np.asarray(full)[:, 1])).max(), 3.05)

    def test_two_plus_one_reversal_explicit_and_partial_counts(self):
        paths, seen = [], {}
        for key, a, n, count in [('a', -80., 'a', '2'), ('b', 80., 'b', '1')]:
            path, seen[key] = link(key, a, 0., [(n, 0.), ('join', 1.)], lanes=3, divider='barrier',
                                   **{'lanes:forward': count})
            paths.append(path)
        output, shared = frmedians.context(paths, seen)
        self.assertEqual(set(shared), {'a', 'b'})
        rows = np.asarray(medians.tile_rows(FRAME, output, BOX, flat, country='FR'))
        np.testing.assert_allclose(rows[:, 2], (13.1 - 1.6)/6, atol=.001)
        self.assertLess(np.diff(np.sort(rows[:, 1])).max(), 3.05)
        for _, sp in shared.items():
            self.assertEqual(frmedians.divider_offset(sp, left_hand=True), -frmedians.divider_offset(sp))

    def test_undivided_pair_of_lanes_not_enough_without_arms(self):
        path, record = link('r', -80., 80., [('a', 0.), ('b', 1.)], 'trunk')
        self.assertFalse(frmedians.context([path], {'r': record})[1])

    def test_paired_link_has_visible_inside_stripes_and_wall_clearance(self):
        frame = geodesy.EnuFrame(49.02127, 7.80967)
        f = french_features([[(-50., 100.), (550., 100.)], [(550., 104.9), (-50., 104.9)]],
                            ['motorway']*2, subclasses=[(0, 'link'), (1, 'link')])
        f.rules['oneway'] = rules([(0, 1), (1, 1)], 'float')
        f.attrs['osm_lanes'] = np.ones(2, int)
        for tile in (0, 1):
            chunks = roads.build_tile(frame, tile, 0, [f], flat, country='FR')
            lines = [np.asarray(c['n']) for c in chunks if c['m'] == franceroads.PAINT_MATERIAL and c['n']]
            edges = [p[:, 1].mean() for p in lines if np.ptp(p[:, 0]) > 230.]
            self.assertEqual(len(edges), 2)
            self.assertGreater(max(edges)-min(edges), 1.)
            self.assertAlmostEqual(sum(edges) / 2., 102.45, delta=.02)

    def test_sloping_bridge_keeps_clearance_at_other_grade(self):
        import roadpairs
        probes = np.array([[-1., 0., 1.], [0., 0., 1.], [1., 0., 1.]])
        slope = np.array([[0., -100., 0.], [0., 100., 12.]])
        self.assertFalse(roadpairs.access_hits(probes, [(slope, 3.)], 1.4).any())
        self.assertTrue(roadpairs.access_hits(probes, [(slope-[0., 0., 5.], 3.)], 1.4).all())

    def test_no_reserve_from_ambiguous_odd_lane_flow(self):
        for counts in [{}, {'lanes:forward': '2', 'lanes:backward': '2'}, {'lanes:forward': 'bad'}]:
            path, record = link('r', -80., 80., [('a', 0.), ('b', 1.)], 'trunk',
                                lanes=3, divider='barrier', **counts)
            self.assertFalse(frmedians.context([path], {'r': record})[1])

    def test_tight_pair_translates_full_lane_with_travel_direction(self):
        p = np.array([[0., 0., 0.], [60., 0., 0.]])
        for travel in (-1, 1):
            sp = frmedians.OffsetLink(8.3, 'paved', False, 'motorway', oneway=True, dir=travel,
                                      france=True, link=True, lanes=1)
            lines = franceroads.paint(sp, p)
            edges = {k['side']*travel: q[0, 1]*travel for k, _, q in lines if k['kind'] == 'edge'}
            self.assertAlmostEqual(edges[1], 1.3)
            self.assertAlmostEqual(edges[-1], -1.7)
            self.assertAlmostEqual(franceroads.paint_layout(sp)[0], edges[1] - edges[-1])
