"""French lit circular junctions and mapped vehicle stop lines."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import franceroads
import frroundaboutlights
import furniture
import islands
from test_roundabouts import ring_with_entries


BOX = (-110., -110., 110., 110.)


class FrenchRoundaboutLightTests(unittest.TestCase):
    def setUp(self):
        self.roads = ring_with_entries(r=16., town=False)
        fid, spec, line, lon = self.roads[-3]
        self.roads[-3] = (fid, spec._replace(oneway=True, dir=-1), line, lon)
        self.ring = islands.ring_directions(self.roads)
        self.clearance = furniture.RoadClearance([(sp.width/2, p) for _, sp, p, _ in self.roads])

    def test_one_mapped_vehicle_signal_uses_one_approach_and_one_active_head(self):
        signals = np.array([[30., 0.], [300., 300.]])
        (control,), elsewhere = frroundaboutlights.controls(self.roads, self.ring, signals)
        self.assertEqual(control.fid, 'e0')
        np.testing.assert_allclose(control.travel, [-1., 0.])
        np.testing.assert_allclose(elsewhere, [[300., 300.]])
        edges = [['in', 'end', 1], ['parallel', 'other', 1]]
        nodes = {'in': [44., 0., 0., 3.], 'end': [16., 0., 0., 3.],
                 'parallel': [44., 1., 0., 3.], 'other': [16., 1., 0., 3.]}
        row, = frroundaboutlights.active([control], edges, ['e0', 'near'], nodes, self.clearance, None)
        self.assertEqual(row['j'], 'end')
        app, = row['app']
        self.assertEqual(app[0], 'in')
        self.assertAlmostEqual(app[1], 30.)
        self.assertEqual(app[4], -1.)
        with patch.object(franceroads, 'ON', True):
            props = furniture.junction_props(self.roads, BOX, signals=signals, country='FR')
        head, = [p for p in props if p[0] in furniture.SIGNAL_HEIGHTS]
        self.assertEqual(head[1:5], app[7:11])

    def test_no_inferred_signal_or_ambiguous_parallel_binding(self):
        with patch.object(franceroads, 'ON', True):
            for signals in (None, np.zeros((0, 2))):
                props = furniture.junction_props(self.roads, BOX, signals=signals, country='FR')
                self.assertTrue(props)
                self.assertFalse(any(p[0] in furniture.SIGNAL_HEIGHTS for p in props))
        _, spec, line, lon = self.roads[-3]
        shifted = line + np.array([0., .35, 0.])
        rows = [*self.roads, ('competing', spec._replace(dir=1), shifted, lon)]
        bound, leftover = frroundaboutlights.controls(rows, self.ring, np.array([[30., .14]]))
        self.assertEqual(bound, ())
        self.assertEqual(len(leftover), 1)

    def test_two_mapped_points_on_the_same_graph_edge_have_one_controller_app(self):
        bound, _ = frroundaboutlights.controls(self.roads, self.ring, np.array([[25., 0.], [36., 0.]]))
        self.assertEqual(len(bound), 2)
        nodes = {'a': [42., 0., 0., 5.], 'b': [16., 0., 0., 5.]}
        row, = frroundaboutlights.active(bound, [['a', 'b', 1]], ['e0'], nodes, self.clearance, None)
        app, = row['app']
        self.assertEqual(app[1], 36.)

    def test_ring_lamps_follow_lit_arcs_and_mapped_posts_win(self):
        with patch.object(franceroads, 'ON', True):
            dark = furniture.place(self.roads, [], BOX, country='FR', lighting={'r0': 'no'}, buried=1.)
            rows = furniture.place(self.roads, [], BOX, country='FR', lighting={'r0': 'yes'}, buried=1.)
        self.assertFalse(any(p[0] == furniture.G_LAMP for p in dark))
        lamp, = [p for p in rows if p[0] == furniture.G_LAMP]
        self.assertGreater(np.hypot(*lamp[1:3]), 19.)
        self.assertTrue(any(p[0] == furniture.G_LENS for p in rows))
        with patch.object(franceroads, 'ON', True):
            mapped = furniture.place(self.roads, [], BOX, country='FR', lighting={'r0': 'yes'}, buried=1.,
                                     mapped_lamps=[lamp])
        self.assertEqual([p for p in mapped if p[0] == furniture.G_LAMP], [lamp])

    def test_bayonne_lit_fallback_obeys_live_no(self):
        feats = SimpleNamespace(attrs={'src_record': ['w364193920@15', 'w12@1']})
        sources = {'bayonne': (feats, 0, None), 'other': (feats, 1, None)}
        self.assertEqual(frroundaboutlights.lighting(sources, True), {'bayonne': 'yes'})
        self.assertEqual(frroundaboutlights.lighting(sources, False), {})
        feats.attrs['osm_lit'] = ['no', 'yes']
        self.assertEqual(frroundaboutlights.lighting(sources, True), {'bayonne': 'no', 'other': 'yes'})
