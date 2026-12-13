"""Check the report against real serialized deck shapes and synthetic navigation gaps."""
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
import audit_fr_connectivity as audit
import geotiles
import roads
from test_roads import flat


class BridgeReplayTest(unittest.TestCase):
    def test_a_ground_road_under_a_missing_span_cannot_validate_the_deck(self):
        points = np.array([[-2., 0., 9.], [2., 0., 9.]])
        lower = np.array([[[-10., -10., 2.], [10., -10., 2.], [0., 10., 2.]]])
        np.testing.assert_allclose(list(audit._rays(lower, points)), [[2.], [2.]])
        graph = dict(nodes={'a': [-2., 0., 2.], 'b': [2., 0., 2.]}, edges=[['a', 'b']])
        self.assertEqual(audit._nav_errors(graph, points), [7., 7.])

    def test_serialized_collision_and_road_follow_the_same_grade(self):
        tile = geotiles.GeoBox(*geotiles.tile_of(48., 2.))
        line = np.array([[-65., 0., 20.], [65., 0., 21.]])
        ch = roads._chunk({**roads.DECK, 'deck': True}, 14., line)
        ch.update(deck=True, fixed=True, fid='real')
        bridge = SimpleNamespace(piers_in=lambda box: [], beams_in=lambda box: [])
        scene = SimpleNamespace(pads=[], chunks=[ch], ctx=[], cover=[], parapets=[], bridges=bridge, drawn=flat)
        meshes, _, digest = audit._serialize(scene, tile, flat, None)
        self.assertEqual(len(digest), 64)
        probes, _ = audit._stations(line)
        for name, mesh in meshes.items():
            self.assertTrue(all(any(abs(z-p[2]) < .03) for z, p in zip(audit._rays(mesh, probes), probes)), name)
