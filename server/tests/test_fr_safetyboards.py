"""French safety-board route, priority, and tile ownership checks."""

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import frsafetyboards as safety
import geodesy
import signplacement


def country(*xy):
    return "FR"


class SafetyBoardsTest(unittest.TestCase):
    def setUp(self):
        self.frame = geodesy.EnuFrame(48.51, 1.755)
        self.spec = SimpleNamespace(cls="motorway", kind="paved", oneway=True,
                                    dir=1, link=False, width=13.0)

    def test_official_corridor_sequence_carries_across_road_tile_edges(self):
        sites = safety.CORRIDORS[0]
        x, y, z = self.frame.geodetic_to_enu(*np.array(sites)[:, :2].T, 0.0)
        road = [("mainline", self.spec, np.c_[x, y, z], 1.75)]
        rows = safety.place(self.frame, road, (-1000., -1000., 1000., 1000.), country)
        self.assertEqual([row[0] for row in rows], list(safety.CORRIDOR_MODELS))
        np.testing.assert_allclose(np.linalg.norm(np.diff(np.array([r[1:3] for r in rows]), axis=0), axis=1), 300, atol=1.5)
        split = float((x[0] + x[1]) / 2)
        a = safety.place(self.frame, road, (split, -1000., 1000., 1000.), country)
        b = safety.place(self.frame, road, (-1000., -1000., split, 1000.), country)
        self.assertEqual(a + b, rows)
        self.spec.dir = -1
        self.assertEqual(safety.place(self.frame, road, (-1000., -1000., 1000., 1000.), country), [])

    def test_a7_and_a10_reviewed_corridors_use_native_placement(self):
        for route, sites in zip(('A7', 'A10'), safety.CORRIDORS[-2:]):
            with self.subTest(route=route):
                frame = geodesy.EnuFrame(*sites[0][:2])
                x, y, z = frame.geodetic_to_enu(*np.array(sites)[:, :2].T, 0.0)
                road = [(route, self.spec, np.c_[x, y, z], 1.75)]
                rows = safety.place(frame, road, (-1000., -1000., 1000., 1000.), country)
                self.assertEqual([row[0] for row in rows], list(safety.CORRIDOR_MODELS))
                np.testing.assert_allclose(np.linalg.norm(np.diff(np.array([r[1:3] for r in rows]), axis=0), axis=1),
                                           300, atol=1.5)

    def test_reviewed_a11_rain_station_still_requires_explicit_speed(self):
        lat, lon, bearing = safety.RAIN_SITES[0]
        frame = geodesy.EnuFrame(lat, lon)
        angle = np.deg2rad(bearing)
        endpoints = np.outer([-100., 100.], [np.sin(angle), np.cos(angle), 0.])
        roads = [('A11', self.spec, endpoints, lon)]
        box = (-150., -150., 150., 150.)
        self.assertEqual(safety.place(frame, roads, box, country), [])
        rows = safety.place(frame, roads, box, country, speed_130=lambda fid: fid == 'A11')
        self.assertEqual([row[0] for row in rows], [safety.RAIN_MODEL])

    def test_board_yields_to_an_occupied_shoulder_and_requires_explicit_speed(self):
        rows = [("mainline", self.spec, np.array([[-100., 100., 0.], [100., 100., 0.]]), 1.75)]
        area = (-150., 50., 150., 150.)
        seed = (safety.RAIN_MODEL, np.array([0., 100.]), np.array([1., 0.]), {"mainline"})
        with patch.object(safety, "_sites", return_value=[seed]):
            self.assertEqual(safety.place(self.frame, rows, area, country), [])
            verified = safety.place(self.frame, rows, area, country, speed_130=lambda fid: True)
            self.assertEqual(len(verified), 1)
            self.assertEqual(verified[0][4], -90.)
            building = signplacement.Context([[(-10., 65.), (10., 65.), (10., 92.), (-10., 92.)]])
            self.assertEqual(safety.place(self.frame, rows, area, country, obstacles=building,
                                          speed_130=lambda fid: True), [])
            self.assertEqual(safety.place(self.frame, rows, area, country, occupied=verified,
                                          speed_130=lambda fid: True), [])

    def test_speed_annotation_must_cover_the_whole_feature_at_130(self):
        table = SimpleNamespace(rows=lambda i: [0, 1], start=[0., .5], end=[.5, 1.], value=[130, 130])
        self.assertTrue(safety.explicit_130(table, 0))
        table.end[1] = .9
        self.assertFalse(safety.explicit_130(table, 0))
        table.end[1], table.value[1] = 1., 110
        self.assertFalse(safety.explicit_130(table, 0))
        self.assertFalse(safety.explicit_130(None, 0))


if __name__ == "__main__":
    unittest.main()
