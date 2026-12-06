"""French wall sightlines reuse faces only with identical elevation and map inputs."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import fences
import frsignshoulder
import geodesy
import mapgeom
import signplacement
import signroads


class RockClearanceTest(unittest.TestCase):
    def test_a_rotated_cliff_blocks_the_sign_face_and_the_driving_view(self):
        obstacles = signplacement.Context()
        obstacles.add_rocks([["cliff", 0., 0., 0., 90., 1., 2.90, .3]])
        self.assertFalse(obstacles.clear((0., 4.8)))
        self.assertFalse(obstacles.post((1.9, 3.5), (1., 0.), 1.7, [(-10., 3.5)]))
        self.assertTrue(obstacles.post((1.9, 7.5), (1., 0.), 1.7, [(-10., 7.5)]))
        obstacles.add_rocks([["talus_face_a41400", 21., 0., 0., 0., 1., 1.2, .2]])
        self.assertFalse(obstacles.clear((22., 1.)))
        self.assertFalse(obstacles.clear((0., 4.8)))
        self.assertTrue(obstacles.clear((25., 0.)))

    def test_streamed_roadside_sign_rejects_a_steep_cut_behind_its_face(self):
        frame = geodesy.EnuFrame(46.14458, 5.63152)
        road, centre, travel = (0., 0.), (8., 0.), (0., 1.)

        def ground(lat, lon):
            x, y, _ = frame.geodetic_to_enu(lat, lon, 0.)
            z = 400. + 2.4 * np.maximum(x - 9.2, 0.)
            return frame.enu_to_geodetic(x, y, z)[2]

        with patch("roads.CLIFF_WALLS_ON", True):
            self.assertIsNone(frsignshoulder.supports(frame, ground, road, centre, travel, 2., (.0,)))
            self.assertIsNotNone(frsignshoulder.supports(frame, ground, road, (6.5, 0.), travel, 2., (.0,)))


class NoiseSightTest(unittest.TestCase):
    def test_wall_reuse_checks_terrain_decks_and_infrastructure(self):
        frame = geodesy.EnuFrame(50.963, 1.905)
        lat, lon, _ = frame.enu_to_geodetic(np.array([12., 12.]), np.array([8., 70.]), 0.)
        coords = np.c_[lon, lat]

        def features():
            rows = mapgeom.build('infrastructure', np.array(['wall']), [(mapgeom.LINE, [[coords]])])
            rows.attrs['class'] = np.array(['noise_barrier'])
            return rows

        cell = SimpleNamespace(layers={'infrastructure': features()})
        md = SimpleNamespace(cell=lambda *_args, **_kwargs: cell)
        pavements = signroads.Pavements()

        def walls(height, deck_z=5.):
            elevation = lambda lat, lon: np.full_like(lat, height)
            decks = [{'n': np.array([[12., 8., deck_z], [12., 70., deck_z]]), 'w': 7.}]
            return frsignshoulder.NoiseSight(frame, elevation, md, decks)._walls((0, 0), pavements)

        with patch.object(fences, 'rows', wraps=fences.rows) as render:
            before = walls(0.)
            self.assertTrue(len(before[0]))
            self.assertIs(walls(0.), before)
            self.assertEqual(render.call_count, 1)
            raised = walls(1.)
            self.assertGreater(np.min(raised[2]), np.min(before[2]))
            self.assertEqual(render.call_count, 2)
            self.assertIsNot(walls(1., deck_z=6.), raised)
            self.assertEqual(render.call_count, 3)
            cell.layers['infrastructure'] = features()
            walls(1., deck_z=6.)
            self.assertEqual(render.call_count, 4)
