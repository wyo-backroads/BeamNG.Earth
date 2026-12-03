"""French wall sightlines reuse faces only with identical elevation and map inputs."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import fences
import frsignshoulder
import geodesy
import mapgeom
import signroads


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
