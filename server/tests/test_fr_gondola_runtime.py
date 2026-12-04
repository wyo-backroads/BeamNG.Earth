import unittest
from unittest.mock import patch

import numpy as np

import frgondolamesh
import frgondolas
import geotiles


class GondolaRuntimeTest(unittest.TestCase):
    def setUp(self):
        self.frame = geotiles.WorldFrame(45.93, 6.88)
        xy = np.array([[0., 0.], [0., 115.], [8., 230.], [24., 345.]])
        ll = frgondolas._latlon(self.frame, xy)
        points = [[round(lat * 1.e7), round(lon * 1.e7), kind]
                  for (lat, lon), kind in zip(ll, ('s', 'p', 'p', 's'))]
        self.catalogue = ('test-version', *frgondolas._index([{'id': 56, 'points': points}]))
        self.enterContext(patch.object(frgondolas, '_catalogue', return_value=self.catalogue))
        self.enterContext(patch.object(frgondolas.franceroads, 'ON', True))

    def flat(self, lat, lon):
        return np.zeros_like(lat, dtype=float)

    def ridge(self, lat, lon):
        x, y, _ = geotiles.geodetic_to_world(self.frame, lat, lon, 0.)
        return 27. * np.maximum(0., 1. - abs(y - 172.) / 33.)

    def test_cache_token_is_local_and_disabled_with_french_scenery(self):
        box = (-50., -30., 50., 370.)
        self.assertEqual(frgondolas.cache_parts(self.frame, box), ('fr-gondolas-v1', 'test-version'))
        self.assertEqual(frgondolas.cache_parts(self.frame, (6000., 6000., 6100., 6100.)), ())
        with patch.object(frgondolas.franceroads, 'ON', False):
            self.assertEqual(frgondolas.cache_parts(self.frame, box), ())
            self.assertIsNone(frgondolas.tile(self.frame, box, self.flat))

    def test_ridge_raises_towers_and_shared_junctions_are_identical(self):
        full = (-50., -30., 50., 370.)
        half_a = (-50., -30., 50., 175.)
        half_b = (-50., 175., 50., 370.)

        def capture(*boxes):
            segments = []
            towers = []

            def line(mesh, xyz, radius):
                segments.extend(zip(map(tuple, xyz[:-1]), map(tuple, xyz[1:])))

            def tower(mesh, xyz, head_z, forward):
                towers.append((xyz, head_z))

            with (patch.object(frgondolamesh, 'cable', side_effect=line),
                  patch.object(frgondolamesh, 'pylon', side_effect=tower)):
                for box in boxes:
                    frgondolas.tile(self.frame, box, self.ridge)
            return segments, towers

        segments, towers = capture(full)
        divided, divided_towers = capture(half_a, half_b)
        self.assertGreater(len(segments), 80)
        self.assertCountEqual(segments, divided)
        self.assertCountEqual(towers, divided_towers)
        self.assertEqual(len(towers), 2)
        for base, top in towers:
            self.assertGreater(top - base[2], 27.)
            self.assertLessEqual(top - base[2], frgondolas.MAX_PYLON_ROPE_M)
        for a, b in segments:
            xyz = np.array([a, b])
            ll = frgondolas._latlon(self.frame, xyz[:, :2])
            ground = frgondolas._world(self.frame, ll, self.ridge(*ll.T))[:, 2]
            self.assertTrue((xyz[:, 2] >= ground + frgondolas.MIN_CLEAR_M - .01).all())

    def test_existing_station_blocks_shell_but_allows_a_portal(self):
        def clear(polygon):
            return polygon[:, 1].min() > 15.

        with (patch.object(frgondolamesh, 'station', wraps=frgondolamesh.station) as station,
              patch.object(frgondolamesh, 'portal', wraps=frgondolamesh.portal) as portal):
            mesh = frgondolas.tile(self.frame, (-50., -30., 50., 50.), self.flat, clear=clear)
        self.assertIsNotNone(mesh)
        station.assert_not_called()
        portal.assert_called_once()
        _, base, _ = portal.call_args.args
        self.assertAlmostEqual(base[1], 14., places=2)
        self.assertLess(portal.call_args.kwargs['head_z'] - base[2], frgondolamesh.PORTAL_MAX_ROPE_M)


if __name__ == '__main__':
    unittest.main()
