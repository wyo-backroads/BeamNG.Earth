"""C208 matches a directed mainline class transition, including at sign-tile boundaries."""

import unittest
from unittest.mock import patch

import numpy as np

import frhighwaysigns
import frmotorwayexit as end
import signmesh
from test_fr_motorway_entry import FRAME, fixture, row


BOX = (-80., -20., 30., 30.)
MAIN = row('motorway', 'motorway', [(-110., 0.), (0., 0.)], 'start', 'boundary')
TRUNK = row('national-road', 'trunk', [(0., 0.), (80., 0.)], 'boundary', 'after')


def place(rows, box=BOX, chunks=(), occupied=(), country='FR', left_hand=False):
    features, context = fixture(rows)
    with patch('euguardrails.country_at', return_value=country):
        return end.placements(FRAME, context, features, box, lambda lat, _: np.zeros_like(lat),
                              chunks=chunks, left_hand=left_hand, occupied=occupied)


class MotorwayExitTest(unittest.TestCase):
    def test_end_face_near_boundary_uses_printed_red_diagonal_and_one_tile(self):
        sign, = place([MAIN, TRUNK])
        self.assertEqual(sign['kind'], 'motorway_exit')
        self.assertEqual(sign['id'], ('boundary', 'motorway', 'national-road'))
        np.testing.assert_allclose(sign['road_point'], [-2., 0.], atol=.003)
        np.testing.assert_allclose(sign['travel'], [1., 0.], atol=.003)
        self.assertLess(sign['centre'][1], -5.)

        right = (-5., -20., 30., 30.)
        left = (-80., -20., -5., 30.)
        self.assertEqual(place([MAIN, TRUNK], left), [])
        owner, = place([TRUNK, MAIN], right)
        np.testing.assert_allclose(owner['centre'], sign['centre'], atol=.001)

        vertices, triangles, _, _, ink = end.mesh([sign], (0., 0., 0.))
        self.assertTrue({frhighwaysigns.BLUE, signmesh.print_ink(signmesh.WHITE), signmesh.METAL} <= set(ink))
        slash = vertices[triangles[ink == signmesh.print_ink(signmesh.RED)]]
        self.assertEqual(len(slash), 2)
        self.assertTrue(np.all(np.cross(slash[:, 1]-slash[:, 0], slash[:, 2]-slash[:, 0])[:, 0] < 0.))
        self.assertLess(vertices[:, 2].min(), sign['centre'][2]-.25)

    def test_avoids_deck_and_other_sign_at_transition(self):
        span = {'deck': True, 'n': [[-12., 0., 5.], [6., 0., 5.]], 'w': 16.}
        sign, = place([MAIN, TRUNK], chunks=(span,))
        self.assertLess(sign['road_point'][0], -12.)
        shifted, = place([MAIN, TRUNK], chunks=(span,), occupied=(sign,))
        self.assertLess(shifted['road_point'][0], sign['road_point'][0]-3.)

    def test_no_entrance_ramp_unconnected_street_or_motorway_fork(self):
        opposite = (*TRUNK[:4], -1, False)
        ramp = (*MAIN[:5], True)
        through = row('through', 'motorway', [(0., 0.), (0., 85.)], 'boundary', 'through')
        passing = row('passing', 'primary', [(0., 0.), (80., 0.)], 'other-node', 'after')
        for rows in ([MAIN, opposite], [ramp, TRUNK], [MAIN, passing], [MAIN, TRUNK, through]):
            self.assertEqual(place(rows), [])
        self.assertEqual(place([MAIN, TRUNK], country='BE'), [])
        self.assertEqual(place([MAIN, TRUNK], left_hand=True), [])


if __name__ == '__main__':
    unittest.main()
