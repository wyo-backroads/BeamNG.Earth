import unittest
from unittest.mock import patch

import numpy as np

import frbridgedecor
import geodesy
import roads
import signmesh


FRAME = geodesy.EnuFrame(*frbridgedecor.NANTUA)
BOX = (-40., -20., 40., 20.)


def bridge(fid, y, z, direction):
    spec = roads.Spec(10., 'paved', False, 'motorway', True, dir=direction)
    return fid, spec, np.array([[-50., y], [50., y]]), np.array([z, z+3.]), 0.


def parapet(y, z, direction, deck):
    outer = np.array([[-50., y], [50., y]])
    return dict(deck=deck, edge=outer, out=np.array([[0., direction], [0., direction]]),
                z=np.array([z, z+3.]), ends=[])


class FrenchBridgeDecorTest(unittest.TestCase):
    def setUp(self):
        self.roads = frbridgedecor.highways([bridge('east', 0., 100., 1), bridge('west', 15., 110., -1)])
        self.parapets = [parapet(-5.45, 100., -1, 0), parapet(5.45, 100., 1, 0),
                         parapet(9.55, 110., -1, 1), parapet(20.45, 110., 1, 1)]

    def test_sos_uses_parallel_right_kerb_at_solved_road_height(self):
        surveyed = [{'id': 100, 'point': np.array([5., -7., 0.])},
                    {'id': 101, 'point': np.array([5., 7., 0.])},
                    {'id': 102, 'point': np.array([5., .5, 0.])}]
        with patch('roadphones.nearby', return_value=surveyed):
            out = frbridgedecor.phones(FRAME, BOX, self.roads, self.parapets, {0})
        self.assertEqual(set(out), {100, 101})
        self.assertEqual(out[100][0], 'fr_sos_phone')
        self.assertTrue(np.allclose(out[100][1:4], (5., -5.38, 101.95)))
        self.assertTrue(np.allclose(out[101][1:4], (5., 5.38, 101.95)))

    def test_reference_plate_can_fit_on_inner_parapet_of_two_staggered_decks(self):
        lat, lon, _ = FRAME.enu_to_geodetic(5., 7., 0.)
        data = [[round(lon*1e7), round(lat*1e7), 'A 40', 118]]
        mesh = signmesh.Mesh()
        placed, leftover = frbridgedecor.markers(FRAME, BOX, self.roads, self.parapets, (), (), data,
                                                lambda *_: True, mesh)
        self.assertFalse(leftover)
        self.assertEqual(placed[0]['support'], 'deck-inner-parapet')
        self.assertAlmostEqual(placed[0]['pos'][1], 5.38, places=2)
        self.assertAlmostEqual(placed[0]['pos'][2], 102.49, places=2)
        self.assertTrue(mesh.t)

    def test_viaduct_name_requires_the_eastbound_source_and_mount(self):
        mesh = signmesh.Mesh()
        self.assertEqual(frbridgedecor.nantua(FRAME, BOX, self.roads, self.parapets, (), {}, mesh), [])
        placed = frbridgedecor.nantua(FRAME, BOX, self.roads, self.parapets, (), {'east': 156266182}, mesh)
        self.assertEqual(placed[0]['length_m'], 1900)
        self.assertLess(placed[0]['pos'][1], -5.45)
        self.assertAlmostEqual(placed[0]['pos'][2], 102.34)
        self.assertIn(signmesh.WINTER_GREY_INK, mesh.tm)


if __name__ == '__main__':
    unittest.main()
