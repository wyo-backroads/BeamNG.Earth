"""French crossings and cycleway entries use the paved, directed site."""
import unittest

import numpy as np

import frstreetsigns
import roads
import signmesh
from test_roads import FRAME, features, rules


class FrenchStreetSignTest(unittest.TestCase):
    BOX = (-40., -25., 40., 45.)

    def setUp(self):
        self.street = ('street', roads.Spec(6., 'paved', True, 'tertiary', False),
                       np.array([[-80., 0., 0.], [80., 0., 0.]]), 0.)
        self.crosswalk = dict(a=(9., -3., 0.), b=(9., 3., 0.), w=3.)

    def signs(self, crosswalks=(), cells=(), street=None, **opts):
        mesh = signmesh.Mesh()
        placed = frstreetsigns.add(FRAME, [street or self.street], cells, crosswalks, self.BOX, mesh,
                                   country_at=lambda *_: 'FR', **opts)
        self.assertEqual(bool(mesh.t), bool(placed))
        return placed

    def test_crosswalk_signs_follow_each_real_traffic_direction(self):
        a, b = self.signs([self.crosswalk, self.crosswalk])
        self.assertEqual([s['code'] for s in (a, b)], ['C20a', 'C20a'])
        self.assertTrue(a['into'][0] < -.99 and a['pos'][0] > 9. and a['pos'][1] > 3.)
        self.assertTrue(b['into'][0] > .99 and b['pos'][0] < 9. and b['pos'][1] < -3.)
        one_way = (self.street[0], self.street[1]._replace(oneway=True, dir=1), *self.street[2:])
        east, = self.signs([self.crosswalk], street=one_way)
        self.assertAlmostEqual(east['into'][0], 1.)

    def test_signalized_or_unpainted_crossings_do_not_get_a_post(self):
        self.assertFalse(self.signs([self.crosswalk], signals=[[9., 4.]]))
        self.assertFalse(self.signs([dict(self.crosswalk, stop=True), dict(self.crosswalk, paint=False)]))
        retained = frstreetsigns.marked_crosswalks([self.street], [(9., 0.)], [self.crosswalk], self.BOX)
        self.assertEqual(retained, [])
        new, = frstreetsigns.marked_crosswalks([self.street], [(9., 0.)], [], self.BOX)
        self.assertEqual(len(self.signs([new])), 2)

    def test_cycleway_sign_is_a_single_public_entry_and_faces_riders(self):
        path = features([[(0., 0.), (0., 9.), (0., 34.)]], ['cycleway'])
        path.rules['oneway'] = rules([(0, 1.)], 'float')
        only, = self.signs(cells=[path, path])
        self.assertEqual(only['code'], 'C113')
        self.assertGreater(only['into'][1], .99)
        self.assertGreater(only['pos'][1], 3.4)
        path.attrs['osm_bicycle'] = np.array(['private'])
        self.assertFalse(self.signs(cells=[path]))

    def test_painted_infrastructure_isnt_inferred_from_an_ordinary_path(self):
        path = features([[(0., 0.), (0., 34.)]], ['footway'])
        self.assertFalse(self.signs(cells=[path]))
