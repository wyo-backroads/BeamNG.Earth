"""Delivery checks for the common roadside register and positioning pass."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import frpanelmesh
import frpanels
import signmesh
import signpanels


LINE = np.array([[0., -500., 0.], [0., 500., 0.]])
ROAD = [('abc', SimpleNamespace(width=8.), LINE, 0)]
BOX = (-50., -150., 50., 150.)


def event(code, **kw):
    return signpanels.Event(code, code, LINE, 500., 8., 'test', **kw)


class TestPanels(unittest.TestCase):
    def fit(self, *events, box=BOX, country='FR', bands=None, **kwargs):
        self.mesh = signmesh.Mesh(bands=bands)
        self.audit = []
        return frpanels.place(events, ROAD, box, self.mesh, country_at=lambda *p: country,
                              audit=self.audit, **kwargs)

    def test_country_profile_follows_catalogue_only_with_road_details(self):
        import euguardrails
        import frrestrictionevents
        import poleprofiles
        with patch.object(euguardrails, 'enabled', return_value=True):
            original = poleprofiles.geographic_profile('europe')
            with patch.object(frrestrictionevents, 'version', return_value='other-snapshot'):
                self.assertNotEqual(original, poleprofiles.geographic_profile('europe'))
        with patch.object(euguardrails, 'enabled', return_value=False):
            with patch.object(frpanels, 'version', side_effect=AssertionError('unexpected lookup')):
                self.assertNotEqual(original, poleprofiles.geographic_profile('europe'))

    def test_unequal_stack(self):
        w, h, (a, b, c) = signpanels.stack([(1., .8), (1.1, .25), (.9, .4)], .065)
        self.assertEqual(w, 1.1)
        self.assertAlmostEqual(h, 1.58)
        self.assertAlmostEqual(c, .2)
        self.assertAlmostEqual(a-.4-b-.125, .065)
        self.assertAlmostEqual(b-.125-c-.2, .065)
        for bad in ([], [(-1., .75)], [(1., np.nan)]):
            with self.assertRaises(ValueError):
                signpanels.stack(bad, .02)

    def test_position_and_extent_after_move(self):
        blocked = SimpleNamespace(intersects=lambda q, radius: abs(q[1]) < 2.)
        for kind, metres, label in [('M1', 200., '204 m'), ('M2', 10000., '10 km')]:
            sign = event('A16', value=5, fast=True, shift=16., plate=(kind, metres))
            row, = self.fit(sign, bands=blocked)
            self.assertAlmostEqual(row['station'], 496.)
            self.assertEqual(row['plate'], [kind, label])
            self.assertGreater(row['pos'][0], 4.)
            self.assertEqual(row['into'], [0., 1.])
        self.assertEqual(signpanels.metric_text(1500.), '1,5 km')

    def test_passing_lane_extent_is_independent_of_the_advance_station(self):
        e = event('C29B', plate=('M2', 900.), shift=12., fast=True)
        blocked = SimpleNamespace(intersects=lambda q, radius: abs(q[1]) < 2.)
        row, = self.fit(e, bands=blocked)
        self.assertEqual(row['codes'], ['C29B'])
        self.assertNotEqual(row['station'], e.station)
        self.assertEqual(row['plate'], ['M2', '900 m'])
        self.assertTrue(self.mesh.t)
        self.assertFalse(self.fit(e, country='BE'))

    def test_short_remaining_approach(self):
        # No shifted support can accidentally cross the start of the event.
        e = event('A16', value=7, shift=16., plate=('M1', 3.))
        for s, d, *_ in signpanels.stations(e, 35.):
            self.assertLess(s, 503.)
            self.assertAlmostEqual(d+s, 503.)

    def test_one_owner_on_fallback(self):
        e = event('C28', value=(3, 2, 'right'), shift=9., plate=('M1', 200.), fast=True)
        blocked = SimpleNamespace(intersects=lambda q, radius: abs(q[1]) < 1.)
        boxes = [(-50.,-128.,50.,-1.), (-50.,-1.,50.,128.)]
        for order in (boxes, boxes[::-1]):
            rows = [r for box in order for r in self.fit(e, box=box, bands=blocked)]
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]['plate'], ['M1', '196 m'])

    def test_both_priority_controls_or_neither(self):
        a = event('B15', group='pass')
        b = signpanels.Event('b', 'C18', LINE[::-1], 450., 8., 'test', group='pass')
        self.assertFalse(self.fit(a))
        self.assertEqual(len(self.fit(a, b)), 2)
        self.assertFalse(self.fit(a, b, bands=SimpleNamespace(intersects=lambda q,r: q[0]<0.)))
        self.assertFalse(self.mesh.t)
        with patch.object(signmesh, 'MAX_VERTICES', 12):
            self.assertFalse(self.fit(a, b))
            self.assertFalse(self.mesh.p)

    def test_existing_reserved_foreign_steep(self):
        e = event('B2A')
        self.assertFalse(self.fit(e, country='SE'))
        self.assertFalse(self.fit(e, ground=lambda x,y: np.full_like(x, -10.)))
        row, = self.fit(e, e)
        self.assertFalse(self.fit(e, records=[row]))
        self.assertEqual(row['source'], 'test')

    def test_register_geometry(self):
        for e in (event('A13B', lower='A3'), event('B2B'), event('B33', value=30),
                  event('B6A1', plate=('M8A', None)), event('A1D', plate=('M2', 3120.))):
            with self.subTest(e.code):
                row, = self.fit(e)
                self.assertTrue(np.isfinite(self.mesh.p).all())
                self.assertLess(np.max(self.mesh.t), len(self.mesh.p))
                self.assertAlmostEqual(np.min(np.asarray(self.mesh.p)[:, 2]), -.13)
                self.assertEqual(row['height'], frpanelmesh.layout(e)[1])
