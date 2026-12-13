"""Grounded concrete separation on French motorway connectors, including the Forest output."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import euguardrails
import franceroads
import frmedians
import guardrails
import medians
import poleprofiles
import roads
from test_fr_urban_medians import FRAME, _road
from test_roads import flat, rules

BOX = (-160., -160., 160., 160.)


def pair(spacing=6.4, opposite=True):
    a = roads.Spec(8.3, 'paved', False, 'motorway', oneway=True, dir=1, link=True, lanes=1, france=True)
    p = np.array([[-160., 0., 0.], [160., 0., 0.]])
    return [('a', a, p, 2.), ('b', a._replace(dir=-1 if opposite else 1), p + [0., spacing, 0.], 2.)]


def rows(paths, box=BOX, country='FR', **kw):
    return medians.tile_rows(FRAME, paths, box, flat, country=country, **kw)


class ConnectorTest(unittest.TestCase):
    def setUp(self):
        index = SimpleNamespace(codes=[None, 'FR'], codes_at=lambda pts: ['FR'] * len(pts))
        self.enterContext(patch('countrybounds.bundled', return_value=index))
        self.enterContext(patch.object(franceroads, 'ON', True))
        self.enterContext(patch.object(euguardrails, 'enabled', return_value=True))

    def test_curve_and_seams(self):
        paths = []
        phi = np.linspace(-1.45, 1.45, 120)
        for (fid, sp, _, lon), radius in zip(pair(), (48., 41.5)):
            path = np.c_[radius*np.cos(phi), radius*np.sin(phi), np.zeros_like(phi)]
            paths.append((fid, sp, path, lon))
        def bank(xy):
            return .035 * xy[:, 1] + .05 * xy[:, 0]
        actual = rows(paths, french_ground=bank)
        self.assertGreater(len(actual), 40)
        self.assertEqual({r[0] for r in actual}, {guardrails.G_JERSEY, guardrails.G_JERSEY_END})
        self.assertEqual(sorted(actual), sorted(rows(paths[::-1], french_ground=bank)))
        split = [row for y in (-160., 0.) for row in rows(paths, (-160., y, 160., y+160.), french_ground=bank)]
        self.assertEqual(sorted(actual), sorted(split))
        data = np.asarray(actual)
        np.testing.assert_allclose(np.linalg.norm(data[:, 1:3], axis=1), 44.75, atol=.07)
        np.testing.assert_allclose(data[:, 3], bank(data[:, 1:3]), atol=.011)
        np.testing.assert_allclose(data[:, 14:17], np.tile([-.05, -.035, 1.], (len(data), 1)), atol=.003)
        ordered = data[np.argsort(data[:, 2])]
        self.assertLess(np.linalg.norm(np.diff(ordered[:, 1:4], axis=0), axis=1).max(), 3.04)

    def test_clearance_merges_and_country(self):
        self.assertTrue(rows(pair()))
        self.assertFalse(rows(pair(), country='DE'))
        with patch.object(franceroads, 'ON', False):
            self.assertFalse(rows(pair()))
        a, (fid, sp, path, lon) = pair()
        self.assertFalse(rows([a, (fid, sp._replace(link=False), path, lon)]))
        self.assertFalse(rows([a, (fid, sp._replace(france=False), path, lon)]))
        self.assertFalse(rows(pair(opposite=False)))
        self.assertFalse(rows(pair(5.1)))
        self.assertFalse(rows(pair(13.)))
        self.assertFalse(rows(pair(), french_ground=lambda p: np.where(p[:, 1] < 3., 0., 2.)))
        self.assertFalse(rows(pair(), widened=[(4.6, pair()[0][2][:, :2])]))
        with patch.object(euguardrails, 'enabled', return_value=False):
            self.assertFalse(rows(pair()))

    def test_openings_and_mapped_priority(self):
        crossing = ('c', roads.Spec(6., 'paved', False, 'tertiary'), np.array([[0., -10., 0.], [0., 12., 0.]]), 2.)
        for group in (guardrails.G_JERSEY, 0):
            native = rows(pair())
            self.assertTrue(native)
            mapped = [r[:] for r in native if 42. <= r[1] <= 88.]
            if group == 0:
                for row in mapped:
                    row[0] = 0.
                    row[8:11] = row[11:14]
            actual = rows([*pair(), crossing], mapped_rows=mapped)
            self.assertTrue(actual)
            self.assertTrue(all(abs(r[1]) > 8. and not 42. <= r[1] <= 88. for r in actual))

    def test_profile_changes_with_connector_version(self):
        cached = poleprofiles.geographic_profile('europe')
        with patch.object(frmedians, 'VERSION', 'older'):
            self.assertNotEqual(cached, poleprofiles.geographic_profile('europe'))

    def test_real_two_way_divider_required(self):
        def generate(divider, width):
            f = _road('reserve', [[5., 55.], [240., 55.]], kind='trunk', width=width, lanes=2, oneway=False,
                      divider=divider)
            f.rules['subclass'] = rules([(0, 'link')])
            paths = []
            roads.build_tile(FRAME, 0, 0, [f], flat, country='FR', roads_out=paths)
            self.assertTrue(paths[0][1].link)
            self.assertFalse(paths[0][1].oneway)
            return rows(paths)
        self.assertFalse(generate('solid_line', 9.))
        self.assertFalse(generate('barrier', 6.))
        actual = generate('barrier', 9.)
        self.assertGreater(len(actual), 40)
        self.assertTrue(all(abs(r[2]-55.) < .02 and r[1] > 9. for r in actual))
