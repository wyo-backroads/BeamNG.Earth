"""French motorway outer-shoulder tests on the emitted guardrail Forest rows."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import euguardrails as eu
import franceroads
import geodesy
import guardrails
import roads

FRAME = geodesy.EnuFrame(45., 1.5)
BOX = (-140., -70., 140., 70.)
TWO = roads.Spec(10., 'paved', False, 'motorway', True, dir=1, kmh=130, lanes=2, france=True)
LINE = np.array([[-180., 0., 0.], [180., 0., 0.]])


def flat(lat, lon):
    return np.zeros_like(lat)


def render(sp=TWO, line=LINE, box=BOX, ground=None, decks=(), mapped=(), other=(), **kw):
    rows = [('main', sp, line, 1.5), *other]
    return eu.extend(FRAME, rows, box, flat, list(mapped), decks, french_ground=ground, **kw)


class ShouldersTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(eu, 'country_at', return_value='FR'))
        self.enterContext(patch.object(eu, 'enabled', return_value=True))
        self.enterContext(patch.object(eu, '_french_stations', side_effect=lambda f, p: np.ones(len(p), bool)))
        self.enterContext(patch.object(franceroads, 'ON', True))
        self.enterContext(patch('roadphones.on_highways', return_value=[]))

    def test_lane_count_and_country(self):
        self.assertEqual(render(), [])
        for n in (3, 4):
            rows = render(TWO._replace(lanes=n, width=3.5*n+3))
            self.assertGreater(len(rows), 90)
            self.assertEqual({r[0] for r in rows}, {eu.group_index('FR')})
            self.assertTrue(all(r[2] < -(3.5*n+3)/2 and r[12] < 0. for r in rows))
        with patch.object(eu, 'country_at', return_value='IT'):
            self.assertGreater(len(render()), 90)
        with patch.object(franceroads, 'ON', False):
            self.assertGreater(len(render()), 90)

    def test_hazardous_bank_sustained_not_ordinary_slope_and_seam_owned(self):
        def bank(xy):
            x, y = xy.T
            return np.where((abs(x) < 48.) & (y < -9.), -5., 0.)
        rows = render(ground=bank)
        self.assertGreater(len(rows), 30)
        self.assertLess(len(rows), 65)
        self.assertTrue(all(abs(row[3]) < 1e-5 for row in rows))
        halves = [render(ground=bank, box=b) for b in ((-140., -70., 0., 70.), (0., -70., 140., 70.))]
        self.assertEqual(sorted(rows), sorted(halves[0]+halves[1]))
        self.assertEqual(render(ground=lambda p: np.minimum(p[:, 1]+5., 0.)*.2), [])
        self.assertGreater(len(render(ground=lambda p: np.where(p[:, 1] < -6.5, -1.2, 0.))), 90)

    def test_protect_outside_bend_and_follow_travel_direction(self):
        x = np.linspace(-180., 180., 91)
        p = np.c_[x, x*x/1200., np.zeros(len(x))]
        self.assertGreater(len(render(line=p)), 90)
        self.assertEqual(render(line=p, sp=TWO._replace(dir=-1)), [])
        forward = np.array(render(line=p))
        reverse = np.array(render(line=p[::-1], sp=TWO._replace(dir=-1))[::-1])
        for rows in (forward, reverse):
            rows[:, 4] %= 360.  # +/-180 represent the same heading.
        np.testing.assert_allclose(reverse, forward, atol=1e-7)

    def test_structure_transitions_and_wall(self):
        for name in ('decks', 'tunnels'):
            deck = {'n': LINE*.1, 'w': 10.}
            rows = render(decks=[deck]) if name == 'decks' else render(roadside={'tunnels':[deck]})
            self.assertTrue(rows)
            self.assertTrue(all(18. < abs(row[1]) < 90. for row in rows))
        wall = {'base': np.array([[-22., -10.], [22., -10.]]), 'thick': .35}
        self.assertTrue(render(roadside={'walls': [wall]}))

    def test_portal_outlasts_trimmed_ground_section(self):
        deck = {'n': np.array([[-100., 0., 0.], [0., 0., 0.]]), 'w': 10.}
        apron = np.array([[26., 0., 0.], [33., 0., 0.]])
        rows = render(line=apron, roadside={'tunnels': [deck]})
        self.assertEqual(len(rows), 3)
        self.assertTrue(all(r[1] > 26. for r in rows))

    def test_access_and_mapped_guard_have_priority(self):
        crossing = np.array([[0., 0., 0.], [0., -15., 0.]])
        mapped = [6, 77., -6., 0., 0., 0., .9, 0., 0., 1., 0., 1., 0., 0., 0., 0., 1.]
        rows = render(sp=TWO._replace(lanes=3, width=13.), mapped=[mapped], roadside={
            'walks': [{'pts': crossing, 'w': 2.}], 'drives': [(crossing+[30., 0., 0.], 2.)],
            'widened': [(8., np.array([[-77., 0.], [-60., 0.]]))]})
        self.assertIn(mapped, rows)
        self.assertTrue(all(abs(r[1]) > 3. and abs(r[1]-30.) > 3. and not -77. <= r[1] <= -60.
                            and abs(r[1]-77.) > 2. for r in rows if r[0] != 6))

    def test_opposing_arms_share_one_median_owner(self):
        link = TWO._replace(link=True, lanes=1, width=4.8)
        other = [('opposing', link._replace(dir=-1), LINE+[0., 6.4, 0.], 1.5)]
        rows = render(sp=link, other=other)
        self.assertGreater(len(rows), 175)
        self.assertEqual({round(r[2], 1) for r in rows}, {-3.4, 9.8})
        self.assertEqual({round(r[2], 1) for r in render(sp=link)}, {-3.4, 3.4})

    def test_ground_probes_batched_across_independent_sections(self):
        calls = []
        def ground(xy):
            calls.append(len(xy))
            return np.zeros(len(xy))
        self.assertEqual(render(other=[('second', TWO, LINE+[0., 48., 0.], 1.5)], ground=ground), [])
        self.assertEqual(len(calls), 1)
        self.assertGreater(calls[0], 900)  # both ~100 station runs, five probes per station

    def test_neighbouring_lower_road_triggers_protection(self):
        rural = TWO._replace(cls='residential', lanes=1, width=4., kmh=30)
        other = [('rural', rural, LINE+[0., -14., -4.], 1.5)]
        self.assertGreater(len(render(other=other)), 90)


if __name__ == '__main__':
    unittest.main()
