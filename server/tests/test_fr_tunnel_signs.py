"""Direction, signing length and exact native art for French tunnel approaches."""
from types import SimpleNamespace
import unittest

import numpy as np

import frtunnelsigns as tunnel
import signmesh as sm


class FrenchTunnelSignsTest(unittest.TestCase):
    def test_continuous_length_includes_split_sections_but_not_daylight_gaps(self):
        a = np.array([(0., 0., 2.), (180., 0., -5.)])
        b = np.array([(180., 0., -5.), (400., 0., 2.)])
        self.assertEqual(tunnel.section_lengths([('a', a, (True, False)), ('b', b, (False, True))]),
                         {'a': 400., 'b': 400.})
        self.assertEqual(tunnel.section_lengths([('a', a, (True, True)), ('b', b, (True, True))]),
                         {'a': 180., 'b': 220.})
        extra = np.array([(180., 0., -5.), (410., 80., 2.)])
        self.assertFalse(tunnel.section_lengths([('a', a, (True, False)), ('b', b, (False, True)),
                                                 ('extra', extra, (False, True))]))

    def test_overlapping_map_copies_cannot_break_their_own_measured_join(self):
        a = np.array([(0., 0., 2.), (180., 0., -5.)])
        b = np.array([(180., 0., -5.), (400., 0., 2.)])
        pieces = [('one#0', a, (True, False)), ('one#1', b, (False, True)),
                  ('copy#0', a, (True, False)), ('copy#1', b, (False, True))]
        self.assertEqual(tunnel.section_lengths(pieces), {fid: 400. for fid, *_ in pieces})

    def test_actual_portal_directions_are_signed_on_the_corresponding_shoulders(self):
        spec = SimpleNamespace(cls='trunk', kind='paved', width=9., oneway=True, dir=1)
        parts = [('tube', spec, np.array([(60., 40.), (480., 40.)]), np.array([2., 2.]), 3.)]
        profiles = SimpleNamespace(parts=lambda *_: parts, mouth=lambda _ident: (True, True))
        roads = [('in', spec, np.array([(0., 40., 2.), (60., 40., 2.)]), 3.),
                 ('out', spec, np.array([(480., 40., 2.), (570., 40., 2.)]), 3.)]
        box = (0., 0., 600., 100.)
        mesh = sm.Mesh()
        records = tunnel.add(profiles, (), roads, box, mesh, country_at=lambda *_: 'FR')
        self.assertEqual([r['code'] for r in records], ['C111', 'C112'])
        self.assertEqual([r['length_m'] for r in records], [420, 420])
        self.assertEqual([r['into'] for r in records], [[1., 0.], [1., 0.]])
        self.assertLess(records[0]['pos'][0], 60.)
        self.assertGreater(records[1]['pos'][0], 480.)
        self.assertTrue(all(r['pos'][1] < 40. for r in records))
        self.assertIn(sm.BLUE, mesh.tm)
        self.assertIn(sm.print_ink(sm.RED), mesh.tm)
        self.assertTrue(any(material == sm.print_ink(sm.GLYPH) for material in mesh.tm))
        self.assertFalse(tunnel.add(profiles, (), roads, box, sm.Mesh(), country_at=lambda *_: 'IT'))

    def test_short_cover_does_not_get_a_long_tunnel_sign(self):
        spec = SimpleNamespace(cls='secondary', kind='paved', width=7., oneway=False, dir=0)
        profiles = SimpleNamespace(
            parts=lambda *_: [('tube', spec, np.array([(70., 40.), (150., 40.)]), np.array([2., 2.]), 3.)],
            mouth=lambda _ident: (True, True))
        self.assertFalse(list(tunnel._portals(profiles, (), (0., 0., 300., 100.))))


if __name__ == '__main__':
    unittest.main()
