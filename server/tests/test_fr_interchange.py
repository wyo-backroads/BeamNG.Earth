"""French interchange boards use directed ramp geometry and one tile owner."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import exitsigns
import frdistanceboards
import frinterchange
import signmesh
import signroads
from test_sign_layout import FRAME, fixture, flat, ll


class InterchangeTest(unittest.TestCase):
    def setUp(self):
        objects, self.rows, _ = fixture()
        self.fork = objects[1]
        self.fork['exit'].update(main_ids=[100], main_tags=dict(highway='motorway', ref='A 9'),
                                 label=dict(ref='', names=['Arles', 'Garons'], routes=['A 54']),
                                 through_label=dict(ref='', names=['Nîmes'], routes=['A 9', 'E 15']))
        self.exit = dict(id=-303, exit=dict(
            main_ids=[100], main_tags=dict(highway='motorway', ref='A 9'), side=1, ramp_id=303,
            label=dict(ref='25', names=['Alès'], routes=[]), approach=[ll(-1900., 0.), ll(250., 0.)],
            ramp=[ll(250., 0.), ll(290., -65.), ll(370., -110.)]))
        self.rows.append(('osm:w303:0', signroads.Spec(6., 'motorway', True, 1, True),
                          np.array([[250., 0., 0.], [290., -65., 0.], [370., -110., 0.]]), 6.))
        self.rows.append(('osm:w110:0', signroads.Spec(12., 'motorway', True, 1),
                          np.array([[-3800., 0., 0.], [-2000., 0., 0.]]), 12.))

    def plan(self, objects, box=(-3200., -150., -1000., 150.), rows=None, chunks=(), occupied=(), noise=None):
        rows = self.rows if rows is None else rows
        ctx = SimpleNamespace(pavements=lambda *_: rows)
        with patch('euguardrails.country_at', return_value='FR'):
            return frinterchange.placements(FRAME, objects, ctx, box, flat, chunks, False, occupied, noise=noise)

    def test_motorway_notice_and_ordered_diagram_own_one_tile_each(self):
        objects = [self.exit, self.fork, self.fork]
        whole = self.plan(objects)
        tiles = self.plan(objects, (-3200., -150., -2500., 150.)) + self.plan(
            objects, (-2500., -150., -1000., 150.))
        self.assertEqual(whole, tiles)
        notice, diagram = whole
        self.assertEqual([(s['interchange'], s['advance_m']) for s in whole], [('D51', 3000), ('D42', 2000)])
        self.assertAlmostEqual(notice['road_point'][0], -3000., delta=.1)
        self.assertAlmostEqual(diagram['road_point'][0], -2000., delta=.1)
        self.assertEqual([(b['routes'], b['number'], b['side']) for b in diagram['branches']],
                         [(('A54',), '', 1), ((), '25', 1)])
        self.assertEqual(diagram['through'], (('A9', 'E15'), ('NÎMES',)))
        shape = signmesh.Mesh()
        with patch.object(shape, 'text', wraps=shape.text) as text:
            frinterchange.draw(shape, notice)
            frinterchange.draw(shape, diagram)
        self.assertTrue({'ÉCHANGEUR', '3000 m', '2000 m', 'A 54', '25', 'ALÈS', 'NÎMES'}
                        <= {call.args[0] for call in text.call_args_list})
        self.assertTrue(np.isfinite(frinterchange.mesh(whole, (0., 0., 0.))[0]).all())

    def test_through_ink_stays_inside_either_panel_edge(self):
        for side in (-1, 1):
            through = (('A630', 'E5'), ('BORDEAUX-CENTRE', 'BORDEAUX SAINT-JEAN - CENTRE-VILLE'))
            branches = [dict(side=side, routes=('A62', 'E72'), names=('TOULOUSE', 'AGEN'), number='19')]
            width, height = frinterchange._size('D42', branches, through)
            sign = dict(centre=(0., 0., 0.), travel=(0., 1.), width=width, height=height, through=through,
                        distance='1500 m', branches=branches, bottom=1.5, post_offsets=(-.31, .31), bases=(0., 0.),
                        interchange='D42')
            shape = signmesh.Mesh()
            frinterchange.draw(shape, sign)
            ink = [shape.p[j] for i, tri in enumerate(shape.t) if shape.tm[i] == signmesh.print_ink(signmesh.GLYPH_WHITE)
                   for j in tri]
            self.assertTrue(ink)
            self.assertLessEqual(max(abs(x) for x, _, _ in ink), width/2.-frinterchange.PRINT_INSET_M+1e-6)

    def test_numbered_exit_uses_only_diagram_and_preserves_mapped_left_side(self):
        extra = dict(self.exit['exit'], side=-1,
                     ramp=[ll(250., 0.), ll(290., 65.), ll(370., 110.)])
        branch = dict(self.exit, exit=extra)
        rows = [r for r in self.rows if r[0] != 'osm:w303:0']
        rows.append(('osm:w303:0', signroads.Spec(6., 'motorway', True, 1, True),
                     np.array([[250., 0., 0.], [290., 65., 0.], [370., 110., 0.]]), 6.))
        sign, = self.plan([branch], rows=rows)
        self.assertEqual((sign['interchange'], sign['branches'][0]['side']), ('D42', -1))

    def test_short_or_ambiguous_approach_uses_measured_shorter_diagram(self):
        rows = self.rows[:-1]
        short, = self.plan([self.fork], rows=rows)
        self.assertEqual((short['interchange'], short['distance']), ('D42', '1500 m'))
        alternate = ('osm:w111:0', signroads.Spec(12., 'motorway', True, 1),
                     np.array([[-3800., 25., 0.], [-2000., 0., 0.]]), 12.)
        rows = [*self.rows, alternate]
        pavements = signroads.Pavements(rows, [signroads.polygon(line, width) for _, _, line, width in rows])
        result = self.plan([self.fork], rows=pavements)
        self.assertEqual(result, [short])

    def test_stale_osm_ids_require_a_unique_matching_directed_trace(self):
        aliases = {'osm:w100:0': 'osm:w500:0', 'osm:w202:0': 'osm:w501:0'}
        rows = [(aliases.get(fid, fid), spec, line, width) for fid, spec, line, width in self.rows]
        onward = ('osm:w503:0', signroads.Spec(12., 'motorway', True, 1),
                  np.array([[0., 0., 0.], [500., 0., 0.]]), 12.)
        rows.append(onward)
        self.assertEqual([s['interchange'] for s in self.plan([self.fork], rows=rows)], ['D51', 'D42'])
        fid, spec, line, width = next(r for r in rows if r[0] == 'osm:w501:0')
        nearby = ('osm:w502:0', spec, line + [0., 1., 0.], width)
        self.assertEqual(self.plan([self.fork], rows=[*rows, nearby]), [])

    def test_bridge_connects_route_but_diagram_uses_first_ground_station(self):
        upstream, bridge = (
            ('osm:w110:0', signroads.Spec(12., 'motorway', True, 1),
             np.array([[-3800., 0., 0.], [-2300., 0., 0.]]), 12.),
            ('osm:w120:0', signroads.Spec(12., 'motorway', True, 1),
             np.array([[-2300., 0., 0.], [-2000., 0., 0.]]), 12.),
        )
        deck = dict(deck=True, n=[[-2300., 0., 7.], [-2000., 0., 7.]], w=12.)
        rows = [*self.rows[:-1], upstream]
        with (patch('frinterchange._bridges', return_value=[bridge]),
              patch('frtollsites.local_decks', return_value=[deck])):
            signs = self.plan([self.fork], rows=rows)
            tiled = self.plan([self.fork], (-3200., -150., -1750., 150.), rows=rows) + self.plan(
                [self.fork], (-1750., -150., -1000., 150.), rows=rows)
        self.assertEqual(tiled, signs)
        self.assertEqual([(s['interchange'], s['advance_m']) for s in signs], [('D51', 3000), ('D42', 1500)])

    def test_incorrect_ramp_direction_and_occupied_post_are_rejected(self):
        rows = [(fid, sp._replace(dir=-1) if fid == 'osm:w202:0' else sp, line, width)
                for fid, sp, line, width in self.rows]
        self.assertEqual(self.plan([self.fork], rows=rows), [])
        notice, diagram = self.plan([self.fork])
        kept, relocated = self.plan([self.fork], occupied=[diagram])
        self.assertEqual(kept, notice)
        self.assertEqual(relocated['distance'], '1925 m')
        self.assertAlmostEqual(relocated['road_point'][0], -1925., delta=.1)

    def test_notice_keeps_measured_distance_when_3000_m_is_on_a_deck(self):
        deck = exitsigns.deck_chunk([[-3000., -20., 7.], [-3000., 20., 7.], [-2880., 40., 7.]], 10.)
        with patch('frtollsites.local_decks', return_value=[deck]):
            kept, diagram = self.plan([self.fork])
        self.assertEqual((kept['interchange'], kept['distance']), ('D51', '2950 m'))
        self.assertAlmostEqual(kept['road_point'][0], -2950., delta=.1)
        self.assertEqual(diagram['distance'], '2000 m')

    def test_wall_occlusion_tries_another_measured_station_before_the_shorter_diagram(self):
        noise = SimpleNamespace(clear=lambda sign, _: abs(sign['road_point'][0] + 2000.) > 3.)
        _, diagram = self.plan([self.fork], noise=noise)
        self.assertEqual(diagram['distance'], '1925 m')
        self.assertAlmostEqual(diagram['road_point'][0], -1925., delta=.1)

    def test_directed_motorway_catalogue_fills_an_unlabelled_route_at_the_exact_fork(self):
        self.fork['exit']['label']['routes'] = []
        src = {'202': [ll(0., 0.), 'A9', 'A54']}
        with patch('frinterchange._catalogue', return_value=('test', src, frdistanceboards.Index(()))):
            notice, _ = self.plan([self.fork])
            self.assertEqual((notice['interchange'], notice['branches'][0]['routes']), ('D51', ('A54',)))
            self.fork['exit']['main_tags']['ref'] = 'A 7'
            self.assertEqual([sign['interchange'] for sign in self.plan([self.fork])], ['D42'])
        self.assertEqual(self.fork['exit']['label']['routes'], [])

    def test_bundled_graph_finds_two_unlabelled_nimes_ramp_destinations(self):
        _, targets, _ = frinterchange._catalogue()
        self.assertEqual(targets['478714084'][1:], ['A54', 'A9'])
        self.assertEqual(targets['478712223'][1:], ['A9', 'A54'])

    def test_two_nearby_ramps_to_the_same_motorway_share_one_early_notice(self):
        self.exit['exit']['label']['routes'] = ['A54']
        signs = self.plan([self.exit, self.fork])
        self.assertEqual([(s['interchange'], s['id']) for s in signs], [('D42', -303), ('D51', -202), ('D42', -202)])

    def test_nearby_diagrams_keep_distinct_branches_and_clear_sightlines_at_tile_seam(self):
        self.fork['exit']['label']['routes'] = []
        line = np.array([[510., 0., 0.], [570., -70., 0.], [640., -130., 0.]])
        local_exit = dict(self.exit['exit'], approach=[ll(-1900., 0.), ll(510., 0.)],
                          ramp=[ll(*p[:2]) for p in line])
        self.exit['exit'] = local_exit
        fid, spec, _, width = self.rows[0]
        other = next(r for r in self.rows if r[0] == 'osm:w303:0')
        rows = [(fid, spec, np.array([[-2000., 0., 0.], [720., 0., 0.]]), width),
                self.rows[2], (other[0], other[1], line, other[3])]
        deck = dict(deck=True, n=[[-2000., -30., 5.], [-2000., 30., 5.]], w=10.)
        with patch('frtollsites.local_decks', return_value=[deck]):
            whole = self.plan([self.fork, self.exit], rows=rows)
            left = self.plan([self.fork, self.exit], (-2000., -150., -1460., 150.), rows=rows)
            right = self.plan([self.fork, self.exit], (-1460., -150., -1100., 150.), rows=rows)
        self.assertEqual(whole, left + right)
        self.assertEqual([(row['id'], row['distance']) for row in whole], [(-303, '2000 m'), (-202, '1425 m')])
        self.assertAlmostEqual(whole[0]['road_point'][0], -1490., delta=.1)
        self.assertAlmostEqual(whole[1]['road_point'][0], -1425., delta=.1)
        self.assertFalse(frinterchange._sightline(*whole))

    def test_owner_rejects_deck_without_reappearing_in_neighbouring_tile(self):
        bridge = dict(deck=True, n=[[-2000., -50., 7.], [-2000., 50., 7.]], w=12.)
        signs = self.plan([self.fork], chunks=(bridge,))
        self.assertEqual([s['interchange'] for s in signs], ['D51'])
        self.assertEqual(self.plan([self.fork], (-1750., -150., -1000., 150.), chunks=(bridge,)), [])
