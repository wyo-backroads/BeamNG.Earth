import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import exitsigns
import frmillau
import frmotorway_layout
import frroaddecor
import frsigndecks
import geodesy
import highwaysigns
import roads
import signmesh
import signroads
import throughsigns
from test_roads import features, rules


FRAME = geodesy.EnuFrame(46.141, 5.620)
BOX = (-80., -80., 80., 80.)


def lonlat(x, y):
    la, lo, _ = FRAME.enu_to_geodetic(x, y, 0.)
    return float(lo), float(la)


class BridgeSignTest(unittest.TestCase):
    def setUp(self):
        self.source = features([[(-100., 0.), (100., 0.)]], ['motorway'], ids=['bridge'], flags=[(0, 'is_bridge')])
        self.source.attrs['src_record'] = np.array(['w101@2'])
        self.source.rules['oneway'] = rules([(0, 1)], 'float')
        spec, = roads.bridge_specs(self.source)
        xy = np.array([[-100., 0.], [100., 0.]])
        self.chunk = exitsigns.deck_chunk(np.c_[xy, [0., 0.]], spec.width)
        self.chunk['bridge_id'] = 'osm:w101:bridge'
        bridge = SimpleNamespace(parts=lambda *_: [('bridge', spec, xy, np.array([150., 152.]), 0.)])
        self.decks = frsigndecks.add_profiles(FRAME, BOX, self.source, [self.chunk], lambda: bridge)
        self.context = SimpleNamespace(pavements=lambda *_: [])

    def test_millau_parent_fallback_retains_the_local_lane_section_identity(self):
        frame = geodesy.EnuFrame(44.07493, 3.02321)
        site = frmillau.canonical(frame, BOX)
        part = next(site.parts())
        parent = part[0]
        section = parent + '~lanes000000000-990684628'
        routes = features([[(-100., 0.), (100., 0.)]] * 2, ['motorway'] * 2,
                          ids=[parent, section], flags=[(0, 'is_bridge'), (1, 'is_bridge')])
        routes.attrs['src_record'] = np.array(['w4296812@2', 'w472304180@2'])
        routes.rules['oneway'] = rules([(0, 1), (1, 1)], 'float')
        fallback = SimpleNamespace(parts=lambda *_: [part])
        with patch('lanesections.replaced_roads', return_value={parent}):
            deck, = frsigndecks.add_profiles(frame, BOX, routes, [], lambda: fallback)
        self.assertEqual(deck['fid'], section)
        self.assertEqual(deck['bridge_id'], 'osm:w472304180:' + section)
        self.assertEqual(deck['sign_road'][1].way_ids, {4296812, 472304180})
        np.testing.assert_allclose(deck['sign_road'][2], np.c_[part[2], part[3]])

    def test_guides_and_variable_message_signs_use_the_deck(self):
        through = dict(id=9, through=dict(main_ids=[101], fr_bundled=True, point=lonlat(0., 0.),
                                         approach=[lonlat(-70., 0.), lonlat(70., 0.)],
                                         label=dict(names=['Nantua'], routes=['A 40'])))

        def terrain(*_):
            self.fail('a deck sign must use the profile above valley terrain')

        ground, overheads = highwaysigns.guide_layout(FRAME, [through], self.context, BOX, terrain,
                                                      self.decks, french=True)
        self.assertFalse(ground)
        guide, = overheads
        self.assertTrue(guide['fr_deck'])
        self.assertEqual(guide['bases'], [151., 151.])
        self.assertEqual(guide['bottom'], 157.)
        width = self.chunk['w'] / 2
        self.assertTrue(all(width < abs(p) < width + .45 for p in guide['poles']))

        for style in ({}, {'support': 'pole'}, {'support': 'roadside'}):
            row = dict(id=10, point=lonlat(0., 0.), travel=[1., 0.], way=101, display=True, **style)
            vms = frroaddecor.plan(FRAME, row, self.context, BOX, terrain, self.decks)
            self.assertTrue(vms['fr_deck'])
            self.assertTrue(all(z == 151. for z in vms['bases']))
            mesh = signmesh.Mesh()
            frroaddecor.draw(mesh, vms)
            self.assertTrue(mesh.t)

        hoop = dict(id=11, point=lonlat(0., 0.), travel=[1., 0.], way=101, lane_control=2, support='hoop')
        model = frroaddecor.plan(FRAME, hoop, self.context, BOX, terrain, self.decks)
        self.assertEqual(model['lane_control'], 2)
        mesh = signmesh.Mesh()
        frroaddecor.draw(mesh, model)
        self.assertTrue(mesh.t and np.isfinite(mesh.p).all())

    def test_advance_board_fits_the_signed_station_on_a_deck(self):
        ramp = dict(id=19, exit=dict(main_ids=[101], fr_bundled=True, fr_advance_only_m=500.,
                                    approach=[lonlat(-800., 0.), lonlat(500., 0.)],
                                    ramp=[lonlat(500., 0.), lonlat(540., -15.)], side=1,
                                    label=dict(ref='9', names=['Nantua'], routes=[])))
        signs, gantries = highwaysigns.guide_layout(FRAME, [ramp], self.context, BOX, lambda *_: 0.,
                                                    self.decks, french=True)
        self.assertFalse(gantries)
        sign, = signs
        self.assertTrue(sign['fr_deck'])
        self.assertEqual(sign['distance'], '500 m')
        self.assertAlmostEqual(sign['fr_advance_arm']['base'], 151., places=3)

    def test_mounts_require_a_directed_carriageway_and_clear_span(self):
        rows = frsigndecks.pavements([], self.decks)
        self.assertIsNone(throughsigns._candidate(rows, [0., 0.], [1., 0.], [102]))
        self.assertIsNone(throughsigns._candidate(rows, [0., 0.], [-1., 0.], [101]))
        match = throughsigns._candidate(rows, np.array([0., 0.]), [1., 0.], [101])
        crossing = exitsigns.deck_chunk(np.array([[0., -100., 0.], [0., 100., 0.]]), 7.)
        self.assertIsNone(frsigndecks.supports(match, [*self.decks, crossing], 1.))
        approach = throughsigns._candidate(rows, np.array([-95., 0.]), [1., 0.], [101])
        self.assertIsNone(frsigndecks.supports(approach, self.decks, 1.))

    def test_stale_way_id_requires_a_unique_directed_source_interval(self):
        obj = dict(id=12, through=dict(main_ids=[77], fr_bundled=True, point=lonlat(0., 0.),
                                       approach=[lonlat(-60., 0.), lonlat(60., 0.)],
                                       label=dict(names=['Nantua'], routes=['A 40'])))
        flat = lambda lat, lon: np.zeros(np.shape(lat))
        pavement = signroads.Spec(10., 'motorway', True, 1)
        first = ('osm:w101:current', pavement, np.array([[-100., 0., 0.], [100., 0., 0.]]), 10.)
        row = ('osm:w102:adjacent', pavement, np.array([[-100., 1., 0.], [100., 1., 0.]]), 10.)
        self.assertEqual(len(frmotorway_layout.place_through(FRAME, obj, [first], BOX, flat)[1]), 1)
        self.assertEqual(frmotorway_layout.place_through(FRAME, obj, [first, row], BOX, flat), ([], []))
        wrong_way = (first[0], pavement._replace(dir=-1), *first[2:])
        self.assertEqual(frmotorway_layout.place_through(FRAME, obj, [wrong_way], BOX, flat), ([], []))

    def test_obstructed_deck_board_moves_once_across_tile_edges(self):
        obj = dict(id=13, through=dict(main_ids=[101], fr_bundled=True, point=lonlat(1., 0.),
                                       approach=[lonlat(-80., 0.), lonlat(80., 0.)],
                                       label=dict(names=['Nantua'], routes=['A 40'])))
        crossing = exitsigns.deck_chunk(np.array([[0., -100., 0.], [0., 100., 0.]]), 7.)
        chunks = [*self.decks, crossing]
        pavements = frsigndecks.pavements([], chunks)
        west = (-80., -80., 0., 80.)
        east = (0., -80., 80., 80.)
        _, boards = frmotorway_layout.place_through(FRAME, obj, pavements, west, lambda *_: 0., chunks)
        board, = boards
        self.assertAlmostEqual(board['centre'][0], -11., places=3)
        self.assertTrue(board['fr_deck'])
        self.assertEqual(frmotorway_layout.place_through(FRAME, obj, pavements, east, lambda *_: 0., chunks), ([], []))

    def test_deck_uses_a_right_arm_when_the_shorter_span_clears_a_parallel_bridge(self):
        import frhighwaysigns

        obj = dict(id=14, through=dict(main_ids=[101], fr_bundled=True, point=lonlat(0., 0.),
                                       approach=[lonlat(-60., 0.), lonlat(60., 0.)],
                                       main_tags={'highway': 'motorway', 'lanes': '2'},
                                       label=dict(names=['Nantua'], routes=['A 40'])))
        adjacent = exitsigns.deck_chunk(np.array([[-100., 13., 0.], [100., 13., 0.]]), 14.)
        chunks = [*self.decks, adjacent]
        pavements = frsigndecks.pavements([], chunks)
        _, raised = frmotorway_layout.place_through(FRAME, obj, pavements, BOX, lambda *_: 0., chunks)
        board, = raised
        self.assertEqual(board['fr_support'], 'cantilever')
        [(offset, height)] = frhighwaysigns.support_plan(board)['posts']
        self.assertGreater(offset, 0.)
        self.assertEqual(height, 151.)
        self.assertEqual(board['bottom'], 157.)

    def test_fully_blocked_deck_uses_its_connected_ground_approach(self):
        obj = dict(id=15, through=dict(main_ids=[101], fr_bundled=True, point=lonlat(74., 0.),
                                       approach=[lonlat(50., 0.), lonlat(95., 0.)],
                                       label=dict(names=['Nantua'], routes=['A 40'])))
        overlap = exitsigns.deck_chunk(np.array([[-100., 0., 0.], [100., 0., 0.]]), 14.)
        chunks = [*self.decks, overlap]
        fid, spec, _, width = self.decks[-1]['sign_road']
        ground = (fid, spec._replace(deck=False), np.array([[100., 0., 0.], [200., 0., 0.]]), width)
        box = (-160., -80., 160., 80.)

        def terrain(lat, lon):
            return np.zeros(np.shape(lat))

        other_way = ('osm:w102:unrelated', *ground[1:])
        paved = frsigndecks.pavements([other_way], chunks)
        self.assertEqual(frmotorway_layout.place_through(FRAME, obj, paved, box, terrain, chunks), ([], []))
        paved = frsigndecks.pavements([ground], chunks)
        _, raised = frmotorway_layout.place_through(FRAME, obj, paved, box, terrain, chunks)
        board, = raised
        self.assertFalse(board.get('fr_deck', False))
        self.assertAlmostEqual(board['centre'][0], 115., places=3)
