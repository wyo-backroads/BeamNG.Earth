import unittest
from types import SimpleNamespace

import numpy as np

import exitsigns
import frroaddecor
import frsigndecks
import geodesy
import highwaysigns
import roads
import signmesh
import throughsigns
from test_roads import features


FRAME = geodesy.EnuFrame(46.141, 5.620)
BOX = (-80., -80., 80., 80.)


def lonlat(x, y):
    la, lo, _ = FRAME.enu_to_geodetic(x, y, 0.)
    return float(lo), float(la)


class BridgeSignTest(unittest.TestCase):
    def setUp(self):
        from test_roads import rules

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
