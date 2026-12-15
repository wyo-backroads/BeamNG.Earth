"""Directed guide stages, sight geometry and atomic oncoming priority."""
import unittest
from unittest.mock import patch

import numpy as np

import exitsigns
import fast
import frdecisions
import frhighwaysigns
import frinterchange
import frinterchangewarnings as warnings
import frpanels
import frrestrictionevents
import frroaddecor
import guidesight
import highwaysigns
import signmesh
import roundabouts

from test_roundabouts import ring_with_entries

from test_fr_interchange_warnings import fixture as bends, plan, RAMP
from test_fr_restriction_events import LEFT, MIDDLE, RIGHT, MAIN, CONTROL, run
from test_sign_layout import FRAME, BOX, fixture, flat, ll


class GuideVisibility(unittest.TestCase):
    def test_warnings_use_actual_entries_and_respect_controls(self):
        roads = ring_with_entries()
        entries = roundabouts.entry_arms(roads, None, 'FR')
        self.assertEqual(len(entries), 3)
        def warnings(signals=None, records=()):
            return frpanels.roundabout_warnings(roads, entries, signals, records)
        self.assertEqual(len(warnings()), 3)
        self.assertEqual(len(warnings([[11.7, 0.]])), 2)
        mapped = dict(codes=['AB25', 'B2A'], pos=[62., 4.], into=[-1., 0.])
        self.assertEqual(len(warnings(records=[mapped])), 2)
        self.assertEqual(len(warnings(records=[dict(mapped, into=[1., 0.])])), 3)

    def test_unsupported_or_ambiguous_continuations_cannot_fill_a_final(self):
        obj = fixture()[0][1]
        arm = dict(obj['exit'], main_id=100, main_tags={'highway': 'motorway', 'ref': 'A 1'},
                   label=dict(ref='4', names=['Bourg'], routes=[]))
        proof = dict(upstream_record='before', record='after')
        through = dict(way=100, names=['Ville'], route='A1', evidence='continuation', provenance=proof)
        turn = dict(way=arm['ramp_id'], names=['Bourg'], route='')
        row = dict(id=5, eligible=True, kind='exit', way=100, straight=0, spans=[dict(link=False)],
                   branches=[through, turn])
        with patch.object(frdecisions, 'query', return_value=[row]):
            content = frdecisions.continuation_label(arm, 100)
            self.assertEqual(content['names'], ['Ville'])
            self.assertEqual(content['fr_through_lane_count'], 0)
            for changes in (dict(side=-1), dict(ramp_id=12), dict(fr_reference='review'),
                            dict(label=dict(names=['Autre'])), dict(main_tags={'ref': 'A2'})):
                self.assertIsNone(frdecisions.continuation_label(arm | changes, 100))
            self.assertIsNone(frdecisions.continuation_label(arm, 101))
        for candidates in ([row, row], [dict(row, branches=[dict(through, provenance={}), turn])]):
            with patch.object(frdecisions, 'query', return_value=candidates):
                self.assertIsNone(frdecisions.continuation_label(arm, 100))

    def test_local_zone_does_not_promote_qualifying_city(self):
        label = dict(ref='34', names=['Lyon', "Zone d’Activité des Prés"])
        self.assertTrue(frhighwaysigns.activity_exit(label))
        blocks = frhighwaysigns.registers(label, exit=True)
        self.assertEqual([(b['colour'], b['names']) for b in blocks],
                         [('white', [n.upper()]) for n in label['names']])
        for change in (dict(ref=''), dict(routes=['N7']), dict(colour='green'), dict(names=['Lyon', 'Ville'])):
            self.assertFalse(frhighwaysigns.activity_exit(label | change))

    def test_complete_face_includes_interior_and_outer_edge(self):
        face = [-4., 0., 4., 0., 0., 6., 8.]
        eyes = [[-1.75, -100., 1.2, 0., 1.], [1.75, -100., 1.2, 0., 1.]]
        # A 10 cm column around a letter, away from both edges and centre.
        pier = [-1.5, -50., -1.4, -50., .05, 3.4, 4.8]
        self.assertEqual(fast._ef.guide_sight(eyes, [face], [pier]), [2, 0])
        self.assertEqual(fast._ef.guide_sight(eyes, [face], [pier[:5]+[8., 10.]]), [0, 0])
        self.assertEqual(fast._ef.guide_sight(eyes, [face], [[-3., -50., -2.85, -50., .15, 3., 4.]]), [2, 0])

    def test_crossing_prevents_a_late_final_and_retries_upstream(self):
        objects, _, ctx = fixture()
        source = objects[1]
        source['exit']['main_tags'] = dict(highway='motorway', ref='A 1', lanes='2')
        def layout(x):
            deck = exitsigns.deck_chunk(np.array([[x,-50.,7.],[x,50.,7.]]), 12.)
            _, boards = highwaysigns.guide_layout(FRAME, [source], ctx, BOX, flat,
                                                   chunks=[deck], mph=False, french=True)
            self.assertEqual(len(boards), 1)
            return boards[0]
        hidden = layout(-60.)
        clear = layout(-275.)
        self.assertLess(hidden['centre'][0], -66.)
        self.assertGreaterEqual(hidden['fr_sight']['seconds'], 2.)
        self.assertAlmostEqual(clear['centre'][0], -35., delta=.1)

    def test_crest_and_previous_panels(self):
        sign = dict(centre=[0.,0.,0.], travel=[0.,1.], bottom=6., width=9., height=2.)
        path = np.array([[0.,-300.],[0.,0.]])
        def crest(lat, lon):
            y = FRAME.geodetic_to_enu(lat, lon, np.zeros_like(lat))[1]
            return np.where(abs(y+45.) < 9., 11., 0.)
        self.assertFalse(guidesight.readable(FRAME, crest, sign, path, 300., 110., 2, 40., ()))
        self.assertIn('crest', sign['fr_sight']['obstructions'])
        first = dict(sign, centre=[0., -34., 0.], bottom=3., height=6.)
        self.assertFalse(guidesight.readable(FRAME, flat, sign, path, 300., 110., 2, 40., (), [first]))
        self.assertIn('sign', sign['fr_sight']['obstructions'])

    def test_vms_avoids_nearby_arm_without_suppressing_opposite_guidance(self):
        frame = dict(centre=[0.,0.,0.], travel=[1.,0.], poles=[-8.,8.])
        arm = dict(centre=[51.,-4.,0.], travel=[1.,0.], fr_advance_arm={'post': 2.}, width=5.)
        self.assertTrue(frroaddecor.competes(frame, arm))
        self.assertFalse(frroaddecor.competes(frame, dict(arm, travel=[-1.,0.])))
        self.assertFalse(frroaddecor.competes(frame, dict(arm, centre=[51.,-24.,0.])))

    def test_sequential_exits_use_directed_order_not_number_order(self):
        obj = fixture()[0][1]
        def source(way, end, number):
            label = dict(ref=number, names=['Bourg'], routes=['D 6'])
            return dict(id=-way, exit=dict(obj['exit'], approach=[ll(-2000.,0.),ll(end,0.)], ramp_id=way,
                                            ramp=[ll(end,0.),ll(end+40.,-45.)],label=label))
        a, b = source(1,0.,'12'), source(2,500.,'11')
        groups = list(frinterchange._groups(FRAME, [b,a]))
        pair = next(group for first,group,_ in groups if first['id']==-1)
        self.assertEqual([s['id'] for s in pair], [-1,-2])
        self.assertFalse(any(len(group)>1 for _,group,_ in frinterchange._groups(FRAME,[a,source(2,500.,'D 11')])))
        c = source(3, 910., '10')
        for inputs in ([a, b, c], [c, a, b]):
            pairs = [g for _, g, _ in frinterchange._groups(FRAME, inputs) if len(g) > 1]
            self.assertEqual([[s['id'] for s in group] for group in pairs], [[-2, -3]])
        sign = dict(centre=[0.,0.,0.], travel=[0.,1.], bottom=1., post_offsets=[-.3,.3], bases=[0.,0.],
                    branches=[dict(number=number, side=1) for number in ('12','11')],
                    width=3.1, height=3.25, interchange='D51d', distance='1500 m')
        self.assertTrue(np.isfinite(frinterchange.mesh([sign], (0.,0.,0.))[0]).all())

    def test_toll_needs_an_active_crossing_unique_to_the_outgoing_path(self):
        a = dict(path=[1,2,3], names=['Ville'], route='D4')
        b = dict(path=[1,4,5], names=['Ville'], route='A4')
        for enabled in ({1:'booth'}, {4:'booth'}):
            with patch.object(frdecisions, '_active_ways', return_value=enabled):
                left, right = frdecisions._toll_evidence(dict(branches=[a,b]))['branches']
                self.assertFalse(left.get('toll'))
                self.assertEqual(bool(right.get('toll')),4 in enabled)
                self.assertEqual(frdecisions._label(right)['fr_blocks'][0]['toll'],4 in enabled)
        self.assertNotIn('toll',b)

    def test_long_bend_and_mirror_have_a_full_series(self):
        for sign in (-1,1):
            angle = np.linspace(0., 2.8, 60)
            path = np.vstack(([-100.,0.], np.c_[36.*np.sin(angle),sign*36.*(1.-np.cos(angle))],
                              [12.-55.,sign*86.]))
            posts = [s for s in plan(bends([('ramp',RAMP,path)])) if s['kind']=='j4']
            self.assertGreaterEqual(len(posts), 4)
            self.assertTrue(all(s['side']==-sign and s['width']==s['height'] for s in posts))
            points = np.array([p['road_point'] for p in posts])
            self.assertTrue((np.linalg.norm(np.diff(points, axis=0),axis=1) > 11.).all())
        self.assertFalse(warnings._bends(np.asarray([[-200., 0.],[0.,0.],[200.,10.]]),90.))


class PassageVisibility(unittest.TestCase):
    def test_opposite_owners_and_reverse_order(self):
        for middle in (MIDDLE, ('C',MIDDLE[1],MIDDLE[2][::-1],2.)):
            events = [s for s in run([RIGHT,middle,LEFT],[CONTROL]) if s.group]
            boxes = [(-150.,-40.,20.,40.), (20.,-40.,160.,40.)]
            for order in (boxes, boxes[::-1]):
                batches = [frpanels.place(events, [LEFT,middle,RIGHT], box, signmesh.Mesh(),
                                           country_at=lambda *p:'FR') for box in order]
                self.assertEqual(sorted(map(len,batches)),[0,2])
                rows = [s for batch in batches for s in batch]
                self.assertEqual([(r['code'],r['into'][0]) for r in rows],[('B15',-1.),('C18',1.)])

    def test_signals_crest_and_unsupported_priority(self):
        for control, signals, z in (([CONTROL], [[20.,0.]], 0.),([CONTROL], None, 3.),([],None,0.)):
            path = np.array([[0.,0.,0.],[20.,0.,z],[40.,0.,0.]])
            events = run([LEFT, ('C',MIDDLE[1],path,2.), RIGHT],control,signals=signals)
            self.assertFalse(any(e.code in frrestrictionevents.PASS for e in events))

    def test_short_priority_way_inside_merged_rendered_road(self):
        for direction in (1,-1):
            path = np.array([[-35.,0.,0.],[75.,0.,0.]])[::direction]
            road = ('D',MAIN._replace(lanes=None,width=5.),path,2.)
            pair = run([road],[CONTROL])
            self.assertEqual([(e.code,frrestrictionevents._station(e)[1][0]) for e in pair],[('B15',-1.),('C18',1.)])
            self.assertFalse(run([('D', MAIN._replace(width=5.),path,2.)],[CONTROL]))
            self.assertFalse(run([road],[CONTROL],signals=np.array([[2.,3.]])))


if __name__ == '__main__':
    unittest.main()
