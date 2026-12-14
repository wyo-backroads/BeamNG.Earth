"""Country-independent geometry fixtures and French signed-control gates."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import build_fr_road_controls as build
import frrestrictionevents as ev
import frregulatorysigns as reg
import geodesy
import mapgeom
import roads


FRAME = geodesy.EnuFrame(47., 2.)
BOX = (-180., -80., 180., 80.)
MAIN = roads.Spec(7., 'paved', True, 'secondary', lanes=2)
NARROW = MAIN._replace(width=3.9, lanes=1)


def road(fid, a, b, spec=MAIN, z=0.):
    return fid, spec, np.array([(*a, z), (*b, z)], float), 2.


LEFT = road('A', (-110, 0), (0, 0))
RIGHT = road('B', (40, 0), (150, 0))
MIDDLE = road('C', (0, 0), (40, 0), NARROW)
CONTROL = ev.Control('priority', 'w3', (3,), np.array([[0., 0.], [8., 0.], [32., 0.], [40., 0.]]), 1)


def run(paths, controls=(), **kwargs):
    with patch.object(ev, 'nearby', return_value=controls), patch.object(reg, 'nearby', return_value=()):
        return ev.plans(FRAME, paths, BOX, way_ids=dict(A=1, B=2, C=3, D=4), **kwargs)


class TestFrenchRestrictions(unittest.TestCase):
    def test_explicit_turn_sign_exemptions(self):
        for text in ('FR:B2a,M9z[Sauf livraisons]', 'FR:B2b,M4g', 'FR:B2a[19 t]'):
            self.assertFalse(reg._directions({'traffic_sign': text}))
        self.assertFalse(reg._directions({'traffic_sign': 'FR:B2b', 'restriction:conditional': 'Mo-Fr'}))
        self.assertFalse(reg._directions({'traffic_sign': 'FR:B6a1', 'except': 'bus'}))

    def test_relation_filter(self):
        a, b, c = [dict(lon=x, lat=y) for x, y in ((0., 47.), (.001, 47.), (.001, 47.001))]
        rel = dict(type='relation', id=5, tags=dict(type='restriction', restriction='no_left_turn'), members=[
            dict(role='from', type='way', ref=10, geometry=[a,b]), dict(role='via', type='node', ref=3, **b),
            dict(role='to', type='way', ref=20, geometry=[b,c])])
        self.assertEqual(build.turn(rel)[2], 'B2A')
        for k in ('except', 'restriction:conditional', 'restriction:hgv', 'implicit', 'hour_on'):
            self.assertIsNone(build.turn(dict(rel, tags={**rel['tags'], k:'yes'})))
        self.assertIsNone(build.turn(dict(rel, tags={**rel['tags'], 'source':'physical'})))

    def test_actual_turn_and_grade(self):
        for code, direction in (('B2A',1), ('B2B',-1)):
            c = ev.Control(code, 'r7', (1,2), np.array([[-5.,0.],[0.,0.],[0.,direction*5.]]))
            to = road('B', (0,0), (0,direction*100))
            [event] = run([LEFT,to], [c])
            self.assertEqual(event.code, code)
            self.assertAlmostEqual(event.station, 98.)
            self.assertFalse(run([LEFT,to]))
            self.assertFalse(run([LEFT,road('B',(0,0),(0,-direction*100))], [c]))
            self.assertFalse(run([LEFT,road('B',(0,0),(0,direction*100),z=5.)], [c]))
            self.assertFalse(run([LEFT,road('B',(0,0),(0,direction*100),MAIN._replace(oneway=True,dir=-1))], [c]))
            self.assertFalse(run([LEFT,to], [c], records=[dict(code=code,pos=(-12,-5,0),into=(1,0))]))

    def test_via_way_and_multileg(self):
        c = ev.Control('B2A','r23',(1,3,2),np.array([[-9.,0.],[0.,0.],[40.,0.],[40.,8.]]))
        to = road('B',(40,0),(40,80))
        [event] = run([LEFT, MIDDLE, to, road('D',(0,0),(0,-80))], [c])
        self.assertEqual(event.code,'B2A')
        self.assertFalse(run([LEFT,to],[c]))

    def test_compact_relation_resolves_only_contiguous_way_ids(self):
        to = road('B', (40,0), (40,90))
        with patch.object(ev, '_bundle', return_value=({1:[('B2A', 25, 2, [3])]}, 'fixture')):
            [event] = run([LEFT, to, MIDDLE])
            self.assertEqual((event.key,event.code),('r25','B2A'))
            self.assertFalse(run([LEFT, to]))
            self.assertFalse(run([LEFT, to, road('C',(0,0),(40,0),NARROW,z=6.)]))

    def test_two_way_parking_pairs_do_not_share_a_batch(self):
        p=np.array([[-110.,0.],[-90.,0.],[-10.,0.],[0.,0.]])
        found=run([LEFT],[ev.Control('B6A1','w1',(1,),path,1) for path in (p,p[::-1])])
        self.assertEqual(len({event.key for event in found}),4)
        self.assertEqual(len({event.group for event in found}),2)

    def test_passage_pairs_reverse_and_conflict(self):
        for parts in ([LEFT,MIDDLE,RIGHT],[RIGHT,MIDDLE,LEFT]):
            got = run(parts,[CONTROL])
            pair = [e for e in got if e.code in ev.PASS]
            self.assertEqual([e.code for e in pair],['B15','C18'])
            self.assertEqual(pair[0].group, pair[1].group)
            self.assertEqual([ev._station(e)[1][0] for e in pair],[-1.,1.])
            site = reg.Site('n2',(-10.,-4.),(reg.Face('B15'),),side=1,way=1)
            self.assertFalse(any(e.code in ev.PASS for e in run(parts,[CONTROL],mapped_sites=[site])))
            self.assertEqual([e.code for e in run(parts,mapped_sites=[site]) if e.code in ev.PASS],['B15','C18'])

    def test_structure_width_absence_and_one_way(self):
        for spec in (MAIN, NARROW._replace(oneway=True,dir=1)):
            self.assertFalse(run([LEFT,RIGHT],[CONTROL],bridge_parts=[('C',spec,MIDDLE[2][:,:2],0.,2.)]))
        for key in ('bridge_parts','underpasses'):
            result=run([LEFT,RIGHT], **{key:[('C',NARROW,MIDDLE[2][:,:2],0.,2.)]})
            self.assertEqual([e.code for e in result], ['A3','A3'])

    def test_complete_passage_and_side(self):
        paths = [LEFT,road('C',(0,0),(20,0),NARROW),road('D',(20,0),(40,0),NARROW),RIGHT]
        self.assertEqual([e.code for e in run(paths)],['A3','A3'])
        self.assertFalse(run(paths[:-1]))
        for y, code in ((1.3,'A3A'),(-1.3,'A3B')):
            found=run([LEFT,road('C',(0,y),(40,y),NARROW),RIGHT])
            self.assertIn(code,[e.code for e in found])

    def test_crossing_position_advance_and_stack(self):
        marked=dict(a=np.array([-4.,4.]),b=np.array([-4.,-4.]),mapped=True,w=3.)
        events=run([LEFT,MIDDLE,RIGHT],crosswalks=[marked])
        [warning]=[e for e in events if e.code=='A13B']
        self.assertEqual(warning.lower,'A3')
        self.assertAlmostEqual(warning.station,56.)
        self.assertFalse(run([LEFT],crosswalks=[marked],signals=[(-8.,0.)]))
        self.assertFalse(run([LEFT],crosswalks=[dict(marked,mapped=False)]))

    def test_parking_side_and_scope(self):
        p=np.array([[-110.,0.],[-90.,0.],[-10.,0.],[0.,0.]])
        for side in (-1,1):
            found=run([LEFT],[ev.Control('B6A1','w1',(1,),p,side)])
            self.assertEqual([e.side for e in found],[side,side])
            self.assertEqual([e.plate for e in found],[('M8B',''),('M8A','')])
        way=dict(id=5,type='way',tags={'highway':'residential','parking:right:restriction':'no_stopping'},
                 geometry=[dict(lon=1.,lat=47.),dict(lon=1.001,lat=47.)])
        self.assertEqual(list(build.records(way))[0][2],'B6D')
        way['tags']['parking:right:restriction:conditional']='Mo-Fr'
        self.assertFalse(list(build.records(way)))

    def test_actual_ended_speed_and_ordinary_splits(self):
        c=ev.Control('B33','n7',(),np.array([[0.,0.]]),1)
        f=SimpleNamespace(ids=np.array(['A']),attrs={}, rules={
            'max_speed_kmh':mapgeom.rule_table([(0,30.,(0.,1.))],'float')})
        [ending]=run([LEFT],[c],cells=[f])
        self.assertEqual(ending.value,30)
        self.assertFalse(run([LEFT],cells=[f]))
        f.attrs['osm_zone_maxspeed']=['FR:30']
        self.assertFalse(run([LEFT],[c],cells=[f]))
        f.attrs={}
        self.assertFalse(run([LEFT],[ev.replace(c,points=np.array([[-25.,0.]]))],cells=[f]))


if __name__ == '__main__':
    unittest.main()
