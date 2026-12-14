"""Signed destinations and shared lanes are independent positive evidence."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))
sys.path.append(str(Path(__file__).resolve().parents[2] / 'tools'))

import build_fr_shared_routes as builder
import frboardevents as fb
import frpanels
import geodesy
import roads
import signmesh

FRAME = geodesy.EnuFrame(46., 3.)
BOX = (-200., -200., 200., 200.)


def e7(x, y):
    lat, lon, _ = FRAME.enu_to_geodetic(x, y, 0.)
    return [round(lon*1.e7), round(lat*1.e7)]


def road(key, a, b, height=0., **spec):
    xy = np.array([a, b], float)
    sp = roads.Spec(5.5, 'paved', False, 'tertiary', kmh=70)._replace(**spec)
    return key, sp, np.c_[xy, [height, height]], 3.


def boards(lines, plans=(), tags=None, **options):
    return fb.plans(FRAME, lines, BOX, cells=[], way_ids={f: f for f, *_ in lines}, records=[],
                    route_tags=tags or {}, local_plans=plans, **options)


class TouristTest(unittest.TestCase):
    def setUp(self):
        self.west = road(1, (-175,0), (0,0), cls='secondary')
        self.east = road(2, (0,0), (125,0))
        self.north = road(3, (0,0), (0,125))
        self.pan = dict(names=['Lac de Pareloup'], source='relation', way=3, out=e7(0,25), ref='D 16')
        self.plan = {'id':'j', 'at':e7(0,0), 'in':e7(-25,0), 'way':1, 'panels':[self.pan]}
        self.lines = [self.west,self.east,self.north]

    def test_live_direction_stable_split_and_dedup(self):
        event, = boards(self.lines,[self.plan,self.plan])
        self.assertEqual(event.code,'H32')
        self.assertEqual(event.value,dict(name='Lac de Pareloup', art='lake', follow='D 16', turn='left'))
        self.assertAlmostEqual(event.station,113.)
        split = [road(1,(-175,0),(-38,0)),road(1,(-38,0),(0,0)),self.east,self.north]
        another, = boards(split[::-1],[self.plan])
        self.assertEqual(another.key,event.key)
        self.assertEqual(another.station,event.station)
        busy = [road(1,(-175,0),(-38,0),cls='trunk'), *split[1:]]
        self.assertFalse(boards(busy,[self.plan]))
        self.pan['names'].append('Pont-de-Salars')
        another, = boards(self.lines,[self.plan])
        self.assertEqual(another.value['follow'],'Pont-de-Salars')

    def test_no_proxy_for_absent_or_ambiguous_destination(self):
        for override in (dict(way=4),dict(names=['Château-Thierry']),dict(names=['Musée']),
                         dict(names=['Rue du Château de Pont']),dict(source='network'),
                         dict(source='route'),dict(out=e7(0,-25))):
            self.assertFalse(boards(self.lines,[dict(self.plan,panels=[dict(self.pan,**override)])]))
        for last in (road(3,(0,0),(0,120),height=8.), road(3,(0,0),(0,120),oneway=True,dir=-1)):
            self.assertFalse(boards([self.west,self.east,last],[self.plan]))
        self.assertFalse(boards(self.lines+[road(4,(0,0),(-10,120))],[self.plan]))
        self.assertFalse(boards(self.lines,[self.plan],tags={1:{'expressway':True}}))
        self.assertFalse(boards([road(1,(-40,0),(0,0)),self.north],[self.plan]))

    def test_split_relation_requires_exact_hint_and_unique_unambiguous_exit(self):
        self.pan.update(way=4, relation=5)
        self.assertEqual(len(boards(self.lines,[self.plan])),1)
        self.pan['out'] = e7(-5,26)
        self.assertFalse(boards(self.lines,[self.plan]))
        self.pan['out'] = e7(0,5)
        self.assertFalse(boards(self.lines,[self.plan]))

    def test_mesh_envelopes(self):
        for scene in ('lake','chateau','vineyard','heritage','mountain','shared'):
            for follow in ('D 16',''):
                code = 'C50' if scene == 'shared' else 'H32'
                value = dict(name='Monts et Lacs du Lévézou', art=scene, follow=follow, turn='right')
                m = signmesh.Mesh()
                fb.draw(m,code,value,0.)
                self.assertLess(len(m.p),1200)
                self.assertGreater(len(m.p),400)
                np.testing.assert_allclose(np.ptp(m.p,axis=0)[[0,2]],fb.dimensions(code,value))
                self.assertTrue(np.all(np.isfinite(m.p)))
                self.assertLess(max(m.tm),len(getattr(m,'materials',signmesh.MATERIALS)))


class SharedSourceTest(unittest.TestCase):
    def test_require_evidence_and_keep_only_longest_nearby_segment(self):
        tags = dict(highway='tertiary', cycleway='shared_lane')
        for change in (dict(access='private'),dict(bridge='yes'),dict(motorroad='yes'),
                       dict(cycleway='track'),dict(highway='motorway'),dict(oneway='yes'),
                       {'access:conditional':'no @ (Mo-Fr)'},dict(lit='yes'),dict(lanes='4')):
            self.assertFalse(builder.eligible(dict(tags,**change)))
        def line(key, end):
            return dict(tags=tags,id=key,geometry=[dict(lon=2.,lat=47.),dict(lon=end,lat=47.)])
        rows = [line(3,2.004),line(2,2.011),line(1,2.001)]
        def extract(ways):
            return builder.build(dict(elements=ways,osm3s={'timestamp_osm_base':'test'}))['traces']
        self.assertEqual(extract(rows),extract(rows[::-1]))
        self.assertEqual(list(extract(rows)),[2])


class SharedLaneTest(unittest.TestCase):
    def setUp(self):
        self.traces = {1:[e7(-25,0),e7(0,0),e7(25,0)]}
        mock = patch.object(fb,'_traces',return_value=('test',self.traces))
        mock.start()
        self.addCleanup(mock.stop)
        self.line = road(1,(-100,0),(100,0))

    def test_reverse_and_shift(self):
        events = boards([self.line])
        reversed_events = boards([road(1,(100,0),(-100,0))])
        self.assertEqual(len(events),2)
        for event,rev in zip(events,reversed_events):
            self.assertEqual(event.code,'C50')
            self.assertEqual(event.key,rev.key)
            np.testing.assert_allclose(event.line,rev.line)
            self.assertAlmostEqual(event.station,88.,places=3)

    def test_no_restricted_urban_fast_or_unverified_route(self):
        for spec in (dict(cls='motorway'),dict(cls='trunk'),dict(cls='primary'),dict(urban=True),
                     dict(oneway=True),dict(link=True),dict(kmh=90),dict(kmh=30),dict(width=8),
                     dict(median=4),dict(lanes=3),dict(kind='unpaved')):
            self.assertFalse(boards([road(1,(-100,0),(100,0),**spec)]))
        for tags in (dict(expressway=True),dict(motorroad=True),dict(bicycle='no'),dict(access='private')):
            self.assertFalse(boards([self.line],tags={1:tags}))
        self.assertFalse(boards([self.line],roundabouts={1}))
        self.assertFalse(boards([self.line],policy=fb.SharePolicy(enabled=False)))
        self.assertFalse(boards([self.line,self.line]))
        self.assertFalse(boards([road(1,(-100,4),(100,4))]))
        self.assertFalse(boards([road(2,(-100,0),(100,0))]))

    def test_seam_ownership(self):
        lines = [self.line]
        events = boards(lines)
        def emit(box, country='FR'):
            mesh = signmesh.Mesh()
            records = frpanels.place(events,lines,box,mesh,country_at=lambda *_:country)
            return [r['id'] for r in records]
        self.assertEqual(len(emit(BOX)),2)
        self.assertFalse(emit(BOX,'SE'))
        left,right = (-200.,-200.,0.,200.), (0.,-200.,200.,200.)
        self.assertEqual(sorted(emit(left)+emit(right)), sorted(emit(BOX)))
        self.assertEqual(sorted(emit(right)+emit(left)), sorted(emit(BOX)))


if __name__ == '__main__':
    unittest.main()
