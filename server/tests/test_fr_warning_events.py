"""Connected warning profiles, real French pavement tapers and mount geometry."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).parent)]
import fast
import franceroads as fr
import frpanels
import frwarningevents as warnings
import lanesections
import osmtags
import railtags
import roads
import signmesh
import signpanels
from test_roadlanes import highway
from test_roads import FRAME, flat, rules

BOX = (-100., -3000., 15000., 3000.)


def divided(lines, lanes, direction=1, flags=()):
    f = highway(lines, direction=direction, flags=flags)
    osmtags.join(f, {i+1: {'lanes': n} for i,n in enumerate(lanes) if n})
    return f


def segment(fid, xyz, kmh=130., *, sense=1, family=3):
    sp = roads.Spec(14., 'paved', False, 'motorway', True, dir=sense, kmh=kmh, france=True)
    return warnings.Segment(fid, sp, np.asarray(xyz,float), sense, family, kmh)


def alternating(radius, sign, repeats=2):
    # Tangent-connected circular arcs separated by straight runs.
    angle=0.
    xyz=[(0.,0.,0.), (540.,0.,0.)]
    for _ in range(repeats):
        for delta in [10./radius*sign]*int(.9*radius/10.)+[0.]*4:
            angle+=delta
            x,y,z=xyz[-1]
            xyz.append((x+10*np.cos(angle),y+10*np.sin(angle),z))
        sign=-sign
    x,y,z=xyz[-1]
    xyz.append((x+500*np.cos(angle),y+500*np.sin(angle),z))
    return np.asarray(xyz)


class FrenchWarnings(unittest.TestCase):
    def setUp(self):
        # The fixture's artificial frame is independent of the French boundaries.
        self.enterContext(patch.object(fr, 'ON', True))
        self.enterContext(patch.object(fr, 'french_feature', return_value=True))

    def test_split_placement_both_sides_and_taper_station(self):
        for place, side in [('left_of:2','right'),('right_of:2','left')]:
            f = divided([[(0,0),(1400,0)]],[2])
            parts=np.empty(1,object)
            parts[0]=[(0.,.6,'1',{'lanes':'3','placement':place}),(.6,1.,'2',{'lanes':'2'})]
            f.attrs[railtags.LANE_PARTS]=parts
            split=lanesections.split(f)
            events=warnings.plans(FRAME,[split,f],BOX,flat)
            self.assertEqual(len(events),3)
            fixed=next(e for e in events if not e.plate)
            self.assertEqual(fixed.value,(3,2,side))
            self.assertEqual(fixed.shift,0.)
            taper=lanesections.profile(split,0)['reach'][1]
            self.assertAlmostEqual(taper,80.)
            self.assertAlmostEqual(fixed.station,fr.stations(fixed.line)[-1]*.6-taper,delta=.15)
            self.assertEqual({e.plate for e in events},{None,('M1',200.),('M1',400.)})
            for event in events:
                if event.plate:
                    for station, distance, *_ in signpanels.stations(event,68.):
                        self.assertAlmostEqual(station+distance,fixed.station)
            self.assertEqual([e.key for e in events],[e.key for e in warnings.plans(FRAME,[f,split],BOX,flat)])

    def test_reversed_direction_variant_and_real_panel_mesh(self):
        f=divided([[(900,0),(0,0)],[(1400,0),(900,0)]],[4,3],-1)
        events=warnings.plans(FRAME,[f],BOX,flat)
        self.assertEqual([e.value for e in events],[(4,3,'left')]*3)
        mesh=signmesh.Mesh((0.,0.,0.))
        output=frpanels.place(events,[],BOX,mesh,country_at=lambda *_:'FR',
                              ground=lambda x,y:np.zeros(np.shape(x))+10.)
        self.assertEqual(len(output),3)
        self.assertTrue(all(r['into'][0]>.99 for r in output))
        self.assertTrue(all(r['pos'][1]<0 for r in output))
        self.assertEqual([r.get('plate') for r in output],[None,['M1','200 m'],['M1','400 m']])
        self.assertTrue(len(mesh.t)>100)

    def test_no_invented_lane_ending(self):
        for counts in ([3,None],[None,2],[2,3],[3,3],[4,2]):
            f=divided([[(0,0),(900,0)],[(900,0),(1300,0)]],counts)
            self.assertEqual(warnings.plans(FRAME,[f],BOX,flat),[])
        f=divided([[(0,0),(900,0)],[(900,0),(1300,0)]],[3,2])
        f.attrs[railtags.lane_attr('turn:lanes')]=np.array(['through|through|slight_right',''])
        self.assertEqual(warnings.plans(FRAME,[f],BOX,flat),[])

    def test_fork_and_continuing_auxiliary_override_a_source_change(self):
        f=divided([[(0,0),(900,0)],[(900,0),(1300,0)],[(900,0),(1100,-70)]],[3,2,1])
        f.rules['subclass']=rules([(2,'link')])
        self.assertEqual(warnings.plans(FRAME,[f],BOX,flat),[])
        g=divided([[(0,0),(900,0)],[(900,0),(1300,0)]],[3,2])
        plan=dict(mains={'id000','id001'},french=True,ramp='ramp',lane_continuation=True)
        self.assertEqual(warnings.plans(FRAME,[g],BOX,flat,merge_layouts=[plan]),[])

    def test_speed_taper_preserves_evidence_but_moves_both_plates(self):
        # A speed profile makes a previously confirmed three-lane run
        # shorter than 150 m at full width. The mapped counts still hold.
        from dataclasses import replace
        a = replace(segment('before', [(0,0,0), (188,0,0)]), lanes=3, side=1, taper=65.,
                    speed_extension=43.)
        b = replace(segment('after', [(188,0,0), (470,0,0)]), lanes=2, side=1)
        events = warnings._plan([a,b], BOX)
        self.assertEqual([(e.station, e.plate) for e in events], [(123.,None),(23.,('M1',100.))])
        self.assertTrue(all(e.value == (3,2,'left') for e in events))
        self.assertEqual(warnings._plan([a,replace(b, lanes=3)], BOX), [])
        self.assertEqual(warnings._plan([replace(a,speed_extension=0.),b], BOX), [])
        # A longer blend leaves no safe 100 m advance and pole search.
        only = warnings._plan([replace(a,taper=95.,speed_extension=73.),b], BOX)
        self.assertEqual([(e.station,e.plate) for e in only], [(93.,None)])

    def test_short_recovery_and_limited_approach(self):
        f=divided([[(0,0),(400,0)],[(400,0),(500,0)],[(500,0),(1100,0)]],[3,2,3])
        self.assertEqual(warnings.plans(FRAME,[f],BOX,flat),[])
        g=divided([[(0,0),(390,0)],[(390,0),(800,0)]],[3,2])
        self.assertEqual({e.plate for e in warnings.plans(FRAME,[g],BOX,flat)},{None,('M1',200.)})

    def test_lane_gain_limits_the_available_approach(self):
        f=divided([[(0,0),(900,0)],[(900,0),(1180,0)],[(1180,0),(1800,0)]],[2,3,2])
        events=warnings.plans(FRAME,[f],BOX,flat)
        self.assertEqual({e.plate for e in events},{None,('M1',100.)})
        self.assertTrue(all(e.station-e.shift>=900. for e in events))

    def test_seam_and_unsolved_deck_never_uses_a_dem_trough(self):
        f=divided([[(0,0),(500,0)],[(500,0),(700,0)],[(700,0),(1000,0)],[(1000,0),(1400,0)]],
                  [3,3,3,2],flags=[(1,'is_bridge')])
        left=(-50.,-30.,660.,30.)
        right=(660.,-30.,1500.,30.)
        all_events=warnings.plans(FRAME,[f],BOX,flat)
        self.assertTrue(all(np.isfinite(e.line).all() for e in all_events))
        self.assertEqual({e.plate for e in all_events},{None,('M1',200.)})
        for order in ((left,right),(right,left)):
            ids={e.key for box in order for e in warnings.plans(FRAME,[f],box,flat)}
            self.assertEqual(ids,{e.key for e in all_events})
        xy=f.parts(1)[0][0]
        x,y,_=FRAME.geodetic_to_enu(xy[:,1],xy[:,0],0.)
        solved=('id001',roads.bridge_specs(f)[1],np.column_stack((x,y)),np.full(len(x),10.),FRAME.lon0)
        self.assertEqual(len(warnings.plans(FRAME,[f],BOX,flat,chunks=[solved])),3)

    def test_downhill_only_sustained_and_connected(self):
        x=np.arange(0.,2301.,10.)
        line=np.column_stack((x,x*0.,200.-.05*np.clip(x-600.,0.,1200.)))
        self.assertEqual(warnings._plan([segment('reverse',line[::-1])],BOX),[])
        events=warnings._plan([segment('a',line[:96]),segment('b',line[95:])],BOX)
        self.assertEqual([e.code for e in events],['A16']*3)
        self.assertTrue(all(e.value==5 for e in events))
        self.assertEqual([e.plate for e in events if e.plate[0]=='M1'],[('M1',200.),('M1',400.)])
        extent=next(e for e in events if e.plate[0]=='M2')
        self.assertAlmostEqual(extent.plate[1],1200.,delta=35.)
        self.assertTrue(all(row[1]==extent.plate[1] for row in signpanels.stations(extent,68.)))
        line[:,2]=200.
        line[70:76,2]=120.
        self.assertEqual(warnings._plan([segment('spike',line)],BOX),[])
        line[70:76,2]=np.nan
        self.assertEqual(warnings._plan([segment('missing deck',line)],BOX),[])

    def test_curves_use_first_turn_and_measured_extent(self):
        for sign,code in ((1,'A1D'),(-1,'A1C')):
            path=alternating(250.,sign)
            events=warnings._plan([segment('a',path[:25]),segment('b',path[24:])],BOX)
            self.assertEqual([e.code for e in events],[code])
            event=events[0]
            self.assertEqual(event.plate[0],'M2')
            self.assertTrue(440.<event.plate[1]<560.)
        self.assertEqual(warnings._plan([segment('gentle',alternating(1400.,-1))],BOX),[])
        self.assertEqual(warnings._plan([segment('single',alternating(250.,1,1))],BOX),[])
        long=warnings._plan([segment('long',alternating(250.,1,38))],BOX)
        self.assertTrue(9600.<long[0].plate[1]<10100.)

    def test_disabled_and_non_french(self):
        f=divided([[(0,0),(900,0)],[(900,0),(1250,0)]],[3,2])
        with patch.object(fr,'ON',False):
            self.assertEqual(warnings.plans(FRAME,[f],BOX,flat),[])
        with patch.object(fr,'french_feature',return_value=False):
            self.assertEqual(warnings.plans(FRAME,[f],BOX,flat),[])

    def test_invalid_native_input(self):
        with self.assertRaises(ValueError):
            fast._ef.road_warning_events(np.zeros((1,3)),[(1,3,2,1,60.,130.)])


if __name__=='__main__':
    unittest.main()
