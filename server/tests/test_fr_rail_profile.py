"""The final 3-D span, its anchors, the inferred shoulder and its owner."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import numpy as np

import euguardrails as eu
import fast
import franceroads
import frmedians
import guardrails
import medians
from test_fr_shoulders import TWO, LINE, render
from test_france_roads import french_features
from test_medians import BOX, line, spec

sys.path.append(str(Path(__file__).resolve().parents[2]/'tools'))
import build_europe_guardrails as assets


class FrenchRailProfile(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(eu, 'country_at', return_value='FR'))
        self.enterContext(patch.object(eu, 'enabled', return_value=True))
        self.enterContext(patch.object(eu, '_french_stations', side_effect=lambda f,p: np.ones(len(p), bool)))
        self.enterContext(patch.object(franceroads, 'ON', True))

    def test_separate_levels_and_city_shoulder(self):
        urban = TWO._replace(urban=True)
        self.assertGreater(len(render(urban)), 90)
        self.assertGreater(len(render(TWO._replace(median=11.))), 90)
        self.assertFalse(render(TWO))
        def crossing(z):
            return [('cross', urban._replace(width=6., cls='secondary', oneway=False),
                     np.array([[0.,-30.,z],[0.,30.,z]]), 1.)]
        for z in (0., 6., -6.):
            rows = render(urban, other=crossing(z))
            self.assertEqual(any(abs(r[1]) < 3. for r in rows), z != 0.)
            stacked = render(urban, decks=[dict(n=LINE*.1+[0.,0.,z],w=10.)])
            self.assertEqual(any(abs(r[1]) < 3. for r in stacked), z != 0.)

    def test_one_terminal_at_each_true_end_no_wedges_at_the_seam(self):
        sp = TWO._replace(urban=True)
        p = LINE*.5
        all_rows = render(sp, p)
        halves = (render(sp,p,(-140.,-70.,0.,70.)), render(sp,p,(0.,-70.,140.,70.)))
        self.assertEqual(sorted(halves[1]+halves[0]), sorted(all_rows))
        self.assertEqual([r[0] for r in all_rows if r[0] != eu.group_index('FR')],
                         [guardrails.G_FR_END, guardrails.G_FR_START])
        for tip, neighbour in [(all_rows[0],all_rows[1]),(all_rows[-1],all_rows[-2])]:
            self.assertLess(np.linalg.norm(np.subtract(tip[1:4],neighbour[1:4])),3.)
        self.assertEqual(render(sp, LINE*0.01), [])

    def test_both_bend_directions_keep_rigid_modules_together(self):
        sp = TWO._replace(urban=True)
        angle = np.linspace(-.86, .86, 20)
        for sign in (-1, 1):
            p = np.c_[37.*np.sin(angle), sign*37.*(1.-np.cos(angle)), np.zeros(len(angle))]
            got = render(sp, p)
            self.assertGreater(len(got), 14)
            distances = np.linalg.norm(np.diff(np.asarray(got)[:,1:4], axis=0), axis=1)
            self.assertLess(distances.max(), 2.81)
            self.assertTrue(all(r[0] == eu.group_index('FR') for r in got[1:-1]))

    def test_keep_clear_access_across_two_owners(self):
        sp = TWO._replace(urban=True)
        cut = np.array([[0.,0.,0.],[0.,-35.,0.]])
        kwargs = dict(roadside={'drives':[(cut, 2.)]})
        rows = render(sp, **kwargs)
        self.assertTrue(rows)
        self.assertGreater(min(abs(r[1])-1.5 for r in rows), 2.)
        self.assertEqual(sorted(rows), sorted(render(sp,box=(-140.,-70.,0.,70.),**kwargs)
                                              + render(sp,box=(0.,-70.,140.,70.),**kwargs)))

    def test_follow_only_the_source_pavement_widening(self):
        xy = np.array([[0.,0.],[0.,30.],[0.,74.]])
        taper = [(np.array([6.07]), xy[1:])]
        crossing = [(9., np.array([[0.,30.],[30.,30.]]))]
        for side in (-1.,1.):
            edge = medians.fitted_road_edge(xy, 5.44, side, taper+crossing, setback=.60)
            np.testing.assert_allclose(edge[:,0], -side*np.array([6.04,6.67,6.67]))
            self.assertTrue(np.all(np.abs(edge[1:,0]) > 6.07 + .18))

    def test_tapered_ramp_pairing_uses_the_actual_source_axis(self):
        from test_fr_link_medians import pair
        import frshoulders
        link = pair()[0][1]
        threshold = frmedians.link_width(link) + frmedians.LINK_MAX_GAP_M
        for spacing, independent in ((threshold + .6, True), (threshold - .6, False)):
            paths = pair(spacing)
            key, spec, line, _ = paths[0]
            shoulder = frshoulders.Context(paths, ())
            verge = np.array([[0., spec.width/2. + 2.5, 0.]])
            keep, _ = shoulder.keep(key, spec, line, np.array([160.]), 1, verge,
                                    np.array([[0., 1.]]), np.array([0]))
            self.assertEqual(keep.tolist(), [independent])

    def test_inward_support_retry_cannot_enter_widened_pavement(self):
        import furniture
        points = np.array([[[0., 6., 0.], [-1.5, 6., 0.], [1.5, 6., 0.]]])
        clearance = furniture.RoadClearance([(5.4, LINE[:, :2])])._fast
        def ground(xyz):
            return np.where(xyz[:, 1] > 5.7, -1., 0.)
        samples = (points, -np.ones((1, 3)), np.array([[0., 1., 0.]]), ground, 1.)
        self.assertTrue(eu.fit_french_verge(*samples)[2][0])
        self.assertFalse(eu.fit_french_verge(*samples, widened=clearance)[2][0])

    def test_reject_orphan_mapped_wedges(self):
        def raw(group,x,rank):
            return [group,x,2.,0.,0.,0.,.9,rank, 1.,0.,0.,0.,1.,0.,0.,0.,1.]
        self.assertEqual(guardrails._french_anchors(None, [raw(1,1.,.2)]), [])
        clipped = [raw(1,1.,.2),raw(0,2.5,.2),raw(0,5.3,.4),raw(0,8.1,.6),raw(2,9.6,.6)]
        result = guardrails._french_anchors(None, clipped)
        self.assertEqual([r[0] for r in result], [guardrails.G_FR_START,0,guardrails.G_FR_END])

    def test_no_jump_or_swap_across_adjacent_level(self):
        rows = np.array([[x,0.,z,1.,0.,0.,1.] for x,z in
                         [(-2.8,0.),(0.,.16),(2.8,0.),(-2.8,4.),(0.,4.),(2.8,4.)]])
        solve = fast._ef.fr_rail_profile
        got = solve(rows)
        self.assertLess(got[1,0], .16)
        self.assertGreaterEqual(got[1,0], .115)
        self.assertTrue((got[3:,0] == 4.).all())
        self.assertEqual(got[:,4].tolist(), [1,0,2,1,0,2])
        np.testing.assert_array_equal(got,solve(rows[::-1])[::-1])
        self.assertEqual(solve(rows[:1])[0,4], 0.)
        with self.assertRaises(ValueError):
            solve(rows[:,:5])

    def test_compact_three_uses_paint_and_never_widens(self):
        def selected(measured, other):
            paths = [(name,frmedians.CorridorSpec(*spec(width=13.4, lanes=3, d=d)._replace(
                france=True,kmh=110,cls='trunk')),line(x),0.) for name,d,x in [('a',1,5.),('b',other,-5.)]]
            f = french_features([p[:,:2] for _,_,p,_ in paths],['trunk']*2)
            if measured:
                f.attrs['osm_width'] = np.full(2,13.4)
            seen = {fid:(f,i,sp) for i,(fid,sp,*_) in enumerate(paths)}
            chosen = {}
            frmedians._compact_mainline(paths,seen,chosen)
            return paths,chosen
        paths, changed = selected(False,-1)
        self.assertEqual(set(changed),{'a','b'})
        for _,sp,p,_ in paths:
            self.assertAlmostEqual(sp.width,13.4)
            self.assertEqual(franceroads.paint_layout(sp),(9.9,3))
            edges = [q for rule,_,q in franceroads.paint(sp,p) if rule.get('side') == sp.dir]
            self.assertTrue(edges)
            np.testing.assert_allclose(np.abs(edges[0][:,0]),.9)
        self.assertGreater(len(medians.modules(paths,BOX,country='FR')), 50)
        self.assertFalse(selected(True,-1)[1])
        self.assertFalse(selected(False,1)[1])

    def test_end_colliders_match_visual_span(self):
        for part in ('start','end'):
            hi,lo,col = assets.anchor(part),assets.anchor(part,False),assets.anchor(part,collider=True)
            for obj in (hi,lo,col):
                pts = np.asarray(obj.p)
                self.assertEqual((pts[:,0].min(),pts[:,0].max()),(-1.5,1.5))
                self.assertAlmostEqual(pts[:,2].max(),.77)
                self.assertLess(pts[:,2].min(),0.)
                np.testing.assert_allclose(np.linalg.norm(obj.n,axis=1),1.)
            self.assertLess(len(lo.p),len(hi.p))
            self.assertEqual(sum(map(len,col.tri.values())),12)


if __name__=='__main__':
    unittest.main()
