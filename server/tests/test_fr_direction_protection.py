"""French route guides and reservation space on the same pavement."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
import audit_fr_decisions as audit
import exitsigns
import frdecisions
import frhighwaysigns
import frinterchange
import signroads
import throughsigns
from test_fr_decision_audit import row_a75
from test_fr_entry_gantries import FRAME, BOX, context, flat
from test_fr_gantry_sharing import fixture, layout


class ProtectionTest(unittest.TestCase):
    def test_choose_shoulder_arm_over_post_in_two_metre_reservation(self):
        sources, rows = fixture()
        fid, spec, line, width = rows[1]
        for gap in (2., 9.):
            with self.subTest(gap=gap):
                pair = signroads.Pavements([rows[0], (fid, spec, line-[0., 10.-gap, 0.], width)])
                sign, = layout(sources[:1], pair)
                posts = frhighwaysigns.support_plan(sign)['posts']
                if gap == 2.:
                    self.assertEqual(sign.get('fr_support'), 'cantilever')
                    self.assertEqual(len(posts), 1)
                else:
                    self.assertEqual(len(posts), 2)
                    self.assertGreaterEqual(-posts[0][0], 5.+1.5)
                self.assertGreaterEqual(sign['bottom']-sign['centre'][2], 6.)

    def test_verified_guide_must_survive_export_with_arrows_over_paint(self):
        import franceroads
        import frentrygantries
        ctx = context()
        guide, = frentrygantries.placements(FRAME, ctx, BOX, flat)
        sign = frhighwaysigns.finalize(guide)
        rendered = audit.panels(sign)
        width, count = franceroads.paint_layout(ctx.pavements()[0][1])
        self.assertEqual(count, 2)
        self.assertAlmostEqual(rendered[0]['down'][0], -width/4, delta=.01)
        self.assertTrue(rendered[0]['toll'])
        self.assertFalse(rendered[1]['toll'])
        diagram = dict(stage='advance', delivered=True, covers=[0,1], issues=[], lead_m=600.)
        self.assertIn('missing_verified_final', audit.classify([diagram], True, 90., (), verified=True)[1])

    def test_assigned_versus_ordinary_exit_arrow_counts(self):
        row = row_a75()
        faces = [dict(routes=['A75'], names=['Montpellier'], turn=None, down=[-1.6, 1.6]),
                 dict(routes=['A75'], names=['Rodez'], turn=1, down=[])]
        # A new exit lane has yet to open. Its diagonal arrow is not over
        # a third lane on the two-lane carriageway.
        separate = dict(row, kind='exit')
        self.assertNotIn('lane_arrow_count', audit.check_faces(separate, faces, 2, 7., True)[0])
        self.assertIn('lane_arrow_count', audit.check_faces(row, faces, 2, 7., True)[0])

    def test_toll_legend_drawn_only_on_verified_branch(self):
        row = row_a75()
        path = exitsigns._xy(FRAME, row['approach'])
        spec = signroads.Spec(7., 'motorway', True, 1, True, lanes=1)
        line = np.c_[path[:-1], np.zeros(len(path)-1)]
        paved = signroads.Pavements([('osm:w754390777:0', spec, line, 7.)])
        q, travel, _ = exitsigns._station(path, exitsigns._station_data(path)[2][-1] - 600.)
        match = throughsigns._candidate(paved, q, travel, [754390777], exact=True, link=True)
        for straight in (0, 1):
            with self.subTest(straight=straight):
                sign, reason = frdecisions._diagram(FRAME, dict(row, straight=straight), 600, match, paved,
                                                    flat, (), -1, None)
                self.assertEqual(reason, 'placed')
                old = frhighwaysigns.toll_inset
                with patch.object(frhighwaysigns, 'toll_inset', wraps=old) as toll:
                    shape = frinterchange.mesh([sign], (0., 0., 0.))
                    self.assertTrue(np.isfinite(shape[0]).all())
                    self.assertEqual(toll.call_count, 1)
                self.assertEqual([f['toll'] for f in audit.panels(sign)], [straight == 0, straight == 1])

    def test_an_unnumbered_roadside_bifurcation_still_points_at_its_exit(self):
        label = dict(names=['Bordeaux'], routes=['A89'])
        for side in (-1, 1):
            sign = dict(kind='exit', label=label, side=side)
            face, = audit.panels(sign)
            self.assertEqual(face['turn'], side)
            early, = audit.panels(dict(sign, kind='advance', distance='500 m'))
            self.assertEqual(early['serves'], side)
            self.assertIsNone(early['turn'])

    def test_one_sided_advance_reports_actual_post_and_served_side(self):
        row = row_a75()
        rows = context().pavements()
        path = exitsigns._xy(FRAME, row['approach'])
        q, travel, _ = exitsigns._station(path, exitsigns._station_data(path)[2][-1] - 30.)
        sign = dict(id=-row['branches'][1]['way'], kind='advance', distance='500 m',
                    label=dict(routes=['A75'], names=['Rodez']), centre=[*q, 0.], road_point=q,
                    travel=travel, width=3., height=2., bottom=6., side=1,
                    fr_advance_arm=dict(post=5.5, left=-2., beam=6.6, base=0.))
        info = audit.inspect(FRAME, row, path, sign, rows, ())
        self.assertEqual(info['covers'], [1])
        self.assertEqual(info['issues'], [])
        self.assertEqual(info['support']['posts_m'], [5.5])
        xy = q + .39*travel + 5.5*np.array([travel[1], -travel[0]])
        self.assertEqual(info['support']['locations'][0][:2], audit.point(FRAME, xy))


if __name__ == '__main__':
    unittest.main()
