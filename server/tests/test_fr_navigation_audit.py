import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
import audit_fr_navigation as nav


class NavigationTests(unittest.TestCase):
    def test_same_decision_at_a_seam(self):
        one = dict(id='fork', incoming=dict(fid='in', dir=1), branches=[dict(turn='right', names=['Église'])],
                   point=[1., 47.], junction='intersection', signs=[], reason='placement_or_owner')
        sign = dict(id='a', kind='direction', panels=[dict(turn='right', names=['EGLISE'])], delivered=True,
                    lead_m=12., point=[1., 46.99989], tile=[1, 2])
        two = dict(one, signs=[sign])
        row, = nav.combine([one, two])
        self.assertEqual('signed', row['status'])
        missing, = nav.combine([dict(two, signs=[dict(sign, delivered=False)])])
        self.assertIn('missing_mesh', missing['issues'])
        wrong, = nav.combine([dict(two, signs=[dict(sign, panels=[dict(turn='left', names=['EGLISE'])])])])
        self.assertIn('wrong_direction', wrong['issues'])
        duplicate, = nav.combine([two, dict(two, signs=[dict(sign, tile=[2, 2])])])
        self.assertIn('duplicate', duplicate['issues'])

    def test_inventory_cannot_hide_missing_branches(self):
        s = dict(stage='final', delivered=True, lead_m=35., covers=[0], issues=[])
        self.assertIn('sign_spacing', nav.spacing([s, dict(s, lead_m=43., covers=[1])]))
        self.assertFalse(nav.spacing([s, dict(s, stage='advance', lead_m=180.)]))

    def test_corridor_between_samples_and_polygon_hole(self):
        hit = nav.selector({'type':'LineString', 'coordinates':[[.1, 49.], [.3, 49.]]}, 90.)
        self.assertTrue(hit(.2, 49.0002))
        self.assertFalse(hit(.2, 49.01))
        inside = nav.selector(dict(type='Polygon', coordinates=[
            [[0, 0], [4, 0], [4, 4], [0, 4], [0, 0]], [[1, 1], [3, 1], [3, 3], [1, 3], [1, 1]]]), 0.)
        self.assertTrue(inside(.5, .5))
        self.assertFalse(inside(2., 2.))
