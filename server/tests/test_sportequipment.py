import math
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import sportequipment as equipment


class SportsEquipmentTest(unittest.TestCase):
    def test_soccer_goals_follow_yaw_and_leave_nets_out_of_collision(self):
        origin = (240., -900., 15.)
        item = {'kind': 'soccer_goal', 'x': 35., 'y': -12., 'width': 7.32}

        def make(yaw):
            return equipment.build([{**item, 'yaw': yaw}], lambda xy: xy + origin[:2],
                                   lambda xy: np.full(len(xy), origin[2]), origin)

        p, t, _, names, mat = make(0.)
        self.assertLess(float(p[:, 0].min()), 33.1)
        self.assertLess(float(p[:, 0].max()), 35.1)
        self.assertLess(float(make(math.pi)[0][:, 0].min()), 35.0)
        self.assertGreater(float(make(math.pi)[0][:, 0].max()), 36.9)
        self.assertEqual({names[i] for i in mat}, {'bne_steel_white', 'bne_fr_fence_mat_white'})
        cp, ct, cm = equipment.collision(make(0.))
        self.assertLess(len(ct), len(t))
        self.assertEqual({names[i] for i in cm}, {'bne_steel_white'})
        self.assertLess(ct.max(), len(cp))

    def test_tennis_posts_plant_on_each_side_and_keep_the_sag(self):
        item = {'kind': 'tennis_net', 'x': 0., 'y': 0., 'width': 12.}
        p, t, _, _, materials = equipment.build([item], lambda xy: xy, lambda xy: xy[:, 1] * .03, (0., 0., 0.))
        post = p[t[materials == equipment.DARK]].reshape(-1, 3)
        self.assertAlmostEqual(float(post[post[:, 1] < 0, 2].min()), -.26, places=5)
        self.assertAlmostEqual(float(post[post[:, 1] > 0, 2].min()), .10, places=5)
        tape = p[t[materials == equipment.ROPE]].reshape(-1, 3)
        self.assertLess(float(tape[np.abs(tape[:, 1]) < .05, 2].max()), 1.13)
        self.assertGreater(float(tape[np.abs(tape[:, 1]) > 5.95, 2].min()), 1.20)

    def test_basket_rim_projects_over_the_court_at_regulation_height(self):
        item = {'kind': 'basketball_hoop', 'x': 5., 'y': 0.}
        p, t, _, _, materials = equipment.build([item], lambda xy: xy, lambda xy: np.zeros(len(xy)), (0., 0., 0.))
        rim = p[t[materials == equipment.ORANGE]].reshape(-1, 3)
        self.assertAlmostEqual(float(rim[:, 0].max()), 5.6166, places=5)
        self.assertAlmostEqual(float(rim[:, 2].max()), 3.074, places=5)


if __name__ == '__main__':
    unittest.main()
