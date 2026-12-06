import unittest

import numpy as np

import fast
import geodesy
import postboxes
import roadmesh
import roads
import sidewalks
import signplacement


class PostBoxSupportTest(unittest.TestCase):
    frame = geodesy.EnuFrame(43.4823, -1.4825)

    @staticmethod
    def mailbox(group, x, y):
        height = 1.56 if group == 'postbox_us' else 1.60
        return [group, x, y, 1.15, 30., 1., height, .1]

    def terrain(self, la, lo):
        x, y, _ = self.frame.geodetic_to_enu(la, lo, np.zeros_like(la))
        return 1. + .019 * x - .012 * y + .025 * np.cos(y)

    def test_verge_uses_the_drawn_terrain_lattice(self):
        boxes = [self.mailbox(group, i, 5.6) for i, group in enumerate(sorted(postboxes.GROUPS))]
        extra = ['bench', 4., 7., 11., 0., 1., .88, 0.]
        rows = [*boxes, extra]

        for cell in (1, 2):
            def ground(x, y):
                return roadmesh.drawn_ground(self.frame, self.terrain, np.c_[x, y], 1 / 32, cell)

            actual = postboxes.ground_rows(rows, [], ground)
            self.assertEqual([r[0] for r in actual], [r[0] for r in rows])
            for row in actual[:-1]:
                x, y, z = row[1:4]
                self.assertLess(abs(z - ground(np.array([x]), np.array([y]))[0]), .02)
                self.assertNotEqual(z, 1.15)
            self.assertIs(actual[-1], extra)
            self.assertTrue(all(row[3] == 1.15 for row in boxes))

    @unittest.skipUnless(getattr(fast._ef, 'VERSION', 0) >= sidewalks.V2_NATIVE, 'native sidewalk mesh')
    def test_only_the_rendered_sidewalk_raises_a_mailbox(self):
        def ground(x, y):
            return np.full_like(x, 1.)

        walk = {'pts': np.array([[-10., 6.5, 0.], [10., 6.5, 0.]]), 'side': 1, 'w': 2.,
                'height': .15, 'caps': (True, True), 'europe': True}
        boxes = [self.mailbox('fr_postbox', 0., 6.5), self.mailbox('postbox_eu', 0., 9.)]
        self.assertEqual([r[3] for r in postboxes.ground_rows(boxes, [], ground)], [1., 1.])

        def drape(walks):
            roads.drape_walks(self.frame, None, walks, ground)

        on, off = postboxes.ground_rows(boxes, [walk], ground, drape=drape)
        self.assertTrue(np.all(walk['pts'][:, 2] == 0.))
        self.assertAlmostEqual(on[3], 1.15, delta=.02)
        self.assertEqual(off[3], 1.)

        drape([walk])
        self.assertEqual(postboxes.ground_rows(boxes, [walk], ground), [on, off])

        if sidewalks.V2:
            wide = dict(walk, front_widths=[(0., 7.), (1., 7.)])
            storefront = self.mailbox('fr_postbox', 0., 11.5)
            adjusted = postboxes.ground_rows([storefront], [wide], ground, drape=drape)
            self.assertGreater(adjusted[0][3], 1.14)

    def test_finished_pavement_clears_the_whole_cabinet(self):
        pavement = signplacement.pavement([(4., np.array([[-8., 0.], [8., 0.]]))],
                                          [np.array([[-2., 4.], [2., 4.], [2., 5.], [-2., 5.]])])
        boxes = [self.mailbox('postbox_eu', 0., 5.22), self.mailbox('postbox_us', 0., 5.60)]
        fixed = postboxes.ground_rows(boxes, [], lambda x, y: np.zeros_like(x), pavement=pavement)
        self.assertEqual([r[0] for r in fixed], ['postbox_us'])


if __name__ == '__main__':
    unittest.main()
