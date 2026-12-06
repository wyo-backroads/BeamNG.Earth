"""Sports markings fit realistic mapped footprints and recognize the mapped game."""

import unittest

import numpy as np

import sportlayouts


class SportLayoutTest(unittest.TestCase):
    def test_compact_and_full_size_markings_stay_on_the_playing_area(self):
        sites = {
            'tennis': (26., 14.), 'basketball': (30., 16.), 'soccer': (109., 70.),
            'american_football': (114., 52.), 'athletics': (178., 94.),
            'baseball': (120., 106.), 'softball': (88., 70.), 'rugby': (128., 75.),
            'padel': (22., 11.), 'pickleball': (15., 8.), 'handball': (44., 23.),
            'volleyball': (20., 11.), 'beachvolleyball': (18., 10.), 'futsal': (42., 21.),
            'field_hockey': (100., 59.), 'cricket': (145., 135.),
        }
        for sport, available in sites.items():
            minimum = sportlayouts._LAYOUTS[sport][1:]
            for length, width in (available, minimum):
                with self.subTest(sport=sport, length=length, width=width):
                    layout = sportlayouts.layout(sport, length, width)
                    self.assertLessEqual(layout.length, length)
                    self.assertLessEqual(layout.width, width)
                    for line in layout.lines:
                        self.assertGreater(line.width, 0.)
                        self.assertGreaterEqual(len(line.points), 2)
                        self.assertTrue(np.isfinite(line.points).all())
                        self.assertLessEqual(abs(line.points[:, 0]).max(), layout.length / 2. + 1.e-8)
                        self.assertLessEqual(abs(line.points[:, 1]).max(), layout.width / 2. + 1.e-8)

    def test_straight_running_lane_widths_and_oval_infield(self):
        straight = sportlayouts.layout('running', 65., 4.88, straight=True)
        self.assertEqual(straight.shape, 'rect')
        self.assertEqual(straight.track_width, 0.)
        self.assertEqual(len(straight.lines), 6)  # perimeter, three lane dividers, start and finish
        single = sportlayouts.layout('running', 65., 1.15, straight=True)
        self.assertEqual(len(single.lines), 3)  # only perimeter, start and finish
        oval = sportlayouts.layout('athletics', 178., 94.)
        self.assertEqual(oval.shape, 'stadium')
        self.assertAlmostEqual(oval.track_width, 8. * 1.22)
        inner = sportlayouts.stadium(oval.length - 2. * oval.track_width, oval.width - 2. * oval.track_width)
        np.testing.assert_allclose(oval.lines[8].points, inner)

    def test_court_equipment_faces_the_correct_playing_area(self):
        halves = sportlayouts.layout('basketball', 16., 15.).equipment
        self.assertEqual(len(halves), 1)
        self.assertEqual(halves[0]['kind'], 'basketball_hoop')
        net = sportlayouts.layout('tennis', 30., 16.).equipment[0]
        self.assertEqual(net['kind'], 'tennis_net')
        self.assertEqual(net['x'], 0.)
        self.assertGreater(net['width'], 10.97)
        goals = sportlayouts.layout('soccer', 110., 72.).equipment
        self.assertEqual([goal['kind'] for goal in goals], ['soccer_goal', 'soccer_goal'])
        self.assertEqual([goal['yaw'] for goal in goals], [0., np.pi])
        posts = sportlayouts.layout('american football', 110., 55.).equipment
        self.assertEqual([post['kind'] for post in posts], ['football_goalpost', 'football_goalpost'])
        self.assertLess(max(abs(post['x']) for post in posts) + 2.10, 110. / 2.)
        padel = sportlayouts.layout('padel', 22., 11.)
        self.assertEqual(padel.equipment[0]['kind'], 'padel_net')

    def test_unknown_and_tiny_sites_do_not_get_invented_lines(self):
        self.assertEqual(sportlayouts.canonical('rugby_union'), 'rugby')
        self.assertEqual(sportlayouts.canonical('multi'), 'multi')
        self.assertIsNone(sportlayouts.layout('multi', 40., 20.))
        self.assertIsNone(sportlayouts.layout('unknown', 20., 10.))
        self.assertIsNone(sportlayouts.layout('tennis', 12., 5.))
        self.assertIsNone(sportlayouts.layout('soccer', float('inf'), 12.))


if __name__ == '__main__':
    unittest.main()
