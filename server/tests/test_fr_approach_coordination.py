"""Check readability across guide families and the owner boundary."""
import unittest

import signlayout


def board(x, **kwargs):
    base = dict(id=x, kind='decision', road_point=[x, 0.], travel=[1., 0.],
                centre=[x, -9., 12.], width=4., height=3., bottom=14., side=1,
                french_shoulder=True, label={'names':['Rouen']})
    return {**base, **kwargs}


class Coordination(unittest.TestCase):
    def test_direction_boards_at_adjacent_stations_hide_each_other(self):
        right = board(3.)
        left = board(-5., side=-1, label={'names':['Caen']})
        self.assertFalse(signlayout.overlap(right, left))
        self.assertTrue(signlayout.reading_conflict(right, left))
        self.assertTrue(signlayout.reading_conflict(left, right))
        self.assertTrue(signlayout.owns((-50,-20,0,20), left))
        self.assertTrue(signlayout.owns((0,-20,50,20), right))

    def test_diagrams_and_guide_boards_share_reservations(self):
        self.assertTrue(signlayout.reading_conflict(board(0), board(29., interchange='D42',kind='advance')))
        self.assertFalse(signlayout.reading_conflict(board(0), board(100.)))
        self.assertFalse(signlayout.reading_conflict(board(0), board(8., travel=[-1.,0.])))
        self.assertFalse(signlayout.reading_conflict(board(0), board(8., road_point=[8.,-7.])))
        self.assertFalse(signlayout.reading_conflict(board(0), board(8., centre=[8.,-9.,21.])))
        self.assertFalse(signlayout.reading_conflict(board(0), board(8., kind='ramp')))
        self.assertFalse(signlayout.reading_conflict(board(0), board(8., centre=[8.,9.,12.])))
        self.assertFalse(signlayout.reading_conflict(board(0), {'kind':'warning'}))
