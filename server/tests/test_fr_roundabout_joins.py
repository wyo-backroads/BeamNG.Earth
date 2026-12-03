import math
import unittest
from unittest.mock import patch

import numpy as np

import franceroads
import frroundaboutjoins
import islands
import roadcorners
import roads
from test_roundabouts import arc


def split_mouth():
    ring = roads.Spec(6., 'paved', False, 'secondary', True, dir=1, france=True)
    leg = ring._replace(width=3.5)
    first = arc(22., -.31, .31, n=9)
    second = arc(22., .31, 2 * math.pi - .31, n=51)
    q0, q1 = first[[0, -1]]
    common = (49., 0., 0.)
    return [('ring-a', ring, first, 0.), ('ring-b', ring, second, 0.),
            ('out', leg, np.array([q0, (31., -7., 0.), common]), 0.),
            ('in', leg, np.array([common, (31., 7., 0.), q1]), 0.)]


class RoundaboutJoinTest(unittest.TestCase):
    def test_small_fillets_stay_outside_splitter_and_central_island(self):
        rows = split_mouth()
        with patch.object(franceroads, 'ON', True):
            protected, joins = frroundaboutjoins.plan(rows)
        self.assertEqual(protected, {'ring-a', 'ring-b'})
        self.assertEqual({c['approach_fid'] for c in joins}, {'in', 'out'})
        self.assertEqual(len(joins), 2)
        island = next(f for f in islands.find(rows) if f['round'])
        for corner in joins:
            fill = np.asarray(corner['fill'])
            self.assertGreater(np.min(abs(fill[:, 1])), 7.)
            self.assertFalse(any(islands._inside(island['poly'], p[:2]) for p in fill))
            self.assertLess(abs(islands._area(fill[:, :2])), frroundaboutjoins.MAX_AREA_M2)
            self.assertLessEqual(max(c[2] for c in corner['edge_cuts']), frroundaboutjoins.MAX_REACH_M)
        for x0, x1 in ((15., 24.), (24., 40.)):
            chunks, _ = roadcorners.tile(rows, (x0, -20., x1, 20.), True, country='FR',
                                         rings=protected, roundabout_joins=joins)
            fills = [c['poly'] for c in chunks if 'poly' in c]
            for corner in joins:
                self.assertIn(np.round(corner['fill'], 3).tolist(), fills)

    def test_other_country_and_grade_separated_feeder_get_no_fillets(self):
        rows = split_mouth()
        foreign = [(fid, sp._replace(france=False), line, lon) for fid, sp, line, lon in rows]
        with patch.object(franceroads, 'ON', True):
            self.assertEqual(frroundaboutjoins.plan(foreign), (set(), []))
            fid, sp, line, lon = rows[-1]
            rows[-1] = (fid, sp, line + [0., 0., 4.], lon)
            _, joins = frroundaboutjoins.plan(rows)
        self.assertNotIn('in', {c['approach_fid'] for c in joins})
