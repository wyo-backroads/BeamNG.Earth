"""The fallback can fill a narrow reserve, never stand in for crash protection."""
import unittest
from unittest.mock import patch

import numpy as np

import euguardrails
import franceroads
import frgore
import frmedianmarkers as markers
import frmedians
import roads
from test_fr_link_medians import BOX, FRAME, pair, rows


def flat(points):
    return 0.*points[:, 0]


def narrow(extra=.42, **kw):
    return pair(frmedians.link_width(pair()[0][1]) + extra, **kw)


def posts(near, box=BOX, ground=flat, rails=(), **kw):
    return markers.tile_rows(FRAME, near, box, ground, rails, **kw)


class MedianMarkerTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(euguardrails, 'enabled', return_value=True))
        self.enterContext(patch.object(franceroads, 'ON', True))
        self.enterContext(patch.object(frmedians, 'INFER', True))
        self.enterContext(patch.object(euguardrails, '_french_stations',
                                       side_effect=lambda frame, points: np.ones(len(points), bool)))

    def test_previous_699_module_rejected_for_french_tester_only(self):
        import fast

        franceroads.require_native()
        with patch.object(fast._ef, 'allocated_lanes', None):
            with self.assertRaisesRegex(fast.NativeMissing, 'allocated_lanes'):
                franceroads.require_native()
            with patch.object(franceroads, 'ON', False):
                franceroads.require_native()

    def test_supported_station_and_seams(self):
        paths = narrow()
        self.assertFalse(rows(paths))
        marked = posts(paths)
        self.assertGreater(len(marked), 30)
        self.assertTrue(all(r[0] == frgore.J11[0] and len(r) == 8 and r[6] == .75 for r in marked))
        xs = np.sort([r[1] for r in marked])
        np.testing.assert_allclose(np.diff(xs), markers.SPACING_M)
        self.assertEqual(sorted(marked), sorted(posts(paths[::-1])))
        split = [r for x in (0., -160.) for r in posts(paths, box=(x, -160., x+160., 160.))]
        self.assertEqual(sorted(split), sorted(marked))
        self.assertFalse(posts(paths, left_hand=True))
        self.assertFalse(posts(paths, country='GB'))
        self.assertFalse(posts(paths, widened=[(3., paths[0][2][:, :2])]))
        self.assertFalse(posts(paths, ground=lambda xy: np.where(xy[:, 1] < 2.5, 0., .5)))
        self.assertFalse(posts(paths, ground=lambda xy: np.full(len(xy), np.nan)))

    def test_same_direction_unrelated_access_and_hardware(self):
        self.assertFalse(posts(narrow(opposite=False)))
        paths = narrow()
        def with_ref(row, ref):
            key, sp, line, lon = row
            sp = frmedians.CorridorSpec(*sp)
            sp.refs = (ref,)
            return key, sp, line, lon
        self.assertFalse(posts([with_ref(paths[0], 'A1'), with_ref(paths[1], 'A3')]))
        self.assertFalse(posts(narrow(.14)))
        self.assertFalse(posts(narrow(1.3)))
        barriers = rows(narrow(1.3))
        self.assertTrue(barriers)
        self.assertFalse(posts(paths, rails=barriers))
        crossing = ('minor', roads.Spec(5., 'paved', False, 'service'), np.array([[0., -25., 0.], [0., 25., 0.]]), 2.)
        guides = posts([*paths, crossing], rails=[r for r in barriers if r[1] > 65.])
        self.assertTrue(guides)
        self.assertTrue(all(abs(r[1]) > 6.5 and r[1] < 65. for r in guides))
        duplicate = posts(paths, props=posts(paths))
        self.assertFalse(duplicate)

    def test_mainline_and_obstacles(self):
        paths = [(k, sp._replace(link=False, lanes=2, width=14.), ln, lon) for k, sp, ln, lon in pair(8.84)]
        self.assertTrue(posts(paths))
        self.assertFalse(posts(paths, paved=[(paths[0][2], 4.)]))
        sp, ln = paths[0][1:3]
        self.assertFalse(posts(paths, decks=[('d', sp, ln[:, :2], ln[:, 2], 2.)]))
        with patch.object(frmedians, 'INFER', False):
            self.assertFalse(posts(paths))
