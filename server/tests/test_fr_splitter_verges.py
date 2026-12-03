"""Full-width clearing of roundabout-side soft surface ribbons."""
import unittest

import numpy as np

import frsplitters
import signroads
from frontage_geometry import Coverage


def strip(name, y, **attrs):
    return dict(m=name, w=2., n=[[0., y, 1.], [60., y, 1.]], **attrs)


def footprint(x1, y1, x2, y2):
    return np.array([(x1, y1), (x2, y1), (x2, y2), (x1, y2)])


class FrenchSplitterVergeTest(unittest.TestCase):
    def test_splitter_clears_strip_width_and_leaves_open_verge_and_paint(self):
        verge = strip('gravel-edge', 0.)
        other = strip('gravel-edge', -3.)
        paint = strip('line_white', 0.)
        top = footprint(20., .65, 24., 1.5)
        bounds = (-2., -6., 62., 6.)
        found = frsplitters.trim_verges([verge, paint, other], (), [{'outline': top}], (), set(), (), (), bounds,
                                        verge={'gravel-edge'}, tracks={'track'})
        first, last, same_paint, same_other = found
        self.assertIs(same_paint, paint)
        self.assertIs(same_other, other)
        self.assertEqual(first['n'][0], verge['n'][0])
        self.assertEqual(last['n'][-1], verge['n'][-1])
        blocked = Coverage(bounds)
        blocked.reserve(top)
        for bit in (first, last):
            self.assertFalse(blocked.overlaps_any(signroads.polygon(np.asarray(bit['n']), bit['w'])))

    def test_paved_mouth_cuts_faded_track_and_preserves_its_source_stations(self):
        track = strip('track', 0., s0=110., s1=170., slen=500., fends=[1, 0])
        line = np.array([[28., 1.7, 0.], [32., 1.7, 0.]])
        bounds = (-2., -4., 62., 4.)
        parts = frsplitters.trim_verges([track], (), (), (), set(), (), [(1., line)], bounds,
                                        verge={'gravel-edge'}, tracks={'track'})
        self.assertEqual(len(parts), 2)
        for part in parts:
            self.assertEqual(part['slen'], track['slen'])
            self.assertEqual(part['fends'], track['fends'])
            self.assertAlmostEqual(part['s0'], 110. + part['n'][0][0])
            self.assertAlmostEqual(part['s1'], 110. + part['n'][-1][0])

    def test_divided_fork_excludes_inward_verge_only(self):
        inward = strip('gravel-edge', 0.)
        outside = strip('gravel-edge', -4.)
        soil = strip('track', 0.)
        footprint = np.array([(14., 0.), (36., -.7), (36., 1.1)])
        bounds = (-2., -6., 62., 6.)
        a, b, same_outside, same_soil = frsplitters.trim_verges(
            [inward, outside, soil], (), (), (), set(), (), (), bounds,
            verge={'gravel-edge'}, tracks={'track'}, forks=[footprint])
        self.assertIs(same_outside, outside)
        self.assertIs(same_soil, soil)
        self.assertLess(a['n'][-1][0], 20.)
        self.assertGreaterEqual(b['n'][0][0], 36.)
