"""Footprint clearance for concave buildings and shared parking aisle outlines."""

import unittest

import numpy as np

from signplacement import Context
from signroads import Outlines


def rectangle(x0, y0, x1, y1):
    return np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])


class PolygonClearanceTest(unittest.TestCase):
    def test_concave_footprint_and_enclosed_obstacle(self):
        courtyard = np.array([(0., 0.), (8., 0.), (8., 8.), (6., 8.), (6., 2.), (2., 2.), (2., 8.), (0., 8.)])
        ctx = Context([courtyard])
        self.assertTrue(ctx.clear_polygon(rectangle(2.1, 4., 5.9, 7.), .05))
        self.assertFalse(ctx.clear_polygon(rectangle(2.02, 4., 5.9, 7.), .05))
        self.assertFalse(ctx.clear_polygon(rectangle(-.2, -.2, 8.2, 8.2), 0.))

    def test_ignoring_owner_leaves_crossing_road_in_the_index(self):
        own = rectangle(-6., 0., 6., 5.)
        crossing = rectangle(4., -4., 8., 8.)
        ctx = Context(Outlines([own, crossing]))
        footprint = rectangle(-2., 4., 2., 6.)
        self.assertFalse(ctx.clear_polygon(footprint))
        self.assertTrue(ctx.clear_polygon(footprint, omit=0))
        self.assertFalse(ctx.clear_polygon(footprint + (3.0, 0.0), omit=0))

    def test_crossing_edges_collinear_grazing_and_large_outlines(self):
        strip = Context([rectangle(0., 0., 1., 8.)])
        self.assertFalse(strip.clear_polygon(rectangle(-1., 3., 3., 4.), 0.))
        self.assertFalse(strip.clear_polygon(rectangle(1.03, 2., 3., 4.), .05))
        self.assertTrue(strip.clear_polygon(rectangle(1.08, 2., 3., 4.), .05))

        radial = np.linspace(0., 2. * np.pi, 200, endpoint=False)
        circle = np.column_stack([np.cos(radial), np.sin(radial)])
        large = Context([circle * 10])
        self.assertFalse(large.clear_polygon(circle * 4 + (8., 0.), .05))
        self.assertTrue(large.clear_polygon(circle * 4 + (12., 12.), .05))


if __name__ == '__main__':
    unittest.main()
