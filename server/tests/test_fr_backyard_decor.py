from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import fences
import frbackyarddecor
import geodesy


FRAME = geodesy.EnuFrame(43.49, -1.48)


def garden(width=10., depth=12., green=False, trimmed=False):
    poly = np.asarray([[0., 0.], [width, 0.], [width, depth], [0., depth]])
    boundary = poly[[0, 3, 2, 1]]
    if trimmed:
        boundary[[1, 2], 1] -= .6
    return SimpleNamespace(seed=19, poly=poly, boundaries=(boundary,), green=green)


def flat(x, y):
    return np.full_like(x, 3.)


class BackyardDecorTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("house_regions.profile", return_value="basque"))
        self.enterContext(patch("furniture._h01", return_value=.1))

    def test_panels_keep_the_front_open_and_give_the_back_the_corner_posts(self):
        yard = garden()
        rows = frbackyarddecor.rows(FRAME, [yard], flat)
        self.assertEqual(rows, frbackyarddecor.rows(FRAME, [yard], flat))
        planter, = (row for row in rows if row[0] == "fr_stone_planter")
        self.assertEqual(planter[3], 3.)
        self.assertTrue(1. < planter[1] < 9. and 1. < planter[2] < 11.)
        panels = [r for r in rows if r[0].startswith("fr_fence_")]
        back = [r for r in panels if r[2] == 12.]
        sides = [r for r in panels if r[1] in (0., 10.)]
        self.assertTrue(back and sides)
        self.assertFalse(any(r[2] == 0. for r in panels))
        last_side = max(sides, key=lambda row: row[2])
        style = last_side[0].removeprefix("fr_fence_")
        panel_half = last_side[6] / fences.FR_HEIGHTS[style] * (fences.PANEL_M / 2.)
        self.assertAlmostEqual(last_side[2] + panel_half, 11.85, delta=.02)

    def test_hedges_keep_the_entire_shrub_inside_wide_green_gardens(self):
        for yard in (garden(width=6., green=True), garden(green=True, trimmed=True)):
            self.assertTrue(all(row[0] != fences.G_HEDGE for row in frbackyarddecor.rows(FRAME, [yard], flat)))
        rows = frbackyarddecor.rows(FRAME, [garden(green=True)], flat)
        self.assertTrue(rows)
        for group, x, y, z, _, _, height, *_ in rows:
            self.assertEqual(group, fences.G_HEDGE)
            self.assertEqual(z, 3.)
            self.assertGreaterEqual(min(x, 10. - x, y, 12. - y), height * fences.HEDGE_CROWN_PER_M)

    def test_invalid_ground_does_not_spawn_floating_props(self):
        def ground(x, y):
            return np.where(x < 2., np.nan, 3.)

        rows = frbackyarddecor.rows(FRAME, [garden()], ground)
        self.assertTrue(rows)
        self.assertTrue(all(np.isfinite(row[3]) and row[1] >= 2. for row in rows))
