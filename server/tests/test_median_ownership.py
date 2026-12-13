"""Only a longitudinal restraint at the running level can replace an inferred median."""
import unittest

import numpy as np

import guardrails
import medians
from test_medians import BOX, pair


class MedianOwnershipTest(unittest.TestCase):
    def test_independent_levels_both_orders(self):
        paths = pair(2.)
        decks = [(fid, sp, p[:, :2], np.full(len(p), 12.), lon) for fid, sp, p, lon in paths]

        def rows(mapped):
            return medians.tile_rows(None, paths, BOX, None, country='FR', mapped_rows=mapped, decks=decks,
                                     french_ground=lambda xy: np.zeros(len(xy)))

        both = rows([])
        low = [r for r in both if r[3] < 1.]
        high = [r for r in both if r[3] > 11.]
        self.assertTrue(low and high)
        self.assertEqual(rows(low), high)
        self.assertEqual(rows(high[::-1]), low)
        self.assertFalse(rows(high + low))

    def test_crossing_and_marker_do_not_replace_concrete(self):
        mods = medians.modules(pair(2.), BOX, country='FR')
        rows = medians.fast._ef.median_rows(mods, np.zeros(len(mods)), np.zeros(len(mods)))
        marker = rows.copy()
        marker[:, 0] = guardrails.GROUPS.index('kantstolpe')
        perpendicular = rows.copy()
        perpendicular[:, 11:14] = rows[:, 8:11]
        owned = medians._mapped_mask(mods, np.vstack([marker, perpendicular]), lambda xy: np.zeros(len(xy)))
        self.assertFalse(owned.any())
        # Different module phase must not leave isolated duplicates.
        rows[:, 2] += 1.2
        self.assertTrue(medians._mapped_mask(mods, rows, lambda xy: np.zeros(len(xy))).all())
