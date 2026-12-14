"""Compact road cuts need both a road bench and independent source support."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cliffcuts
import fast


@unittest.skipUnless(hasattr(fast._ef, 'cliff_scarps'), 'requires rebuilt cliff kernel')
class CompactCutTests(unittest.TestCase):
    def setUp(self):
        self.axis = np.arange(-56., 81., 4.)
        self.x, self.y = np.meshgrid(self.axis, self.axis)
        self.vertices = np.c_[self.x.ravel(), self.y.ravel()]
        self.cells = np.stack((self.x[:-1, :-1]+2, self.y[:-1, :-1]+2), axis=-1)
        self.blocked = (np.abs(self.cells[..., 0]) < 11) | (np.abs(self.cells[..., 1]) > 8)
        self.h = np.clip(self.x-12, 0, 8)*1.8
        self.cover = np.full(self.h.shape, 30, np.uint8)
        self.road = self.segment()

    def segment(self, x=0., cls='primary', urban=False):
        return (str(x), SimpleNamespace(cls=cls, urban=urban, width=10.),
                np.array([[x, -100., 0.], [x, 100., 0.]]), 0.)

    def select(self, source, roads=None):
        groups = cliffcuts.road_groups([self.road] if roads is None else roads, source is not None)
        backed = None if source is None else cliffcuts.terrain_backed(source, self.h, 4., 4.)
        return cliffcuts.select_roads(self.h, self.cover, self.axis, self.axis, 1., self.cells, self.vertices,
                                     groups, self.blocked, backed, continuity=True, source=source)[0]

    def test_source_and_real_run_required(self):
        self.assertFalse(self.select(None).any(), 'old 24 m detector cannot seed this bank')
        expected = ~self.blocked & (self.cells[..., 0] > 12) & (self.cells[..., 0] < 20)
        np.testing.assert_array_equal(self.select(self.h), expected)
        for raw in (self.h*0, -self.h, self.h+4, np.full_like(self.h, np.nan)):
            self.assertFalse(self.select(raw).any(), 'missing or discordant source')
        self.blocked |= self.cells[..., 1] > 4
        self.assertFalse(self.select(self.h).any(), '12 m isolated bank')
        # Long in the uphill direction only. The long dimension cannot stand
        # in for evidence along the road.
        self.h = np.clip(self.x-12, 0, 16)*1.8
        self.assertFalse(self.select(self.h).any())

    def test_downhill_soft_or_unbounded_faces_and_unknown_cover(self):
        original = self.h
        for self.h in (-original, original*.55, np.maximum(self.x-12, 0)*1.8):
            self.assertFalse(self.select(self.h).any())
        self.h = original
        for cover in (0, 10, 40, 50, 80):
            self.cover.fill(cover)
            self.assertFalse(self.select(self.h).any())

    def test_switchback_side_grade_and_structure(self):
        upper = self.segment(28.)
        self.assertFalse(self.select(self.h, [upper]).any(), 'uphill road cannot seed a fill')
        self.assertFalse(self.select(self.h, []).any(), 'a removed deck supplies no ground road')
        normal = self.select(self.h)
        self.assertTrue(normal.any())
        for pair in ([self.road, upper], [upper, self.road]):
            np.testing.assert_array_equal(self.select(self.h, pair), normal)
        # A raised road centre on an otherwise compatible profile breaks the
        # level match even if the shoulder itself still looks like a bench.
        self.h[self.x == 0] += 8.
        self.assertFalse(self.select(self.h).any())
        self.h[self.x == 0] -= 8.
        self.blocked |= self.cells[..., 1] == 2
        self.assertFalse(self.select(self.h).any(), 'cannot span a protected structure')

    def test_minor_urban_requires_bare_rock_and_original_relief(self):
        self.road = self.segment(cls='secondary', urban=True)
        self.assertFalse(self.select(self.h).any(), 'ordinary urban verge')
        self.cover.fill(60)
        self.assertTrue(self.select(self.h).any())
        self.assertFalse(self.select(None).any())
        self.assertFalse(self.select(self.h*0).any())
        self.assertFalse(self.select(self.h, [self.segment(cls='service', urban=True)]).any())
        self.cover[self.x >= 32] = 50
        self.assertFalse(self.select(self.h).any(), 'no recovery onto a built-up crest')

    def test_unresolved_crest_can_continue_only_a_bounded_proven_end(self):
        self.blocked = np.abs(self.cells[..., 0]) < 11
        self.h += np.maximum(self.x-20., 0.)*1.8*np.clip((self.y+4.)/4., 0, 1)
        old = self.select(None)
        selected = self.select(self.h)
        self.assertTrue(selected[old].all())
        self.assertTrue(selected[self.cells[..., 1] >= 10].any())
        self.assertFalse(selected[self.cells[..., 1] > 28].any())
        np.testing.assert_array_equal(self.select(self.h*0), old)
        self.blocked |= self.cells[..., 1] == 10
        self.assertFalse(self.select(self.h)[self.cells[..., 1] >= 10].any())

    def test_new_native_inputs_fail_closed(self):
        with self.assertRaises(ValueError):
            cliffcuts.select(self.h, self.cover, self.axis, self.axis, 1., self.cells,
                             cliffcuts.road_groups([self.road], True)[0][1], self.blocked,
                             self.cover == 50, source=self.h[:-1])


if __name__ == '__main__':
    unittest.main()
