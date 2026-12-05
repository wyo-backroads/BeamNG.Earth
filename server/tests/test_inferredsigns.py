import unittest

import inferredsigns
from test_sign_layout import FRAME, ll


class InferredSignsTest(unittest.TestCase):
    def test_directed_match_uses_road_identity_and_keeps_opposite_travel(self):
        options = dict(distance=130., lateral=6., ways=(101,), other_ways=(101, 102))
        self.assertTrue(inferredsigns.directed_conflict((0., 0.), (1., 0.), (70., 12.), (1., .1), **options))
        self.assertFalse(inferredsigns.directed_conflict((0., 0.), (1., 0.), (70., 1.), (-1., 0.), **options))
        self.assertFalse(inferredsigns.directed_conflict((0., 0.), (1., 0.), (132., 1.), (1., 0.), **options))

    def test_family_and_priority_control_which_inferred_anchors_are_kept(self):
        mapped = dict(id=1, point=ll(0., 0.), travel=[1., 0.], family='warning')
        same_family = dict(mapped, id=2, point=ll(10., 0.), inferred=True)
        less_specific = dict(same_family, id=3, family='direction')
        more_specific = dict(less_specific, id=4, point=ll(20., 0.), inference_priority=1)
        rows = [same_family, less_specific, more_specific, mapped]
        ordered = inferredsigns.prioritized(FRAME, rows, distance=100., lateral=8., family=lambda row: row['family'])
        self.assertEqual([mapped, more_specific], list(ordered))
