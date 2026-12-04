import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import blockworker
import frgondolas
import signmesh
import signplacement


def rectangle(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


class GondolaStreamingTest(unittest.TestCase):
    def test_clearance_checks_crossing_containment_and_margin(self):
        blockers = signplacement.Context([rectangle(0, 0, 4, 2)])
        self.assertFalse(blockers.clear_polygon(rectangle(1, -2, 3, 4)))
        self.assertFalse(blockers.clear_polygon(rectangle(-2, -2, 5, 4)))
        self.assertFalse(blockers.clear_polygon(rectangle(1, 0.5, 3, 1.5)))
        self.assertFalse(blockers.clear_polygon(rectangle(4.1, 0, 6, 2), .3))
        self.assertTrue(blockers.clear_polygon(rectangle(4.5, 0, 6, 2), .3))

    def test_worker_uses_actual_road_width_and_retains_existing_signs(self):
        signs = signmesh.Mesh((100, 200, 0))
        signs.face(0, ((0, 0, 0), (1, 0, 0), (0, 1, 0)))
        gondola = signmesh.Mesh((101, 202, 0))
        gondola.materials = ['bne_fr_gondola_cable']
        gondola.face(0, ((0, 0, 0), (1, 0, 0), (0, 1, 0)))
        obstacles = signplacement.Context([rectangle(16, 18, 20, 20)])
        roads = [(1, SimpleNamespace(kind='paved', width=8.), np.array([[0., 1.], [30., 1.]]), None)]
        existing = [(signs, [])]

        def build(frame, box, elev, *, clear):
            self.assertFalse(clear(rectangle(10, 4, 14, 8)))
            self.assertFalse(clear(rectangle(17, 16, 19, 22)))
            self.assertTrue(clear(rectangle(10, 8, 14, 12)))
            return gondola

        args = (existing, None, 0, 0, (100, 200, 200, 300), None, None, [], frozenset(), roads, obstacles)
        with patch.object(frgondolas, 'relevant', return_value=True), patch.object(frgondolas, 'tile', side_effect=build):
            with patch.object(signmesh, 'MAX_VERTICES', 5):
                self.assertIs(blockworker._add_gondolas(*args), existing)
                self.assertEqual(len(signs.t), 1)
            self.assertIs(blockworker._add_gondolas(*args), existing)
        self.assertEqual(signs.t, [(0, 1, 2), (3, 4, 5)])
        self.assertEqual(signs.materials[signs.tm[0]], signmesh.MATERIALS[0])
        self.assertEqual(signs.materials[signs.tm[1]], gondola.materials[0])
        np.testing.assert_array_equal(signs.p[3], (1, 2, 0))


if __name__ == '__main__':
    unittest.main()
