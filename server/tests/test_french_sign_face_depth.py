"""Protect procedural French sign faces from overlapping depth surfaces."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import frhighwaysigns as highway
import frroadmesh as french
import signmesh as signs


class FrenchSignFaceDepthTest(unittest.TestCase):
    def test_paint_is_the_only_forward_facing_panel_cap(self):
        for material in (highway.BLUE, highway.GREEN, signs.WHITE):
            with self.subTest(material=material):
                mesh = signs.Mesh()
                french.board(mesh, 7, 2, 5, material, r=.035)
                triangles = np.asarray(mesh.p)[mesh.t]
                normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
                forward = normals[:, 1] < -1e-10
                rear = normals[:, 1] > 1e-10
                materials = np.asarray(mesh.tm)

                self.assertTrue(np.any(forward))
                self.assertTrue(np.any(rear))
                self.assertTrue(np.all(materials[forward] != signs.METAL))
                self.assertTrue(np.all(materials[rear] == signs.METAL))
                np.testing.assert_allclose(triangles[forward, :, 1], french.BOARD_FACE_Y)
                outline = np.asarray(french._outline(7, 2, 5, .035))
                next_outline = np.roll(outline, -1, axis=0)
                area = np.sum(outline[:, 0]*next_outline[:, 1]-outline[:, 1]*next_outline[:, 0])/2
                self.assertAlmostEqual(-normals[forward, 1].sum()/2, area)

    def test_legends_and_inset_badges_have_separate_face_depths(self):
        mesh = signs.Mesh()
        highway.text(mesh, 'SAINT-OMER', 0, 0, .3, 4, 'blue')
        highway.departmental_inset(mesh, 'D57', 5, 2, 1)
        positions = np.asarray(mesh.p)[mesh.t]
        materials = np.asarray(mesh.tm)

        np.testing.assert_allclose(positions[materials == signs.GLYPH_WHITE, :, 1], highway.LEGEND_Y)
        np.testing.assert_allclose(positions[materials == signs.YELLOW, :, 1], highway.INSET_FACE_Y)
        np.testing.assert_allclose(positions[materials == signs.GLYPH, :, 1], highway.INSET_LEGEND_Y)
        self.assertGreater(french.BOARD_FACE_Y - highway.LEGEND_Y, .06)
        self.assertGreater(french.BOARD_FACE_Y - highway.INSET_FACE_Y, .06)
        self.assertGreater(highway.INSET_FACE_Y - highway.INSET_LEGEND_Y, .06)

    def test_arrow_shaft_and_head_only_share_a_boundary(self):
        mesh = signs.Mesh()
        highway.arrow(mesh, 0, 0)
        shaft, head = np.asarray(mesh.p)[:4], np.asarray(mesh.p)[4:]
        self.assertAlmostEqual(shaft[:, 2].min(), head[:, 2].max())
        np.testing.assert_allclose(np.asarray(mesh.p)[:, 1], highway.LEGEND_Y)


if __name__ == '__main__':
    unittest.main()
