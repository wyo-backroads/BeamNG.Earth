"""Protect procedural French sign faces from overlapping depth surfaces."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import frhighwaysigns as highway
import frroadmesh as french
import roadmesh
import shells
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
        french.board(mesh, 6, 2, 1, highway.BLUE)
        highway.text(mesh, 'SAINT-OMER', 0, 0, .3, 4, 'blue')
        highway.departmental_inset(mesh, 'D57', 5, 2, 1)
        positions = np.asarray(mesh.p)[mesh.t]
        materials = np.asarray(mesh.tm)

        for material, depth in ((signs.GLYPH_WHITE, highway.LEGEND_Y),
                                (signs.YELLOW, highway.INSET_FACE_Y),
                                (signs.GLYPH, highway.INSET_LEGEND_Y)):
            ink = positions[materials == signs.print_ink(material), :, 1]
            self.assertGreater(len(ink), 0)
            np.testing.assert_allclose(ink, depth)
        self.assertAlmostEqual(french.BOARD_FACE_Y - highway.LEGEND_Y, signs.PRINT_GAP_M)
        self.assertAlmostEqual(french.BOARD_FACE_Y - highway.INSET_FACE_Y, signs.PRINT_GAP_M)
        self.assertAlmostEqual(highway.INSET_FACE_Y - highway.INSET_LEGEND_Y, signs.PRINT_GAP_M)
        self.assertLess(french.BOARD_FACE_Y - highway.INSET_LEGEND_Y, .012)
        self.assertGreaterEqual(positions[materials == signs.METAL, :, 1].min(), french.BOARD_FACE_Y)

    def test_painted_marks_do_not_cast_or_receive_coplanar_caps(self):
        path = Path(__file__).resolve().parents[2] / 'mod/beamng_earth/levels/beamng_earth/art/shapes/beamngEarth'
        materials = json.loads((path / 'regional_signs/main.materials.json').read_text())
        printed = [name for name in highway.MATERIALS if signs.printed_material(name)]
        self.assertTrue(printed)
        for name in printed:
            self.assertFalse(materials[name]['castShadows'], name)
            self.assertTrue(roadmesh.overlay_material(name), name)
        self.assertFalse(roadmesh.overlay_material('bne_sign_white'))
        self.assertFalse(roadmesh.overlay_material('bne_sign_metal'))

        mesh = signs.Mesh()
        mesh.materials = highway.MATERIALS
        french.board(mesh, 6, 2, 1, highway.BLUE)
        highway.text(mesh, 'ST-OMER', 0., 1.4, .3, 4., 'blue')
        highway.exit_badge(mesh, '11', 0., .7)
        mask = [signs.printed_material(mesh.materials[i]) for i in mesh.tm]
        self.assertTrue(any(mask))
        with tempfile.TemporaryDirectory() as tmp, patch.object(shells, 'ON', True):
            for write in (lambda p: mesh.write(p),
                          lambda p: roadmesh.write(p, (mesh.p, mesh.t, mesh.uv, mesh.materials, mesh.tm))):
                file = Path(tmp) / 'signs.cdae'
                with patch.object(shells, 'close', wraps=shells.close) as close:
                    write(file)
                self.assertGreater(file.stat().st_size, 0)
                np.testing.assert_array_equal(close.call_args.kwargs['open_tris'], mask)

    def test_arrow_shaft_and_head_only_share_a_boundary(self):
        mesh = signs.Mesh()
        highway.arrow(mesh, 0, 0)
        shaft, head = np.asarray(mesh.p)[:4], np.asarray(mesh.p)[4:]
        self.assertAlmostEqual(shaft[:, 2].min(), head[:, 2].max())
        np.testing.assert_allclose(np.asarray(mesh.p)[:, 1], highway.LEGEND_Y)


if __name__ == '__main__':
    unittest.main()
