"""Opposing sign faces share one structure only on compatible motorway pavement."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import exitsigns
import frhighwaysigns
import highwaysigns
import signmesh
import signroads
from test_sign_layout import BOX, FRAME, flat, ll


def fixture(reverse_route='A630', reverse_x=-12.):
    objects, rows = [], []
    for i, (x, y, direction, name, route) in enumerate((
        (-30., -10., 1, 'TOULOUSE', 'A630'), (reverse_x, 10., -1, 'BORDEAUX', reverse_route)
    ), 100):
        objects.append(dict(id=-i, through=dict(main_ids=[i], point=ll(x, y),
            approach=[ll(x-direction*60., y), ll(x+direction*60., y)],
            label=dict(names=[name], routes=[route]))))
        rows.append((f'osm:w{i}:0', signroads.Spec(10., 'motorway', True, direction),
                     np.array([[-250., y, 0.], [250., y, 0.]]), 10.))
    return objects, signroads.Pavements(rows)


def layout(objects, rows, box=BOX, chunks=()):
    context = SimpleNamespace(pavements=lambda *a: rows)
    return highwaysigns.guide_layout(FRAME, objects, context, box, flat, chunks,
                                     french=True, mph=False)[1]


class OppositeGantryTest(unittest.TestCase):
    def test_two_directions_share_exterior_columns_and_keep_both_faces(self):
        objects, rows = fixture()
        joined, = layout(objects, rows)
        reverse = joined['fr_reverse']
        self.assertEqual(joined['panels'][0]['label']['names'], ['TOULOUSE'])
        self.assertEqual(reverse['panels'][0]['label']['names'], ['BORDEAUX'])
        self.assertAlmostEqual(np.dot(joined['travel'], reverse['travel']), -1.)
        self.assertAlmostEqual(joined['bottom'], reverse['bottom'])
        right = np.array([joined['travel'][1], -joined['travel'][0]])
        axis = np.asarray(joined['centre'][:2])+np.asarray(joined['travel'])*.56
        supports = [axis+right*x for x in joined['poles']]
        self.assertLess(min(p[1] for p in supports), -15.)
        self.assertGreater(max(p[1] for p in supports), 15.)
        for point in supports:
            self.assertTrue(exitsigns._clear(point, .65, exitsigns._outlines(rows)))

        boxes = []
        draw_box = signmesh.Mesh.box

        def record_box(mesh, material, centre, half):
            boxes.append((centre, half))
            return draw_box(mesh, material, centre, half)

        with mock.patch.object(signmesh.Mesh, 'box', record_box):
            vertices, triangles, _, _, materials = frhighwaysigns.build([], [joined], (0., 0., 0.))
        self.assertEqual(sum(half[0] > 10. and half[1:] == (.23, .22) for _, half in boxes), 1)
        self.assertEqual(sum(half[:2] == (.18, .24) for _, half in boxes), 2)
        front = vertices[triangles[materials == frhighwaysigns.BLUE]]
        direction = np.cross(front[:, 1]-front[:, 0], front[:, 2]-front[:, 0])[:, 0]
        self.assertTrue(np.any(direction > 0.) and np.any(direction < 0.))

    def test_shared_frame_has_one_owner_across_two_tiles(self):
        objects, rows = fixture()
        joined, = layout(objects, rows)
        left = layout(objects, rows, (-200., -100., 200., 0.))
        right = layout(objects[::-1], rows, (-200., 0., 200., 100.))
        self.assertEqual(left+right, [joined])

    def test_different_routes_distant_or_bridge_obstructed_keep_two_frames(self):
        self.assertEqual(len(layout(*fixture(reverse_route='A62'))), 2)
        self.assertEqual(len(layout(*fixture(reverse_x=50.))), 2)
        bridge = dict(deck=True, n=[[-120., 0., 8.], [70., 0., 8.]], w=2.)
        self.assertEqual(len(layout(*fixture(), chunks=[bridge])), 2)


if __name__ == '__main__':
    unittest.main()
