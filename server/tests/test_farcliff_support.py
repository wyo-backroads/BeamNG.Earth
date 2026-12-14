"""Distant support changes materials only, keeping cover exclusions and clipping."""
import os as _os, sys as _sys
_sys.path[:0] = [p for p in (_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))),
                             _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))
                 if p not in _sys.path]
import unittest
from unittest.mock import patch

import numpy as np

import cdae
import cliffsettings
import farcliffs
import farfield
import geodesy


class Cover:
    def __init__(self, code, complete=True):
        self.code, self.complete = code, complete

    def classes(self, lat, lon, *, fetch):
        assert not fetch
        return np.broadcast_to(np.uint8(self.code), lat.shape), self.complete


def strip(left=4.2, right=12., spacing=4.):
    """Two cells meeting along a north-south edge, with variable slopes."""
    p = np.array([[0., 0., 0.], [4., 0., right], [0., 4., 0.], [4., 4., right],
                  [-4., 0., -left], [-4., 4., -left]]) * (spacing / 4.)
    t = np.array([[0, 1, 2], [1, 3, 2], [0, 2, 4], [4, 2, 5]])
    n = np.tile([-.8, 0., .6], (6, 1))
    planar = (p[:, :2] + spacing) / (2 * spacing)
    return farfield.Built([0., 0., 0.], p, n, planar.copy(), planar, t,
                          np.zeros((3, 3)), 0., None, 0., 2 * spacing)


class FarCliffSupport(unittest.TestCase):
    def setUp(self):
        self.frame = geodesy.EnuFrame(48., 8.)

    def test_rounded_ends_need_aligned_support_not_just_a_steep_neighbour(self):
        for spacing in (1., 4., 8., 16., 32.):
            b = strip(spacing=spacing)
            labels = farcliffs.classify(b, self.frame, Cover(30))
            expected = [0, 0, 0 if spacing <= 16. else -1, -1]
            np.testing.assert_array_equal(labels, expected)
            b.tris = b.tris[::-1].copy()
            np.testing.assert_array_equal(farcliffs.classify(b, self.frame, Cover(30)), expected[::-1])
        for left, right in ((-4.2, 12.), (4.2, 5.), (1., 12.)):
            labels = farcliffs.classify(strip(left, right), self.frame, Cover(60))
            np.testing.assert_array_equal(labels, [0, 0, -1, -1])

    def test_forest_needs_steep_core_and_a_break_or_a_sheer_rim(self):
        for left, right in ((12., 12.), (7.2, 8.), (0., 12.)):
            self.assertTrue((farcliffs.classify(strip(left, right), self.frame, Cover(10)) == -1).all())
        b = strip(7.2, 12.)
        np.testing.assert_array_equal(farcliffs.classify(b, self.frame, Cover(10)), [0, 0, 0, -1])
        for code in (0, 40, 50, 70, 80, 90):
            self.assertTrue((farcliffs.classify(b, self.frame, Cover(code)) == -1).all())
        # A forest-labelled wall above water does not repaint the water.
        cover = Cover([10, 10, 80, 0], complete=False)
        audit = {}
        labels = farcliffs.classify(b, self.frame, cover, audit=audit)
        np.testing.assert_array_equal(labels, [0, 0, -1, -1])
        np.testing.assert_array_equal(labels, farcliffs.classify(b, self.frame, cover))
        self.assertFalse(audit['complete'])
        self.assertEqual((audit['candidates'], audit['selected'], audit['unknown']), (4, 2, 1))
        self.assertAlmostEqual(audit['selected_m2'], 16 * np.sqrt(10))
        self.assertGreater(audit['candidate_m2'], audit['selected_m2'])

    def test_material_handoff_preserves_every_triangle_through_writer(self):
        b = strip(7.2, 12.)
        original = b.positions[b.tris].copy()
        with patch.object(cliffsettings, 'SETTINGS', cliffsettings.CliffSettings(True, False)):
            out = farfield._shape_geometry(b, 'terrain', b.planar, b.detail_uvs, self.frame, Cover(10))
        self.assertTrue(b.cliff_colors)
        self.assertEqual(np.count_nonzero(out['tri_materials']), 3)
        np.testing.assert_array_equal(b.positions[b.tris], original)
        shape = cdae.decode(cdae.encode(**out, close=False))
        arrays = [cdae.mesh_arrays(m) for m in shape['meshes'] if m['type'] != 4]
        tris = np.concatenate([m['verts'][m['indices'].reshape(-1, 3)] for m in arrays])
        self.assertEqual(len(tris), len(original))
        def rows(a):
            return sorted(tuple(row) for row in a.astype(np.float32).reshape(-1, 9))
        self.assertEqual(rows(out['positions'][out['tris']]), rows(original))
        # CDAE reverses each triangle's winding when writing Torque geometry.
        self.assertEqual(rows(tris), rows(original[:, ::-1]))

    def test_flat_tiles_make_no_cover_call(self):
        audit = {}
        labels = farcliffs.classify(strip(0., 0.), self.frame, object(), audit=audit)
        self.assertTrue((labels == -1).all())
        self.assertEqual((audit['candidates'], audit['selected_m2']), (0, 0.))
