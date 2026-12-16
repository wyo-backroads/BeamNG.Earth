"""Mapped geometry supplied to the French garden generators."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fences
import mapgeom
import streetfront


class Layer:
    def __init__(self, cls="other", tags=None, kind=mapgeom.LINE, layer="infrastructure",
                 fid="one", y=3., level=0.):
        self.layer = layer
        self.ids = np.array([fid])
        self.kind = np.array([kind])
        self.attrs = {"level": np.array([level])}
        if cls is not None:
            self.attrs["class"] = np.array([cls])
        if tags is not None:
            self.attrs["tags"] = np.array([tags])
        self.line = np.array([[1., y], [9., y]])

    def boxes(self, frame):
        return self.line.reshape(1, 4)

    def parts(self, i):
        return [[self.line]] if self.kind[0] != mapgeom.POLYGON else [[np.vstack(
            (self.line, self.line[::-1] + [0., 1.], self.line[0]))]]

    def __len__(self):
        return 1


class FrenchGardenInputs(unittest.TestCase):
    def read(self, *items):
        args = (None, items, (0., 0., 10., 10.))
        extras = []
        with patch.object(mapgeom, "enu_xy", side_effect=lambda feats, frame, xy: xy.T):
            ordinary = streetfront.barrier_lines(*args)
            unchanged = streetfront.barrier_lines(*args, garden_extras=extras)
        np.testing.assert_equal(ordinary, unchanged)
        return len(ordinary), len(extras)

    def test_french_renderer_and_garden_agree_on_wire(self):
        item = Layer("other", '{"barrier":"Fence","fence_type":"wire"}')
        self.assertEqual(fences.french_panel("other", fences._tags(item, 0), "north", "one"), "mesh")
        self.assertEqual(self.read(item), (0, 1))

    def test_tag_only_and_mixed_case(self):
        for tag in ("fence", "wall", "hedge"):
            self.assertEqual(self.read(Layer(None, '{"barrier":"  '+tag.upper()+' "}')), (0, 1))
        self.assertEqual(self.read(Layer(" Wall ")), (0, 1))

    def test_chain_types(self):
        for cls in sorted(fences.CHAIN_TYPES):
            self.assertEqual(self.read(Layer(cls)), (0, 1))

    def test_mapped_ring_and_seam(self):
        wall = Layer(tags='{"barrier":"wall"}', kind=mapgeom.POLYGON)
        self.assertEqual(self.read(wall, wall), (0, 1))
        self.assertEqual(self.read(wall, Layer("wall")), (1, 0))
        self.assertEqual(self.read(Layer("wall"), wall), (1, 0))
        self.assertEqual(self.read(wall, Layer("chain_link", fid="two")), (0, 2))

    def test_already_recognised(self):
        for cls in ("fence", "hedge", "wall", "guard_rail", "retaining_wall", "ditch"):
            self.assertEqual(self.read(Layer(cls, '{"barrier":"wall"}')), (1, 0))

    def test_not_a_boundary(self):
        for tags in ("", "null", "[]", "{", '{"fence_type":"wire"}', '{"barrier":"gate"}'):
            self.assertEqual(self.read(Layer(tags=tags)), (0, 0))

    def test_filtering(self):
        tags = '{"barrier":"fence"}'
        for kwargs in ({"kind": mapgeom.POINT}, {"layer": "water"}, {"y": 32.}, {"level": 1}):
            self.assertEqual(self.read(Layer(tags=tags, **kwargs)), (0, 0))
        self.assertEqual(self.read(Layer(tags='{"barrier":"wall","bridge":"yes"}')), (0, 0))

    def test_candidates_for_parallel_match(self):
        lines = []
        items = [Layer("ditch"), Layer("guard_rail", fid="two"), Layer("wall", fid="three"),
                 Layer("other", '{"barrier":"fence"}', fid="four"), Layer("hedge", fid="five", level=1)]
        with patch.object(mapgeom, "enu_xy", side_effect=lambda feats, frame, xy: xy.T):
            ordinary = streetfront.barrier_lines(None, items, (0., 0., 10., 10.), garden_lines=lines)
        self.assertEqual((len(ordinary), len(lines)), (4, 2))

    def test_offset_reversed_split_and_controls(self):
        import guardrails
        edge = np.array([[0., 0.], [10., 0.]])
        def hit(*lines):
            return fences.garden_occupied(edge, guardrails._parapet_segments(lines))
        self.assertTrue(hit([[10., 1.15], [0., 1.15]]))
        self.assertTrue(hit([[0., .9], [5., 1.]], [[5., 1.], [10., .95]]))
        self.assertFalse(hit([[5., -1.], [5., 5.]]))
        self.assertFalse(hit([[0., 2.], [10., 2.]]))
        self.assertFalse(hit([[.5, 1.], [1., 1.]]))
        self.assertFalse(hit([[2., 1.], [2., 1.]]))
        self.assertFalse(hit())

    def test_only_rear_run_suppressed(self):
        import frbackyarddecor
        import guardrails
        edge = np.array([[0., 0.], [0., 8.], [10., 8.], [10., 0.]])
        mapped = guardrails._parapet_segments([[[0., 9.15], [10., 9.15]]])
        runs = frbackyarddecor._panel_runs((edge,))
        self.assertEqual([fences.garden_occupied(line, mapped) for line in runs], [False, True, False])


if __name__ == "__main__":
    unittest.main()
