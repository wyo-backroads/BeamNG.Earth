import unittest
from unittest.mock import patch

import numpy as np

import franceroads
import frmillau
from frsurfaces import MILLAU_ASPHALT
import geotiles
import roadmesh
import roads


PINS = ((44.08905, 3.02120), (44.08293, 3.02188))


def elevation(triangles, xy):
    a, b, c = triangles.transpose(1, 0, 2)
    e, f, h = b - a, c - a, xy - a[:, :2]
    det = e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0]
    valid = abs(det) > 1e-9
    det = np.where(valid, det, 1.)
    u = (h[:, 0] * f[:, 1] - h[:, 1] * f[:, 0]) / det
    v = (e[:, 0] * h[:, 1] - e[:, 1] * h[:, 0]) / det
    inside = valid & (u >= -1e-8) & (v >= -1e-8) & (u + v <= 1. + 1e-8)
    return (a[:, 2] + u * e[:, 2] + v * f[:, 2])[inside]


def mesh_parts(tile):
    model = frmillau.canonical(tile.frame, tile.box)
    origin = np.array((*tile.box[:2], 0.))
    elev = lambda lat, lon: np.full(np.shape(lat), 400.)
    view = roads.ChainView(roads.ChainStore(roads.BridgeProfiles, lambda key: None, elev), tile.frame)
    ctx = []
    chunks = roads.build_tile(tile.frame, tile, None, [], elev, bridges=view, country="FR", deck_context=ctx)
    deck = roadmesh.deck(chunks, origin, context=ctx, parapets=[], landmark=model)
    paint = frmillau.paint_mesh(tile.frame, chunks, deck, origin)
    slab_indices = deck[1][deck[4] == deck[3].index(MILLAU_ASPHALT)]
    return model, origin, deck, slab_indices, paint


class MillauPaintTest(unittest.TestCase):
    @patch.object(franceroads, "ON", True)
    def test_reported_tiles_project_to_their_slab_even_after_reanchoring(self):
        anchor = geotiles.WorldFrame(44.07993, 3.02688)
        for pin in PINS:
            with self.subTest(pin=pin):
                tile = geotiles.geobox(*geotiles.tile_of(*pin))
                _, origin, deck, top_faces, paint = mesh_parts(tile)
                self.assertEqual(paint[3], [franceroads.PAINT_MATERIAL])
                self.assertNotIn(franceroads.PAINT_MATERIAL, deck[3])
                for exact in (False, True):
                    part = {"pivot": float(np.median(deck[0][:, 2])), "relief": 0., "col": True, "ho": exact}
                    r, t, c = geotiles.placement(tile.frame, anchor, (0., 0., part["pivot"]))
                    slab = deck[0] + origin
                    placed = slab @ r.T + t
                    if exact:
                        placed += np.outer(slab[:, 2] - part["pivot"], c)
                    triangles = placed[top_faces]
                    ink = frmillau.place_paint(paint, tile.frame, anchor, origin, np.zeros(3), part)
                    centroids = ink[0][ink[1]].mean(axis=1)
                    for point in centroids[::max(1, len(centroids) // 60)]:
                        projected = elevation(triangles, point[:2])
                        self.assertTrue(len(projected), point)
                        self.assertAlmostEqual(point[2] - projected.max(), frmillau.PAINT_LIFT, delta=.00015)

    @patch.object(franceroads, "ON", True)
    def test_southbound_inner_edge_continues_at_the_reported_tile_seam(self):
        tile = geotiles.geobox(*geotiles.tile_of(*PINS[0]))
        other = geotiles.geobox(tile.gx + 1, tile.gy)
        model, origin, _, _, paint = mesh_parts(tile)
        _, other_origin, _, _, other_paint = mesh_parts(other)
        _, spec, axis, _ = model.decks()[0]
        _, width, paint_line = next((look, width, line) for look, width, line in franceroads.paint(spec, axis)
                                    if look.get("kind") == "edge" and look.get("side") == 1)
        st = model.axis.station(paint_line[:, :2])
        east = geotiles.info(tile.gx, tile.gy)[-1]
        _, lon, _ = geotiles.world_to_geodetic(tile.frame, paint_line)
        crossing = np.flatnonzero((lon[:-1] - east) * (lon[1:] - east) < 0)
        seam = np.interp(east, lon[crossing[0]:crossing[0] + 2], st[crossing[0]:crossing[0] + 2])
        tangent = frmillau._interpolate(seam + 1., st, paint_line) - frmillau._interpolate(seam - 1., st, paint_line)
        across = np.array([-tangent[1], tangent[0]]) / np.linalg.norm(tangent[:2])
        triangles = (paint[0] + origin)[paint[1]]
        others = geotiles.world_map(other.frame, tile.frame, other_paint[0] + other_origin)[other_paint[1]]
        for run in (-1., -.25, -.06, .06, .25, 1.):
            centre = frmillau._interpolate(seam + run, st, paint_line)[:2]
            for offset in (-.36 * width, 0., .36 * width):
                point = centre + across * offset
                hit = len(elevation(triangles, point)) > 0
                hit_other = len(elevation(others, point)) > 0
                self.assertNotEqual(hit, hit_other, (run, offset, point))

    @patch.object(franceroads, "ON", True)
    def test_both_directions_keep_travel_lane_and_shoulder_dash_gaps(self):
        tile = geotiles.geobox(*geotiles.tile_of(*PINS[1]))
        model, origin, _, _, paint = mesh_parts(tile)
        triangles = (paint[0] + origin)[paint[1]]
        lo = np.array(tile.box[:2]) + 8.
        hi = np.array(tile.box[2:]) - 8.
        for fid, spec, line, _ in model.decks():
            marks = franceroads.paint(spec, line)
            for kind, side, dash, gap in (("lane", None, 3., 10.), ("edge", -1, 39., 13.)):
                with self.subTest(fid=fid, kind=kind):
                    pieces = [p[:, :2] for look, _, p in marks
                              if look.get("kind") == kind and look.get("side") == side]
                    candidates = [p for p in pieces if np.all((p > lo) & (p < hi))]
                    self.assertGreaterEqual(len(candidates), 2)
                    for p in candidates:
                        self.assertAlmostEqual(np.linalg.norm(np.diff(p, axis=0), axis=1).sum(), dash, delta=.10)
                        self.assertTrue(len(elevation(triangles, (p[0] + p[1]) / 2.)))
                    for a, b in zip(candidates, candidates[1:]):
                        self.assertAlmostEqual(np.linalg.norm(b[0] - a[-1]), gap, delta=.10)
                        self.assertFalse(len(elevation(triangles, (a[-1] + b[0]) / 2.)))


if __name__ == "__main__":
    unittest.main()
