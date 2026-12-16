"""Measured property edges from real infrastructure schemas to both CDAE slots."""
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import blockworker
import boundarymesh
import cdae
import fences
import geodesy
import geotiles
import mapgeom


def slope(xy):
    return 32. + .20 * xy[:, 0] - .06 * xy[:, 1]


class BoundaryTest(unittest.TestCase):
    frame = geodesy.EnuFrame(46.4, 2.5, 0.)
    box = (0., 0., 100., 100.)

    def source(self, ident, cls, xy, height=np.nan, kind=None, **tags):
        xy = np.asarray(xy, float)
        lat, lon, _ = self.frame.enu_to_geodetic(*xy.T, np.zeros(len(xy)))
        if kind is None:
            kind = mapgeom.POINT if len(xy) == 1 else mapgeom.LINE
        attrs = dict(subtype=np.array(["barrier"]), tags=np.array([json.dumps(tags)]),
                     height=np.array([height]), **{"class": np.array([cls])})
        return mapgeom.Features(layer="infrastructure", ids=np.array([ident]), kind=np.array([kind], np.uint8),
                                part_off=np.array([0, 1]), ring_off=np.array([0, 1]), coord_off=np.array([0, len(xy)]),
                                lonlat=np.column_stack((lon, lat)), attrs=attrs)

    def mapped(self, *sources, box=None, **kwargs):
        out = []
        # One feature per synthetic cell allows repeated keys and traversal in
        # either direction without changing the upstream sorted-table contract.
        with (patch("house_regions.profile", return_value="central"),
              patch("mapcells.cells_for_points", return_value=list(range(len(sources))))):
            rows = fences.rows(self.frame, lambda key: sources[key], box or self.box,
                               lambda lat, lon: np.full_like(lat, 32.), french=True,
                               ground=slope, boundary_mesh=out, **kwargs)
        self.assertEqual(rows, [])
        return out

    def test_measured_height_independent_of_span_slope_and_columns(self):
        for source, expected in (("45 cm", .45), ("1000mm", 1.), ("1,8 m", 1.8), ("2.5", 2.5),
                                 ("5.5 metres", 5.5), ("6' 6\"", 1.9812), ("7ft", 2.1336)):
            with self.subTest(source=source):
                f = self.source("wall", "wall", [[2., 15.], [2.7, 15.], [9., 15.]], 1.15,
                                barrier="wall", material="brick")
                f.attrs["tags"] = np.array([json.dumps(dict(height=source, material="brick"))])
                with self.assertLogs("earthd.boundarymesh", level="DEBUG"):
                    panels = self.mapped(f)
                self.assertGreater(len(panels), 1)
                self.assertAlmostEqual(panels[0]["a"][0], 2., places=6)
                self.assertAlmostEqual(panels[-1]["b"][0], 9., places=6)
                for panel in panels:
                    self.assertAlmostEqual(panel["height"], expected)
                    for geom in boundarymesh.meshes([panel], (0., 0., 0.)):
                        xyz = geom[0]
                        for endpoint in [panel["a"], panel["b"]]:
                            end = xyz[np.isclose(xyz[:, 0], endpoint[0])]
                            self.assertAlmostEqual(end[:, 2].max(), endpoint[2] + expected, places=6)
                            self.assertLess(end[:, 2].min(), endpoint[2])

    def test_invalid_units_use_normalized_column_then_local_median(self):
        for value in ("nan", "-3", "1.2;5", "9 to 12", "70m", "6'18\"", "2 metres approx"):
            with self.assertLogs("earthd.fences", level="DEBUG"):
                self.assertIsNone(fences._measurement(value, .10, 12., "height"))
        xy = [[10., 18.], [21., 18.]]
        a = self.source("east", "wall", xy, 1.8, material="plaster")
        b = self.source("centre", "wall", np.add(xy, [0., 6.]), material="plaster")
        c = self.source("west", "wall", np.add(xy, [0., 12.]), 1.6, material="plaster")
        r = self.mapped(c, b, a)
        self.assertTrue(all(p["style"] == "render" for p in r))
        self.assertAlmostEqual(next(p["height"] for p in r if p["fid"] == "centre"), 1.7)
        self.assertEqual(self.mapped(a, b, c), r)

    def test_wire_classes_ground_exclusions_and_spatial_ownership(self):
        line = np.array([[8., 7.], [51., 7.], [84., 12.]])
        styles = {"wire": "wire", "wire_mesh": "mesh", "chain_link": "chain", "welded_mesh": "mesh"}
        for key in ("fence:type", "fence_type"):
            for kind, style in styles.items():
                f = self.source("line", "other", line, **{"barrier": "fence", key: kind})
                panels = self.mapped(f)
                self.assertEqual({p["style"] for p in panels}, {style})
                left = self.mapped(f, box=(0., 0., 50., 100.))
                right = self.mapped(f, box=(50., 0., 100., 100.))
                self.assertEqual(left + right, panels)
                self.assertEqual(self.mapped(f, f), panels)
        for tags in (dict(layer="-1"), dict(location="underground"), dict(tunnel="yes"), dict(bridge="yes")):
            self.assertFalse(self.mapped(self.source("line", "fence", line, **tags)))

    def test_exact_gate_width_and_road_drive_sign_clearance(self):
        fence = self.source("f", "fence", [[2., 20.], [45., 20.], [97., 20.]], fence_type="wire")
        gate = self.source("g", "other", [[45., 20.]], barrier="gate", width="480cm")
        high = self.source("upper", "gate", [[15., 20.]], layer="1")
        drive = [(np.array([[63., 0.], [63., 40.]]), 2.)]
        roads = [("r", SimpleNamespace(width=7.), [[20., 0.], [20., 35.]], None)]
        panels = self.mapped(fence, gate, high, drives=drive, roads=roads)
        self.assertTrue(any(r["a"][0] < 15 < r["b"][0] for r in panels))
        for x, half in ((45., 2.50), (20., 3.5), (63., 2.)):
            self.assertTrue(all(p["b"][0] < x-half+1e-6 or p["a"][0] > x+half-1e-6 for p in panels))
        self.assertAlmostEqual(max(r["b"][0] for r in panels if r["b"][0] < 45.), 42.5, places=5)
        self.assertAlmostEqual(min(r["a"][0] for r in panels if r["a"][0] > 45.), 47.5, places=5)
        self.assertTrue(all(1.04 <= r["height"] <= 1.22 for r in panels))
        self.assertTrue(all(1.85 <= r["height"] <= 2. for r in self.mapped(
            self.source("fr", "fence", [[10., 5.], [20., 5.]], fence_type="wire", landuse="residential"))))

    def test_hedges_reserve_complete_walk_bends_and_sign_footprint(self):
        hedge = self.source("h", "hedge", [[10., 10.95], [38., 10.95], [38., 15.]], 1.85, width=".65m")
        walk = dict(pts=[[0., 10., 0.], [45., 10., 0.]], side=1, w=2.)
        sign = dict(pos=[29., 11.36, 0.])
        panels = self.mapped(hedge, walks=[walk], signs=[(None, [sign])])
        self.assertGreater(len(panels), 5)
        self.assertEqual({p["style"] for p in panels}, {"trim"})
        self.assertTrue(all(.28 <= p["width"] <= .65 for p in panels))
        near, far, rigid = boundarymesh.meshes(panels, (0., 0., 0.))
        self.assertFalse(len(rigid[1]))
        self.assertLess(len(far[1]), len(near[1]))
        for geom in [near, far]:
            verts = geom[0]
            self.assertGreaterEqual(verts[:, 1].min(), 11.07999)
            self.assertGreater(np.linalg.norm(verts[:, :2] - sign["pos"][:2], axis=1).min(), 1.11)
        field = self.source("wild", "hedge", [[5., 81.], [80., 81.]], hedge="wild")
        row = self.mapped(field)
        self.assertEqual({p["style"] for p in row}, {"wild"})
        self.assertGreater(min(p["width"] for p in row), 1.4)

    def test_hedge_area_single_ownership(self):
        line = [[10., 35.], [22., 35.], [22., 38.], [10., 35.]]
        h = self.source("h", "hedge", line, kind=mapgeom.POLYGON, area="yes")
        with patch("vegetation.FR_COVER", "dense"):
            self.assertFalse(self.mapped(h))
            self.assertTrue(self.mapped(self.source("garden", "hedge", line, area="no")))
        with patch("vegetation.FR_COVER", ""):
            self.assertTrue(self.mapped(h))

    def test_all_batches_bind_existing_dds_and_trim_has_no_collision(self):
        mod = Path(__file__).resolve().parents[2] / "mod"
        root = mod / "beamng_earth"
        folder = root / "levels/beamng_earth/art/shapes/beamngEarth/fr_fences"
        refs = json.loads((folder / "main.materials.json").read_text())
        manifest = json.loads((mod / "texture_sources/textures.json").read_text())["textures"]
        for name, fields in refs.items():
            self.assertEqual(name, fields["mapTo"])
            for key, value in fields["Stages"][0].items():
                if key.endswith("Map"):
                    asset = value.lstrip("/")
                    self.assertTrue(asset.endswith(".dds"))
                    if asset in manifest:
                        self.assertTrue((mod / "texture_sources" / manifest[asset]["source"]).is_file())
                    else:
                        self.assertEqual((root / asset).read_bytes()[:4], b"DDS ")
        self.assertNotIn("Colmesh", (folder / "bne_fr_fence_trim.dae").read_text())
        for style in ("wire", "chain", "mesh", "rails", "slats", "iron", "wood", "limestone",
                      "brick", "dark_stone", "render", "wild", "trim"):
            src = [(style, (style, 1.2, 0., 1.2, .5, 0, [[10., 35.], [22., 35.]]))]
            panels = boundarymesh.sections(self.box, src, [], slope)
            for geom in boundarymesh.meshes(panels, (0., 0., 0.)):
                for material in geom[3]:
                    self.assertIn("bne_fr_fence_mat_" + material, refs)

    def test_tall_explicit_stone_keeps_dedicated_pipeline(self):
        wall = self.source("w", "wall", [[12., 11.], [45., 11.]], 5.5, material="stone")
        self.assertFalse(self.mapped(wall))
        walls = fences.stone_walls(self.frame, lambda _: wall, self.box, None, country="FR", ground=slope)
        self.assertEqual(len(walls), 1)
        centres = walls[0]["base"] - walls[0]["toward"] * (fences.STONE_THICK_M / 2.)
        np.testing.assert_allclose(walls[0]["top"], slope(centres) + 5.5, atol=.01)

    def test_low_stone_obeys_generated_walk_drive_and_linear_gate(self):
        wall = self.source("a", "wall", [[8., 30.], [88., 30.]])
        gate = self.source("b", "gate", [[54., 30.], [61., 30.]])
        cell = mapgeom.concat(wall, gate)
        walk = dict(pts=[[23., 0., 0.], [23., 60., 0.]], side=1, w=2.)
        drive = (np.array([[38., 20.], [38., 40.]]), 1.9)
        runs = fences.stone_walls(self.frame, lambda _: cell, self.box, None, country="FR", walks=[walk],
                                  drives=[drive], ground=slope)
        self.assertEqual(len(runs), 4)
        for w in runs:
            x = w["base"][:, 0]
            for low, high in [(22., 24.), (36.1, 39.9), (54., 61.)]:
                self.assertTrue(x.max() < low or x.min() > high)

    def test_irregular_curb_and_crossing_halo(self):
        hedge = self.source("h", "hedge", [[10., 20.], [60., 20.]], 1.85, width=".65m")
        walk = dict(corner=dict(arc=[[20., 19.], [21., 19.5], [23., 20.], [23., 21.]],
                                outer=[[21.5, 22.], [19.5, 20.5]]))
        crossing = dict(a=[40., 15.], b=[40., 25.], w=2.)
        panels = self.mapped(hedge, walks=[walk], crossings=[crossing])
        self.assertGreater(len(panels), 5)
        for row in panels:
            self.assertTrue(row["b"][0] < 20. or row["a"][0] > 23.)
            self.assertTrue(row["b"][0] < 37.5 or row["a"][0] > 42.5)

    def test_geotile_and_collision_windows(self):
        tile = geotiles.geobox(*geotiles.tile_of(46.4, 2.5))
        a = self.source("a", "fence", [[2., 30.], [95., 30.]], fence_type="wire")
        hedge = self.source("h", "hedge", [[2., 10.], [28., 10.]])
        panels = self.mapped(a, hedge)
        parts = SimpleNamespace(chunks=[], ctx=[], walks_raw=[], dmesh=None, bld=None, props=None, wires=None,
                                park=None, tmesh=None, fuel=None, rmesh=None, guardrail_rows=None, garage_sound=(),
                                wells=[], boundaries=panels * 7)
        with tempfile.TemporaryDirectory() as folder:
            path, _, info = blockworker._write_geo_content(folder, "/v", tile, parts)
            data = json.loads(Path(folder, Path(path).name).read_text())
            self.assertFalse(info["parts"]["boundary"]["col"])
            self.assertTrue(info["parts"]["boundarycol"]["col"])
            self.assertTrue(data["colliders"]["boundarycol"])
            visual = cdae.read(Path(folder, Path(data["boundary"]["shape"]).name))
            rigid = cdae.read(Path(folder, Path(data["boundarycol"]["shape"]).name))
            self.assertEqual(visual["smallestVisibleDL"], 1)
            self.assertIn("bne_fr_fence_mat_wire", {m["name"] for m in visual["materials"]})
            self.assertEqual({m["name"] for m in rigid["materials"]}, {"bne_fr_fence_mat_render"})
            self.assertGreaterEqual(len(rigid["header"]["objectNames"]), 2)
            for m in rigid["meshes"]:
                if m["type"] == 0:
                    self.assertLessEqual(m["verts"][0], 4800)
                    self.assertLessEqual(m["indices"][0] // 3, 2400)
                    self.assertEqual(m["indices"][0] % 36, 0)


if __name__ == "__main__":
    unittest.main()
