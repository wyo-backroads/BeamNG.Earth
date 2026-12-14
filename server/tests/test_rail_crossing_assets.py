"""Lettering on the shipped crossing models must read from the driver's side."""
import json
from pathlib import Path
import unittest
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image

ART = Path(__file__).resolve().parents[2] / "mod/beamng_earth/levels/beamng_earth/art/shapes/beamngEarth"
NS = {"c": "http://www.collada.org/2005/11/COLLADASchema"}
REFLECTIVE = {"bne_rr_fr_reflective_red", "bne_rr_fr_reflective_white"}
FRENCH_PLAQUE = "bne_rr_fr_plaque"
FRENCH_PLAQUE_INK = "bne_rr_fr_plaque_ink"


class CrossingLetteringTest(unittest.TestCase):
    def test_crossing_sign_faces_retroreflect(self):
        def unique_keys(pairs):
            obj = dict(pairs)
            self.assertEqual(len(pairs), len(obj), "duplicate keys in rail crossing materials")
            return obj

        mats = json.loads((ART / "rail_crossing.materials.json").read_text(encoding="utf-8"),
                          object_pairs_hook=unique_keys)
        faces = {"bne_rr_crossbuck", "bne_rr_cross_eu", "bne_rr_walk", "bne_rr_fr_plaque"} | REFLECTIVE
        self.assertEqual({name for name, mat in mats.items() if mat["Stages"][0].get("retroreflectivity")}, faces)
        for name in faces:
            with self.subTest(face=name):
                mat = mats[name]
                self.assertEqual(mat["version"], 1.5)
                self.assertEqual(mat["Stages"][0]["retroreflectivity"], 0.8)
                self.assertFalse(mat.get("translucent"))

        # Light returns from the white board only. The ink uses the same opaque
        # alpha-test setup as the regional sign glyphs.
        face = mats[FRENCH_PLAQUE]["Stages"][0]
        self.assertTrue(all(channel > 0.8 for channel in face["baseColorFactor"][:3]))
        self.assertNotIn("baseColorMap", face)
        self.assertNotIn("opacityMap", face)
        ink = mats[FRENCH_PLAQUE_INK]
        stage = ink["Stages"][0]
        self.assertEqual(stage["baseColorFactor"], [0, 0, 0, 1])
        self.assertEqual(stage["metallicFactor"], 0)
        self.assertGreaterEqual(stage["roughnessFactor"], 0.8)
        self.assertFalse(stage.get("retroreflectivity"))
        self.assertTrue(ink["alphaTest"])
        self.assertEqual(ink["alphaRef"], 80)
        self.assertFalse(ink["doubleSided"])
        self.assertFalse(ink["translucent"])
        self.assertFalse(ink["castShadows"])
        sources = ART.parents[5] / "texture_sources"
        textures = json.loads((sources / "textures.json").read_text(encoding="utf-8"))["textures"]
        self.assertNotIn(stage["opacityMap"].replace("_ink.data", "").lstrip("/"), textures)
        texture = textures[stage["opacityMap"].lstrip("/")]
        self.assertEqual((texture["format"], texture["role"]), ("BC4", "data"))
        with Image.open(sources / texture["source"]) as img:
            self.assertEqual(img.size, (256, 128))
            mask = np.array(img.convert("L"))
            self.assertEqual(int(mask[0, 0]), 0)
            self.assertEqual(int(mask.max()), 255)
            # Verify the three lines occupy their original regions within the border.
            for start, end in ((16, 41), (51, 76), (86, 111)):
                self.assertGreater(np.count_nonzero(mask[start:end, 9:-9] >= ink["alphaRef"]), 450)

    def test_french_equipment_has_registered_assets_and_collision(self):
        root = Path(__file__).resolve().parents[2]
        lua = (root / "mod/beamng_earth/lua/ge/extensions/beamngEarth/trees.lua").read_text(encoding="utf-8")
        for kind, group in (("cross", "rrcross_fr"), ("flash", "rrflash_fr"), ("gate", "rrgate_fr"),
                            ("manual", "rrgate_manual_fr"), ("exit", "rrgate_exit_fr"), ("fence", "rrfence_fr"),
                            ("walk", "rrwalk_fr")):
            name = f"bne_rr_fr_{kind}"
            with self.subTest(kind=kind):
                mesh = ET.parse(ART / f"{name}.dae")
                nodes = {n.attrib["name"] for n in mesh.findall(".//c:node", NS)}
                self.assertTrue({f"{name}64", f"{name}8", f"Colmesh_{name}-1"} <= nodes)
                self.assertIn(group + " = { { '/levels/beamng_earth/art/shapes/beamngEarth/" + name + "'", lua)
                self.assertIn(group + " = true", lua)
                bindings = [m.attrib["symbol"] for m in mesh.findall(".//c:instance_material", NS)]
                plaques = 2 if kind in {"flash", "gate", "manual"} else 0
                self.assertEqual(bindings.count(FRENCH_PLAQUE + "-mat"), plaques)
                self.assertEqual(bindings.count(FRENCH_PLAQUE_INK + "-mat"), plaques)
                self.assertEqual("bne_rr_lens-mat" in bindings, kind in {"flash", "gate"})

    def test_french_footway_triangle_is_upright_solid_geometry_at_both_lods(self):
        name = "bne_rr_fr_walk"
        model = ET.parse(ART / f"{name}.dae")
        for size in (64, 8):
            gid = f"{name}{size}-g"
            mesh = model.find(f".//c:geometry[@id='{gid}']/c:mesh", NS)
            pos = mesh.find(f"c:source[@id='{gid}-p']/c:float_array", NS)
            pts = np.fromstring(pos.text, sep=" ").reshape(-1, 3)
            self.assertAlmostEqual(pts[:, 2].max(), 2.52)
            self.assertEqual(pts[:, 2].min(), 0.)
            self.assertIsNone(mesh.find("c:triangles[@material='bne_rr_walk-mat']", NS))
            faces = {}
            for mat in ("bne_rr_fr_reflective_red", "bne_rr_black", "bne_rr_white"):
                idx = mesh.find(f"c:triangles[@material='{mat}-mat']/c:p", NS)
                tri = pts[np.fromstring(idx.text, dtype=int, sep=" ").reshape(-1, 3)]
                normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
                self.assertTrue(np.all(normal[:, 1] < 0), "driver sees the front of every face")
                faces[mat] = tri.reshape(-1, 3)
            border = faces["bne_rr_fr_reflective_red"]
            self.assertLess(np.ptp(border[border[:, 2] > 2.43, 0]), .2)
            self.assertGreater(np.ptp(border[border[:, 2] < 1.86, 0]), .7)
            black = faces["bne_rr_black"]
            self.assertGreater(black[:, 2].min(), border[:, 2].min())
            self.assertLess(black[:, 2].max(), border[:, 2].max())
            self.assertLess(black[:, 1].max(), border[:, 1].min())

    def test_french_exit_gate_only_has_its_cabinet_collision(self):
        name = "bne_rr_fr_exit"
        model = ET.parse(ART / f"{name}.dae")
        collider = model.find(f".//c:source[@id='{name}-col-g-p']/c:float_array", NS)
        pts = np.fromstring(collider.text, sep=" ").reshape(-1, 3)
        np.testing.assert_allclose(pts.min(0), (-.55, .05, 0.))
        np.testing.assert_allclose(pts.max(0), (-.19, .47, 1.18))

    def test_french_plaque_ink_follows_the_board_at_both_distances(self):
        for kind in ("gate", "manual", "flash"):
            name = f"bne_rr_fr_{kind}"
            model = ET.parse(ART / f"{name}.dae")
            for size in (64, 8):
                with self.subTest(model=name, size=size):
                    gid = f"{name}{size}-g"
                    mesh = model.find(f".//c:geometry[@id='{gid}']/c:mesh", NS)
                    pos = mesh.find(f"c:source[@id='{gid}-p']/c:float_array", NS)
                    pts = np.fromstring(pos.text, sep=" ").reshape(-1, 3)
                    layers = []
                    for name_of_layer in (FRENCH_PLAQUE, FRENCH_PLAQUE_INK):
                        faces = mesh.find(f"c:triangles[@material='{name_of_layer}-mat']/c:p", NS)
                        layers.append(pts[np.fromstring(faces.text, sep=" ", dtype=int)])
                    board, ink = layers
                    np.testing.assert_allclose(ink, board - (0., .004, 0.), atol=1e-6)

    def test_french_sheeting_is_bound_to_the_sign_face_and_barrier_at_both_distances(self):
        for kind in ("cross", "gate", "manual", "exit", "flash", "fence"):
            name = f"bne_rr_fr_{kind}"
            model = ET.parse(ART / f"{name}.dae")
            for size in (64, 8):
                with self.subTest(model=name, size=size):
                    geom_id = f"{name}{size}-g"
                    mesh = model.find(f".//c:geometry[@id='{geom_id}']/c:mesh", NS)
                    nodes = model.find(f".//c:node[@name='{name}{size}']", NS)
                    reflective = {t.attrib["material"].removesuffix("-mat"): t
                                  for t in mesh.findall("c:triangles", NS)
                                  if t.attrib["material"].removesuffix("-mat") in REFLECTIVE}
                    bound = {e.attrib["symbol"].removesuffix("-mat")
                             for e in nodes.findall(".//c:instance_material", NS)} & REFLECTIVE
                    want = REFLECTIVE if kind in {"cross", "gate", "manual", "exit"} else set()
                    self.assertEqual(reflective.keys(), want)
                    self.assertEqual(bound, want)
                    positions = mesh.find(f"c:source[@id='{geom_id}-p']/c:float_array", NS)
                    pts = np.fromstring(positions.text, sep=" ").reshape(-1, 3)
                    for triangles in reflective.values():
                        indices = np.fromstring(triangles.find("c:p", NS).text, sep=" ", dtype=int).reshape(-1, 3)
                        surface = pts[indices]
                        if kind == "cross":
                            normal = np.cross(surface[:, 1] - surface[:, 0], surface[:, 2] - surface[:, 0])
                            self.assertTrue(np.all(normal[:, 1] < 0.), "sheeting is on the driver-facing side")
                        else:
                            self.assertTrue(np.all(surface[:, :, 0] < -.3), "sheeting stays off the signal post")
                            self.assertTrue(np.all(surface[:, :, 2] > 1.), "sheeting stays on the raised arm")

    def test_text_runs_to_the_drivers_right_on_every_lod_and_gate_variant(self):
        for name in ("crossbuck", "flasher", "gate", "gate_l"):
            root = ET.parse(ART / f"bne_rr_{name}.dae")
            count = 0
            for mesh in root.findall(".//c:mesh", NS):
                sources = {s.attrib["id"]: np.fromstring(s.find("c:float_array", NS).text, sep=" ")
                           for s in mesh.findall("c:source", NS)}
                for triangles in mesh.findall("c:triangles", NS):
                    if triangles.attrib["material"] != "bne_rr_crossbuck-mat":
                        continue
                    inputs = triangles.findall("c:input", NS)
                    vertex = next(i for i in inputs if i.attrib["semantic"] == "VERTEX")
                    tex = next(i for i in inputs if i.attrib["semantic"] == "TEXCOORD")
                    positions = mesh.find("c:vertices/c:input", NS).attrib["source"][1:]
                    pts = sources[positions].reshape(-1, 3)
                    uv = sources[tex.attrib["source"][1:]].reshape(-1, 2)
                    stride = 1 + max(int(i.attrib["offset"]) for i in inputs)
                    indices = np.fromstring(triangles.find("c:p", NS).text, sep=" ", dtype=int).reshape(-1, stride)
                    for tri in indices.reshape(-1, 3, stride):
                        p = pts[tri[:, int(vertex.attrib["offset"])]]
                        t = uv[tri[:, int(tex.attrib["offset"])]]
                        # An observer in -Y sees +X to their right. Reconstruct
                        # the atlas's U axis from the shipped triangle itself.
                        axes = np.linalg.solve(np.column_stack((t, np.ones(3))), p)
                        with self.subTest(model=name, triangle=count):
                            self.assertGreater(axes[0, 0], 0)
                            self.assertGreater(axes[1, 2], 0)
                        count += 1
            self.assertEqual(count, 8, name)
