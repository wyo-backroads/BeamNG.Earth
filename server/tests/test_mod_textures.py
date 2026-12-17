"""The game loads only DDS textures of the mod (2026-11-11): a PNG a material names goes through the engine's
TextureCooker at run time, which has deadlocked the game under heavy loading and cooks every texture again for each
copy of the mod (a BeamMP server's). Since 2026-11-13 most of them are made at install time from lossless sources
(mod/texture_sources, modtextures.py, native texdds.rs; tools/mod_textures_dds.py makes the sources)."""
import hashlib
import io
import json
import os
import re
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
MOD = ROOT / "mod" / "beamng_earth"
LEVEL = MOD / "levels" / "beamng_earth"
TERRAINS = LEVEL / "art" / "terrains"      # (heightmaps / layer maps / TerrainMaterial sources: not the cooker's)
FMT_BLOCK = {71: 8, 72: 8, 80: 8, 81: 8, 77: 16, 78: 16, 83: 16, 84: 16, 98: 16, 99: 16}
FMT_NAME = {"BC4": 80, "BC5": 83, "BC7": 98, "BC7_SRGB": 99}
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import modtextures  # noqa: E402


def dds_levels(data):
    """[(w, h, bytes)] of block-compressed or packed 32-bit RGB DDS mips; asserts the file size."""
    assert data[:4] == b"DDS ", "not a DDS"
    h, w = struct.unpack_from("<II", data, 12)
    mips = max(1, struct.unpack_from("<I", data, 28)[0])
    four = data[84:88]
    if four == b"DX10":
        block, off = FMT_BLOCK[struct.unpack_from("<I", data, 128)[0]], 148
    elif four == b"\0" * 4:
        flags = struct.unpack_from("<I", data, 80)[0]
        bits = struct.unpack_from("<I", data, 88)[0]
        assert flags & 0x40 and bits == 32, "expected packed 32-bit RGB(A)"
        block, off = None, 128
    else:
        block, off = {b"DXT1": 8, b"ATI1": 8, b"BC4U": 8, b"DXT5": 16, b"ATI2": 16, b"BC5U": 16}[four], 128
    out = []
    for k in range(mips):
        lw, lh = max(1, w >> k), max(1, h >> k)
        n = lw * lh * 4 if block is None else ((lw + 3) // 4) * ((lh + 3) // 4) * block
        out.append((lw, lh, n))
        off += n
    assert off == len(data), (off, len(data))
    return out


def material_textures():
    """{vfs path: [materials.json files naming it]} for every /levels/beamng_earth/ texture a material names."""
    out = {}
    # (cliff_materials.src.json: the cliffs' materials, loaded by cliffmaterials.lua by path only when cliffs are on)
    for p in [*LEVEL.rglob("*.materials.json"), *LEVEL.rglob("*_materials.src.json")]:
        for m in re.finditer(r'"(/levels/beamng_earth/[^"]+\.(?:png|dds|jpg))"', p.read_text(encoding="utf-8")):
            out.setdefault(m.group(1), []).append(p.name)
    return out


def made():
    """{path relative to the mod, lower case: entry} of the textures made at install."""
    return {k.lower(): v for k, v in modtextures.manifest().items()}


def check_pow2_mips(test, data, what):
    levels = dds_levels(data)
    w, h = levels[0][:2]
    test.assertTrue(w & (w - 1) == 0 and h & (h - 1) == 0,
                    f"{what}: power-of-two sides (the engine refuses a compressed texture of any other size)")
    if len(levels) > 1 or max(levels[0][:2]) > 64:
        test.assertEqual(levels[-1][:2], (1, 1), f"{what}: the mips down to 1 x 1")


class ModTexturesTest(unittest.TestCase):
    def test_terrain_layers_keep_distinct_persistent_ids(self):
        rows = json.loads((TERRAINS / "main.materials.json").read_text(encoding="utf-8"))
        self.assertEqual(len({r["persistentId"] for r in rows.values()}), len(rows))
        for region, number, model in (("FrenchCrop", 74, "DIRT"), ("Wet", 75, "MUD"),
                                      ("Lavender", 76, "DIRT"), ("Bush", 77, "DIRT")):
            row = rows["bngEarthGround" + region]
            self.assertEqual(row["persistentId"], f"3b0f6f0e-8f5e-4a51-9a59-0b8e2f6a1c{number}")
            self.assertEqual(row["groundmodelName"], model)

    def test_night_window_atlases_use_white_and_amber_light(self):
        import numpy as np
        from PIL import Image

        assets = LEVEL / 'art' / 'shapes' / 'beamngEarth'
        sources = ROOT / 'mod' / 'texture_sources' / assets.relative_to(MOD)
        families = [(sources, f'bne_{kind}_night_e{{}}.webp') for kind in ('facade', 'office', 'sky')]
        families.append((assets / 'fr_urban', 'windows{}.emissive.dds'))
        for directory, name in families:
            if not (directory / name.format('')).is_file() and directory.name == 'fr_urban':
                continue  # This family is supplied by the French scenery pack.
            pixels = []
            for step in ('', '_late', '_dawn'):
                path = directory / name.format(step)
                with self.subTest(path.name), Image.open(path) as image:
                    rgb = np.asarray(image.convert('RGB'))
                    peak = rgb.max(axis=2)
                    lit = peak > 30
                    pixels.append(lit.sum())
                    self.assertTrue(lit.any())
                    self.assertTrue(np.all(rgb.min(axis=2)[lit] >= .70 * peak[lit]))
                    self.assertGreater((peak <= 5).sum(), lit.sum())
            self.assertGreater(pixels[0], pixels[1])
            self.assertGreater(pixels[1], pixels[2])

    def test_ground_detail_keeps_neutral_grain_and_distance_fade_in_bc7(self):
        import numpy as np
        from PIL import Image

        data = (MOD / "art/beamngEarth/detail_ground.dds").read_bytes()
        self.assertEqual(data[84:88], b"DX10")
        self.assertEqual(struct.unpack_from("<I", data, 128)[0], 98)  # BC7 UNORM
        levels = dds_levels(data)
        self.assertEqual([(w, h) for w, h, _ in levels], [(512 >> k, 512 >> k) for k in range(10)])
        offset = 148
        contrast = []
        for w, h, size in levels:
            # Read each authored mip as the only level of the texture.
            header = bytearray(data[:148])
            struct.pack_into("<5I", header, 12, h, w, size, 0, 1)
            with Image.open(io.BytesIO(header + data[offset:offset + size])) as image:
                r, g, b, a = np.asarray(image).transpose(2, 0, 1)
            np.testing.assert_array_equal(r, g)
            np.testing.assert_array_equal(r, b)
            np.testing.assert_array_equal(a, 255)
            contrast.append(float(r.std()))
            if w <= 16:
                np.testing.assert_array_equal(r, 128)
            offset += size
        self.assertGreater(contrast[0], 6)
        self.assertEqual(sorted(contrast, reverse=True), contrast)

    def test_cliff_materials_not_loaded_by_the_engine(self):
        """The engine loads every *.materials.json under the level at each level load: the cliffs' materials (their DDS
        made only with BNE_CLIFFS) carry another name, read by cliffmaterials.lua by path when cliffs are on."""
        self.assertEqual([p.name for p in LEVEL.rglob("cliff*.materials.json")], [])
        self.assertTrue((LEVEL / "art/shapes/beamngEarth/cliff_materials.src.json").is_file())

    def test_no_png_textures_left_in_the_level(self):
        left = [str(p.relative_to(MOD)) for p in LEVEL.rglob("*") if p.suffix.lower() in (".png", ".jpg", ".tga")
                and TERRAINS not in p.parents and p.name != "beamng_earth_preview.jpg"]
        self.assertEqual(left, [], "PNG textures in the level: run tools/mod_textures_dds.py (the engine cooks a PNG "
                                   "at run time)")

    def test_texture_sources_are_bundled(self):
        """WebP sources stay outside the installed mod. Shared PNG sources are imported by the terrain packer."""
        self.assertEqual([str(p) for p in MOD.rglob("*.webp")], [])
        for rel, e in modtextures.manifest().items():
            self.assertTrue(rel.endswith(".dds"), rel)
            self.assertIn(e["format"], FMT_NAME, rel)
            self.assertIn(e["role"], ("color", "normal", "data"), rel)
            source = Path(modtextures.source_path(e))
            self.assertTrue(source.is_file(), e["source"])
            if e.get("source_in_level"):
                self.assertIn(TERRAINS, source.parents)
            self.assertFalse((MOD / rel).exists(), f"{rel} is made at install: not in the tree")

    def test_french_mesh_materials_use_dds_from_the_terrain_sources(self):
        import numpy as np
        from PIL import Image

        materials = LEVEL / "art/shapes/beamngEarth/fr_road_surfaces.materials.json"
        textures = set(re.findall(r'"/(levels/beamng_earth/art/terrains/fr_ground/[^"]+)"',
                                  materials.read_text(encoding="utf-8")))
        self.assertTrue(textures)
        manifest = modtextures.manifest()
        for rel in sorted(textures):
            with self.subTest(rel=rel):
                self.assertTrue(rel.endswith(".dds"))
                entry = manifest[rel]
                self.assertTrue(entry["source_in_level"])
                if entry.get("skip_largest_mip"):
                    with Image.open(modtextures.source_path(entry)) as im:
                        pixels = np.asarray(im)
                        for row, col in ((0, 1), (1, 0), (1, 1)):
                            np.testing.assert_array_equal(pixels[::2, ::2], pixels[row::2, col::2])

    def test_every_material_texture_exists(self):
        lower = {str(p).lower() for p in LEVEL.rglob("*")}
        at_install = made()
        missing = []
        for vfs, files in sorted(material_textures().items()):
            path = MOD / vfs.lstrip("/")
            if str(path).lower() not in lower and vfs.lstrip("/").lower() not in at_install:
                missing.append((vfs, files[0]))
            elif TERRAINS not in path.parents:
                self.assertTrue(vfs.endswith(".dds"), vfs)
        self.assertEqual(missing, [])

    def test_every_dds_in_the_tree_is_pow2_with_its_whole_mip_chain(self):
        for p in LEVEL.rglob("*.dds"):
            if TERRAINS in p.parents:
                continue
            with self.subTest(p.name):
                check_pow2_mips(self, p.read_bytes(), p.name)

    def test_install_makes_every_texture(self):
        """modtextures.build (install.py's step) makes every DDS of the manifest: its format, pow2 sides, whole mip
        chain; a second build keeps them all (the stamp); the bytes are the same with one thread."""
        todo = modtextures.plan(env={"BNE_CLIFFS": "1", "BNE_CLIFF_ROAD_CUTS": "1"})
        self.assertGreater(len(todo), 140)
        with tempfile.TemporaryDirectory() as d:
            n, kept, _s = modtextures.build(d, todo)
            self.assertEqual((n, kept), (len(todo), 0))
            for rel, e in todo.items():
                with self.subTest(rel):
                    data = (Path(d) / rel).read_bytes()
                    self.assertEqual(struct.unpack_from("<I", data, 128)[0], FMT_NAME[e["format"]])
                    check_pow2_mips(self, data, rel)
                    if e.get("skip_largest_mip"):
                        from PIL import Image

                        with Image.open(e["path"]) as source:
                            self.assertEqual(dds_levels(data)[0][:2], tuple(side // 2 for side in source.size))
            self.assertTrue(modtextures.current(d, todo))
            self.assertEqual(modtextures.reusable(d, todo), set(todo))
            # one texture of each kind again on one thread: the same bytes (deterministic)
            kinds = {}
            for rel, e in sorted(todo.items()):
                kinds.setdefault((e["format"], e["role"], e.get("derive", "").split(":")[0]), rel)
            sub = {rel: todo[rel] for rel in kinds.values()}
            with tempfile.TemporaryDirectory() as d2:
                modtextures.build(d2, sub, threads=1)
                for rel in sub:
                    self.assertEqual(hashlib.sha256((Path(d2) / rel).read_bytes()).hexdigest(),
                                     hashlib.sha256((Path(d) / rel).read_bytes()).hexdigest(), rel)
            # a changed source: only its texture is made again
            stamp = json.loads((Path(d) / modtextures.STAMP).read_text())
            some = sorted(todo)[0]
            stamp[some]["key"] = "0" * 64
            (Path(d) / modtextures.STAMP).write_text(json.dumps(stamp))
            self.assertEqual(modtextures.reusable(d, todo), set(todo) - {some})

    def test_encode_batches_keep_fallback_and_cache_stamp(self):
        from PIL import Image

        native = modtextures.native()
        with tempfile.TemporaryDirectory() as d:
            work = Path(d)
            mod, cache = work / "mod", work / "cache"
            mod.mkdir()
            cache.mkdir()
            source, fallback = work / "normal.png", work / "fallback.png"
            Image.new("RGB", (8, 8), (12, 34, 56)).save(source)
            Image.new("RGB", (8, 8), (78, 90, 123)).save(fallback)
            encoded = native.texture_dds(source.read_bytes(), "BC7", "data")
            (mod / "kept.dds").write_bytes(encoded)
            (cache / "already-cached.dds").write_bytes(encoded)
            todo = {f"tiles/{i}.dds": dict(path=str(source), key=f"tile-{i}", format="BC7", role="data")
                    for i in range(6)}
            todo["tiles/3.dds"].update(path=str(work / "missing.png"),
                                       fallback=dict(path=str(fallback), key="bundled"))
            todo["kept.dds"] = dict(todo["tiles/0.dds"], key="already-kept")
            todo["cached.dds"] = dict(todo["tiles/0.dds"], key="already-cached")

            encoder = mock.Mock(texture_dds_files=mock.Mock(wraps=native.texture_dds_files))
            with mock.patch.object(modtextures, "native", return_value=encoder), \
                 mock.patch.object(modtextures, "DDS_BATCH_SIZE", 2):
                made_count, reused_count, _ = modtextures.build(str(mod), todo, keep={"kept.dds"},
                                                               threads=3, cache_dir=str(cache))

            self.assertEqual((made_count, reused_count), (6, 2))
            self.assertEqual([(len(call.args[0]), call.args[1]) for call in encoder.texture_dds_files.call_args_list],
                             [(2, 3), (2, 3), (1, 1), (2, 3)])
            bundled = native.texture_dds(fallback.read_bytes(), "BC7", "data")
            self.assertEqual((mod / "tiles/3.dds").read_bytes(), bundled)
            self.assertEqual((cache / "bundled.dds").read_bytes(), bundled)
            self.assertFalse((cache / "tile-3.dds").exists())
            self.assertTrue(modtextures.current(str(mod), todo))

    def test_derived_maps_are_the_tools_own(self):
        """A texture set's normal / roughness maps made from its colour map are the build tools' (bit for bit)."""
        import numpy as np
        from PIL import Image, ImageFilter
        import ingest_rail_textures as irt
        ef = modtextures.native()
        entries = modtextures.manifest()
        seen = set()
        for rel, e in sorted(entries.items()):
            kind = e.get("derive", "").split(":")[0]
            # ("coverage" is no derived map: level 0 as its source, the mips scaled, texdds.rs coverage_levels and its
            # tests; test_twig_lods)
            if not kind or kind in seen or kind == "coverage":
                continue
            seen.add(kind)
            src = (ROOT / "mod" / "texture_sources" / e["source"]).read_bytes()
            w, h, c, px = ef.texture_pixels(src)
            rgb = np.frombuffer(px, np.uint8).reshape(h, w, c)[..., :3].astype(np.float64)
            w, h, c, px = ef.texture_pixels(src, e["derive"])
            got = np.frombuffer(px, np.uint8).reshape(h, w, c)
            args = [float(v) for v in e["derive"].split(":")[1:]]
            if kind == "normal_fft":
                want = irt.normal_map(rgb, *args)
            elif kind == "rough_fft":
                want = irt.roughness_map(rgb, *args)[..., None]
            elif kind == "normal_box":       # (make_sett_texture.normal_map, NORMAL_STRENGTH = args[0], SIZE = w)
                lum = rgb.mean(2)
                hh = np.asarray(Image.fromarray(np.clip(lum, 0, 255).astype(np.uint8)).filter(
                    ImageFilter.GaussianBlur(1.4)), float) / 255
                dx = (np.roll(hh, -1, 1) - np.roll(hh, 1, 1)) * 0.5 * w / 64
                dy = (np.roll(hh, -1, 0) - np.roll(hh, 1, 0)) * 0.5 * w / 64
                n = np.stack([-dx * args[0], dy * args[0], np.ones_like(hh)], 2)
                n /= np.linalg.norm(n, axis=2, keepdims=True)
                want = ((n * 0.5 + 0.5) * 255).astype(np.uint8)
            else:                           # rough_box (make_sett_texture.roughness)
                lum = rgb.mean(2)
                lo, hi = np.percentile(lum, 5), np.percentile(lum, 95)
                t = np.clip((lum - lo) / max(hi - lo, 1.0), 0, 1)
                want = np.repeat(((0.97 - 0.17 * t) * 255)[:, :, None], 3, 2).astype(np.uint8)
            self.assertTrue(np.array_equal(got, want), rel)
        self.assertEqual(seen, {"normal_fft", "rough_fft", "normal_box", "rough_box"})

    def test_night_light_maps_exist(self):
        src = (MOD / "lua" / "ge" / "extensions" / "beamngEarth" / "nightlights.lua").read_text(encoding="utf-8")
        shapes = re.search(r"local SHAPES = '([^']+)'", src).group(1)
        steps = re.findall(r"steps\('([^']+)', '([^']+)'\)", src)
        self.assertGreater(len(steps), 3)
        at_install = made()
        for base, ext in steps:
            self.assertTrue(ext.endswith(".dds"), ext)
            for suffix in ("", "_late", "_dawn"):
                rel = (shapes + base + suffix + ext).lstrip("/")
                self.assertTrue((MOD / rel).exists() or rel.lower() in at_install, base + suffix + ext)


if __name__ == "__main__":
    unittest.main()
