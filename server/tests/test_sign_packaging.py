"""The highway signs' file-backed server assets in the frozen app's data layout (from cody196's PR #363)."""
import shutil
import json
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "server"))

import exitsigns
import signstates
import milemarkers
import medianbarriers
import modtextures
from tools import build_app, package


def frozen_data(tmp):
    with mock.patch.object(build_app.subprocess, "run") as run:
        build_app.pyinstaller(tmp, "icon.ico", onefile=True, ver="0.0.0")
    command = run.call_args.args[0]
    bundle = Path(tmp) / "bundle"
    bundle.mkdir()
    for i, arg in enumerate(command[:-1]):
        if arg != "--add-data":
            continue
        source, destination = command[i + 1].split(build_app.SEP, 1)
        if Path(source).suffix in (".json", ".geojson"):
            target = bundle / destination / Path(source).name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
    return bundle


class PackagedExitSignsTest(unittest.TestCase):
    def test_bundled_lettering_builds_sign_mesh(self):
        # Populate a fake extraction folder from the actual PyInstaller command.
        # The source checkout has this JSON even when the download omits it.
        with tempfile.TemporaryDirectory() as tmp:
            bundle = frozen_data(tmp)

            with mock.patch.object(exitsigns, "__file__", str(bundle / "exitsigns.pyc")):
                exitsigns.lettering.cache_clear()
                try:
                    label = {"ref": "36", "names": ["Auburn"], "routes": []}
                    signs = []
                    for kind, distance in (("ramp", ""), ("advance", "1 MILE")):
                        width, height = exitsigns.dimensions(label, kind)
                        signs.append({"kind": kind, "label": label, "distance": distance,
                                      "centre": [0., 0., 0.], "travel": [1., 0.],
                                      "width": width, "height": height, "bottom": 2., "side": 1})
                    positions, triangles, uvs, materials, indices = exitsigns.build(signs, (0., 0., 0.))
                    self.assertEqual(uvs.shape, (len(positions), 2))
                    self.assertTrue(np.isfinite(positions).all())
                    self.assertGreater(len(triangles), 0)
                    # Both gore and advance panels now use compact guide lettering.
                    self.assertTrue(np.any(indices == materials.index("bne_guide_letters")))
                finally:
                    exitsigns.lettering.cache_clear()


class PackagedMileMarkersTest(unittest.TestCase):
    def test_frozen_inventory_and_corridors_load_without_source_checkout(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = frozen_data(tmp)
            caches = (milemarkers.references, medianbarriers._data, medianbarriers.inventory,
                      medianbarriers.direction_stations)
            with mock.patch.object(milemarkers, 'DATA', bundle / 'mile_markers_us.json'), \
                 mock.patch.object(medianbarriers, 'DATA', bundle / 'ky_interstate_medians.json'):
                for cache in caches:
                    cache.cache_clear()
                try:
                    refs, _ = milemarkers.references()
                    self.assertGreater(len(refs), 3000)
                    self.assertGreater(len(medianbarriers.inventory()[0]), 800)
                    self.assertTrue(any(o['mile_marker']['mile'] == 46.2 for o in refs))
                finally:
                    for cache in caches:
                        cache.cache_clear()

    def test_state_styles_and_client_assets_are_packaged(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = frozen_data(tmp)
            with mock.patch.object(signstates, 'DATA', bundle / 'sign_states.geojson'):
                signstates._polygons.cache_clear()
                try:
                    self.assertEqual(str(signstates.states(42.73, -84.55)), 'MI')
                    self.assertEqual(str(signstates.states(38.25, -85.76)), 'KY')
                finally:
                    signstates._polygons.cache_clear()
        client = set(package.client_files())
        scenery = 'levels/beamng_earth/art/shapes/beamngEarth/roadside/'
        for name in ('exit.materials.json', 'merge.materials.json', 'median.materials.json', 'sign_letters_o.data.dds',
                     'Roadgeek-LICENSE.txt'):
            self.assertIn(scenery + name, client)
        for name in ('exit.materials.json', 'merge.materials.json'):
            mats = json.loads((ROOT / 'mod/beamng_earth' / scenery / name).read_text())
            for mat in mats.values():
                for stage in mat.get('Stages', []):
                    for key, value in stage.items():
                        if isinstance(value, str) and value.endswith(('.png', '.dds')):
                            self.assertIn(value.lstrip('/'), client, (name, key))


class PackagedRadarSignsTest(unittest.TestCase):
    def test_sr3_faces_use_packaged_cookable_textures(self):
        mod = ROOT / 'mod/beamng_earth'
        client = set(package.client_files())
        scenery = 'levels/beamng_earth/art/shapes/beamngEarth/fr_radars'
        materials = json.loads((mod / scenery / 'main.materials.json').read_text())
        for sign in ('sr3a', 'sr3b'):
            with self.subTest(sign=sign):
                texture = materials[f'bne_fr_radar_{sign}']['Stages'][0]['baseColorMap'].lstrip('/')
                self.assertTrue(texture.endswith('.color.dds'))   # (a DDS the game takes as it is: no cooking)
                self.assertIn(texture, client)
                sys.path.insert(0, str(ROOT / 'tools'))
                import mod_textures_dds     # (a DDS made at install from its source: its texels)
                with mod_textures_dds.open_texture(mod / texture) as image:
                    self.assertIn(image.mode, ('RGB', 'RGBA'))
                    for side in image.size:
                        self.assertEqual(side & (side - 1), 0)


class RetroreflectiveSignMaterialsTest(unittest.TestCase):
    def test_road_sign_faces_use_opaque_retroreflectivity(self):
        shapes = ROOT / "mod/beamng_earth/levels/beamng_earth/art/shapes/beamngEarth"
        families = (
            ("regional_signs/main.materials.json",
             ("bne_fr_highway_blue", "bne_fr_highway_green", "bne_fr_highway_glyph_yellow",
              "bne_fr_sign_ink_glyph_white", "bne_fr_sign_ink_scenic_cream", "bne_fr_local_service_mauve"),
             ("bne_sign_metal", "bne_fr_sign_ink_glyph", "bne_fr_sign_ink_black")),
            ("roadside/exit.materials.json",
             ("bne_mile_green", "bne_exit_blue", "bne_guide_red", "bne_guide_letters", "bne_signs_vienna_w",
              "bne_se_signs", "bne_se_signs2", "bne_de_signs", "bne_de_zones", "bne_recreation_brown_opaque"),
             ("bne_exit_metal", "bne_guide_black", "bne_guide_letters_black", "bne_forest_timber")),
            ("roadside/merge.materials.json", ("bne_merge_yellow",), ("bne_merge_black",)),
            ("roadside/median.materials.json", ("bne_median_cable_reflector",), ("bne_median_cable_steel",)),
            ("de_autobahn/de_autobahn.materials.json",
             ("bne_de_letters_white", "bne_de_white", "bne_de_blue", "bne_de_green", "bne_de_yellow"),
             ("bne_de_letters_black", "bne_de_black")),
            ("europe_infrastructure/main.materials.json",
             ("bne_eui_blue", "bne_eui_reflect"), ("bne_eui_green", "bne_eui_steel")),
            ("fr_radars/main.materials.json",
             ("bne_fr_radar_sr3a", "bne_fr_radar_sr3b"), ("bne_fr_radar_zinc", "bne_fr_radar_glass")),
            ("fr_town_assets/main.materials.json",
             ("bne_fr_town_blue", "bne_fr_town_bus_white"), ("bne_fr_town_white", "bne_fr_town_steel")),
        )
        for path, reflective, matte in families:
            materials = json.loads((shapes / path).read_text())
            for name in reflective:
                with self.subTest(name=name):
                    material = materials[name]
                    stage = material["Stages"][0]
                    self.assertEqual(material["version"], 1.5)
                    self.assertFalse(material.get("translucent"))
                    self.assertFalse(stage.get("emissive") or stage.get("glow"))
                    self.assertGreater(stage["retroreflectivity"], 0)
                    self.assertLessEqual(stage["retroreflectivity"], 1)
                    if stage.get("opacityMap"):
                        self.assertTrue(material.get("alphaTest"))
            for name in matte:
                with self.subTest(name=name):
                    self.assertFalse(materials[name]["Stages"][0].get("retroreflectivity"))


class PackagedFrenchSafetySignsTest(unittest.TestCase):
    def test_builtin_models_and_install_time_dds_ship_with_the_client(self):
        client = set(package.client_files())
        release = set(package.collect())
        manifest = modtextures.manifest()
        mod = ROOT / 'mod/beamng_earth'
        scenery = 'levels/beamng_earth/art/shapes/beamngEarth/fr_motorway_safety/'
        materials_path = scenery + 'main.materials.json'
        self.assertIn(materials_path, client)
        self.assertIn(f'mod/beamng_earth/{materials_path}', release)
        materials = json.loads((mod / materials_path).read_text())
        collada = {'c': 'http://www.collada.org/2005/11/COLLADASchema'}
        for name in ('rain_speed_reminder', 'corridor_slow', 'corridor_move', 'corridor_change_lane'):
            with self.subTest(sign=name):
                model = scenery + f'bne_fr_motorway_safety_{name}.dae'
                self.assertIn(model, client)
                self.assertIn(f'mod/beamng_earth/{model}', release)
                dae = ET.parse(mod / model)
                ids = {mat.attrib['name'] for mat in dae.findall('c:library_materials/c:material', collada)}
                self.assertTrue(ids <= materials.keys())
                textures = [materials[key]['Stages'][0]['baseColorMap'] for key in ids
                            if 'baseColorMap' in materials[key]['Stages'][0]]
                (texture,) = textures
                self.assertTrue(texture.startswith('/' + scenery) and texture.endswith('.color.dds'))
                texture = texture.lstrip('/')
                self.assertIn(texture, client)
                self.assertEqual(manifest[texture]['format'], 'BC7_SRGB')
                self.assertIn('mod/texture_sources/' + manifest[texture]['source'], release)

    def test_player_release_excludes_the_retired_fixed_site_pack(self):
        retired = {'beamng-earth-french-road-signs.zip', 'bneFrenchRoadSigns.lua', 'reviewed_placements.json'}
        files = set(package.collect()) | set(package.client_files())
        self.assertFalse(retired & {path.rsplit('/', 1)[-1] for path in files})
        self.assertFalse(any('scripts/bne_french_road_signs/' in path for path in files))


if __name__ == "__main__":
    unittest.main()
