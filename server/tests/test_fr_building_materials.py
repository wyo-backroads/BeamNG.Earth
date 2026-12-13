"""French building textures survive mesh simplification and mixed-country tiles."""
from copy import copy
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import buildings
import countrybounds
import frbuildingmaterials


MAP = Path(__file__).resolve().parents[2] / "mod" / "beamng_earth"
ART = MAP / "levels" / "beamng_earth" / "art" / "shapes" / "beamngEarth"
RING = np.array([[0., 0.], [20., 0.], [20., 14.], [0., 14.]])


def names(mesh):
    return {mesh[4][i] for i in mesh[3]}


class FrenchBuildingMaterialsTest(unittest.TestCase):
    def test_unqualified_roof_materials_do_not_resolve_to_windows(self):
        looks = buildings._Looks(.5)
        for name in buildings.ROOF_TINTS:
            with self.subTest(material=name):
                self.assertEqual(looks[name], looks[f'{name}|0'])
                self.assertEqual(buildings.MATERIALS[looks[name][0]], name)

    def test_mixed_tile_preserves_french_materials_and_source_uvs(self):
        attrs = {"class": "apartments", "height": 15., "num_floors": 5,
                 "roof_shape": "gabled", "roof_material": "roof_tiles", "facade_material": "brick"}
        fr = buildings.plan(RING.copy(), attrs, lat=49.88237, lon=1.12765, variety=False)
        elsewhere = buildings.plan(RING + [40., 0.], attrs, lat=49., lon=8.2, variety=False)
        self.assertTrue(fr.fr_materials)
        self.assertFalse(elsewhere.fr_materials)
        item, foreign = (fr, 0., 0.), (elsewhere, 0., 0.)
        for lite in (False, True):
            localized = buildings.build([item], lite=lite)
            unlocalized = copy(fr)
            unlocalized.fr_materials = False
            stock = buildings.build([(unlocalized, 0., 0.)], lite=lite)
            np.testing.assert_array_equal(localized[0], stock[0])
            np.testing.assert_array_equal(localized[1], stock[1])
            np.testing.assert_array_equal(localized[2], stock[2])
            self.assertIn("bne_fr_bld_facade", names(localized))
            self.assertEqual(names(localized), {frbuildingmaterials.replacement(mat) for mat in names(stock)})
            mixed = buildings.build([item, foreign, item], lite=lite)
            self.assertEqual(names(mixed), names(localized) | names(buildings.build([foreign], lite=lite)))
        for day, name in ((False, "sky"), (True, "skywin")):
            mesh, = buildings._sky_mesh([item, foreign], day=day)
            self.assertEqual(names(mesh), {f"bne_fr_bld_{name}", f"bne_bld_{name}", "bne_fr_bld_marble",
                                           buildings.MARBLE})

    def test_border_and_corsica_work_offline(self):
        with patch.object(countrybounds, "bundled", return_value=countrybounds.Absent()):
            for point in ((49.88237, 1.12765), (41.9192, 8.7386), (47.594, 7.577)):
                self.assertTrue(frbuildingmaterials.at(*point))
            for point in ((47.56, 7.59), (49., 8.2), (43.740, 7.425)):
                self.assertFalse(frbuildingmaterials.at(*point))

    def test_french_front_door_uses_the_regional_trim_and_timber(self):
        attrs = {"class": "apartments", "height": 9., "num_floors": 3, "seed_id": "fitted-door"}
        spec = buildings.plan(RING, attrs, lat=49.88237, lon=1.12765, variety=False)
        item = (spec, 0., 0.)
        rows = buildings.doors([item], [(np.array([[-10., -4.], [30., -4.]]), 2.)],
                              0., 0., infer_fences=False)
        self.assertEqual(spec.door, (0, 10.))
        self.assertFalse(any(row[0] == buildings.G_DOOR for row in rows))
        self.assertTrue({"bne_fr_house_wood", "bne_fr_house_trim"} <= names(buildings.build([item])))

    def test_shop_windows_keep_their_height_on_tall_ground_floors_at_both_lods(self):
        for floors, height in ((1, 3.5), (1, 8.), (3, 18.)):
            attrs = {'class': 'retail', 'height': height, 'num_floors': floors, 'roof_shape': 'hipped'}
            spec = buildings.plan(RING, attrs, lat=43.49252, lon=-1.48054, variety=False)
            spec.shop, spec.plain, spec.wall, spec.street = True, False, None, [0]
            spec.floors, spec.floor_h, spec.height = floors, height / floors, height
            for lite in (False, True):
                with self.subTest(floors=floors, height=height, lite=lite):
                    mesh = buildings.build([(spec, 5., 5.)], lite=lite, variety=False)
                    mat = mesh[4].index('bne_fr_bld_shop')
                    pane = mesh[0][mesh[2][mesh[3] == mat], 2]
                    self.assertGreater(len(pane), 0)
                    self.assertAlmostEqual(pane.max(), 5. + min(spec.floor_h, buildings.GROUND_FLOOR_SHOP_M))
                    if height > buildings.GROUND_FLOOR_SHOP_M:
                        self.assertIn('bne_fr_bld_stucco', names(mesh))
            spec.min_h = 3.
            self.assertNotIn('bne_fr_bld_shop', names(buildings.build([(spec, 5., 5.)], variety=False)))

    def test_fitted_retail_front_retains_glazing_and_uses_each_upper_storey(self):
        attrs = {'class': 'retail', 'height': 9.6, 'num_floors': 3, 'roof_shape': 'flat'}
        with (patch.object(countrybounds, 'bundled', return_value=SimpleNamespace(at=lambda *_: 'FR')),
              patch.object(buildings.francehouses, 'ON', True)):
            spec = buildings.plan(RING, attrs, lat=43.49252, lon=-1.48054)
        self.assertIsNotNone(spec.fr_commercial)
        spec.street = (0,)
        p, uv, t, slots, materials, _ = buildings.build([(spec, 2., 2.)])
        glass = p[t[slots == materials.index('bne_fr_house_glass')], 2]
        self.assertGreater(len(glass), 0)
        self.assertLess(glass.max(), 2. + spec.floor_h)
        facade = t[slots == materials.index('bne_fr_bld_facade')]
        v = uv[facade, 1]
        upper = facade[np.isclose(v.min(axis=1), buildings.WIN_UV[2]) &
                       np.isclose(v.max(axis=1), buildings.WIN_UV[3])]
        sill = min(buildings.WIN_SILL, .26 * spec.floor_h)
        starts = np.unique(np.round(p[upper, 2].min(axis=1), 4))
        np.testing.assert_allclose(starts, [round(2. + i * spec.floor_h + sill, 4) for i in (1, 2)])
        self.assertLessEqual(p[upper, 2].max(), 2. + spec.height - .29)

    def test_tall_surveyed_hipped_shop_has_upper_windows_in_both_meshes(self):
        shop = {"class": "commercial", "height": 13.7, "num_floors": 1, "roof_shape": "hipped",
                "roof_height": 5.2, "height_src": "ign_bdtopo"}
        for attrs, floors in ((dict(shop, _bdtopo_floors=True), 2),
                              (shop, 1),
                              (dict(shop, _bdtopo_floors=True, height=10.), 1),
                              (dict(shop, _bdtopo_floors=True, roof_shape="flat", roof_height=None), 1)):
            with self.subTest(attrs=attrs):
                spec = buildings.plan(RING, attrs, lat=43.49252, lon=-1.48054, variety=False)
                self.assertEqual(spec.floors, floors)
                if floors == 1:
                    continue
                self.assertAlmostEqual(spec.height, 8.5)
                spec.street = (0,)
                for lite in (False, True):
                    p, uv, t, slots, materials, _ = buildings.build([(spec, 2., 2.)], lite=lite)
                    shop_faces = t[slots == materials.index("bne_fr_bld_shop")]
                    self.assertAlmostEqual(p[shop_faces, 2].max(), 2. + buildings.GROUND_FLOOR_SHOP_M)
                    facade = t[slots == materials.index("bne_fr_bld_facade")]
                    window_faces = facade[(p[facade, 1] == 0.).all(axis=1)
                                          & (p[facade, 2].min(axis=1) >= 2. + spec.floor_h)
                                          & (np.ptp(uv[facade, 1], axis=1) > .10)]
                    self.assertGreater(len(window_faces), 0)
                    self.assertAlmostEqual(p[window_faces, 2].max(), 2. + spec.height)

    def test_large_store_upper_windows_survive_lite_and_far_pack_without_changing_storefront(self):
        ring = RING * [3.5, 2.]
        for floors in (1, 2):
            with self.subTest(floors=floors):
                spec = buildings.plan(ring, {'class': 'retail', 'height': 7.8, 'num_floors': floors,
                                             'roof_shape': 'flat'}, lat=43.49252, lon=-1.48054, variety=False)
                self.assertFalse(spec.windows)
                spec.front = 0
                item = (spec, 5., 5.)
                stock = copy(spec)
                stock.fr_materials = False
                stock_mesh = buildings.build([(stock, 5., 5.)], lite=True)
                lite = buildings.build([item], lite=True)
                self.assertEqual('bne_fr_bld_facade' in names(lite), floors > 1)
                for mesh, name in ((stock_mesh, buildings.SHOP), (lite, 'bne_fr_bld_shop')):
                    p, uv, t, slots, materials, _ = mesh
                    shop_faces = t[slots == materials.index(name)]
                    self.assertGreater(len(shop_faces), 0)
                    if name == buildings.SHOP:
                        expected = (p[shop_faces], uv[shop_faces])
                    else:
                        np.testing.assert_array_equal(p[shop_faces], expected[0])
                        np.testing.assert_array_equal(uv[shop_faces], expected[1])
                if floors > 1:
                    (pack,) = buildings.pack_meshes([item], style='sky')
                    self.assertIn('bne_fr_bld_facade', names(pack))

    def test_each_procedural_replacement_material_has_local_maps(self):
        materials = {}
        for folder in ("fr_buildings_facades", "fr_buildings_surfaces"):
            materials.update(json.loads((ART / folder / "main.materials.json").read_text()))
        required = {name for name in buildings.MATERIALS if name.startswith("bne_fr_bld_")}
        self.assertEqual(required, set(materials))
        for name, definition in materials.items():
            with self.subTest(name=name):
                self.assertEqual(definition["mapTo"], name)
                paths = [value for stage in definition["Stages"] for key, value in stage.items()
                         if key.endswith("Map") and value]
                self.assertTrue(paths)
                for path in paths:
                    self.assertTrue(path.startswith("/levels/beamng_earth/art/"))
                    data = (MAP / path.lstrip("/")).read_bytes()
                    self.assertTrue(data.startswith(b"DDS "))


if __name__ == "__main__":
    unittest.main()
