"""French building textures survive mesh simplification and mixed-country tiles."""
from copy import copy
import json
from pathlib import Path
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
