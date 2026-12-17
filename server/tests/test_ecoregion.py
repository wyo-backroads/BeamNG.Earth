"""ecoregion.py: RESOLVE's Ecoregions 2017 at a point; the shipped raster and names checked before they are used.
(PR #1545 by ambafatima; the vegetation rules' ECO_* lists by name come with the species rules, not here.)"""
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image, ImageFile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import vegetation as veg  # noqa: E402
import ecoregion as er  # noqa: E402


class EcoregionTest(unittest.TestCase):
    def name_at(self, lat, lon):
        return er.name(int(er.eco_many(np.array([lat]), np.array([lon]))[0]))

    def test_places(self):
        self.assertEqual(self.name_at(52.23, 21.0), "Central European mixed forests")
        self.assertEqual(self.name_at(66.5, 25.7), "Scandinavian and Russian taiga")
        self.assertEqual(self.name_at(-15.8, -47.9), "Cerrado")
        self.assertEqual(self.name_at(35.0, -116.0), "Mojave desert")
        self.assertEqual(self.name_at(0.0, -30.0), "", "the open sea")

    def test_coast_takes_the_nearest_land(self):
        self.assertNotEqual(self.name_at(43.296, 5.36), "", "Marseille's quay")

    def test_biomes(self):
        e = er.eco_many(np.array([52.23, 41.9, -3.1]), np.array([21.0, 12.5, -60.0]))
        self.assertEqual(er.biome_of(e).tolist(), [er.B_TEMP_BROAD, er.B_MEDITERRANEAN, er.B_TROP_MOIST])

    def test_realm_and_ids(self):
        (cerrado,) = er.ids("Cerrado")
        self.assertEqual(int(er.realm_of(np.array([cerrado]))[0]), er.R_NEOTROPIC)
        with self.assertRaises(KeyError):
            er.ids("No such ecoregion")


    def test_rule_lists_by_name(self):
        """The ECO_* lists hold the ecoregions their comments name (ECO_IDs are RESOLVE's; a rebuilt raster from
        another release would renumber them)."""
        for names, ids in zip(veg._SPECIES_ECOREGIONS, veg._species_ecoregion_ids(), strict=True):
            self.assertEqual(tuple(er.name(i) for i in ids), names)
        rs = species_rs_sets()           # (the species rules' own lists: native/earthfast/src/species.rs)
        self.assertEqual(set(rs["ECO_BROAD_SHARES"]), set(er.ids("Cantabrian mixed forests",
                                                                 "Northwest Iberian montane forests")))
        self.assertIn(er.ids("Iberian conifer forests")[0], rs["ECO_JUNIPER"])
        self.assertIn(er.ids("Mediterranean High Atlas juniper steppe")[0], rs["ECO_JUNIPER"])
        for e in rs["ECO_MED"]:
            self.assertEqual(er._meta[e][1], er.B_MEDITERRANEAN, er.name(e))
            self.assertIn(er._meta[e][2], ("Palearctic", "Neotropic", "Afrotropic"), er.name(e))
        self.assertEqual(set(rs["ECO_MED"]) - set(k for k, v in er._meta.items() if v[2] == "Palearctic"),
                         set(er.ids("Chilean Matorral", "Fynbos shrubland", "Renosterveld shrubland")))
        for e in rs["ECO_LAUREL"]:
            self.assertTrue("evergreen" in er.name(e) or "subtropical broadleaf" in er.name(e), er.name(e))
        self.assertEqual(set(rs["ECO_MARITIME_PINE"]), set(er.ids("Cantabrian mixed forests",
                                                                "Northwest Iberian montane forests")))


def species_rs_sets():
    """species.rs's `const ECO_*: [i64; n] = [...]` lists by name."""
    import re
    from pathlib import Path
    src = (Path(__file__).resolve().parents[2] / "native" / "earthfast" / "src" / "species.rs").read_text(encoding="utf-8")
    return {m.group(1): [int(v) for v in m.group(2).split(",") if v.strip()]
            for m in re.finditer(r"^const (ECO_\w+): \[i64; \d+\] = \[([^\]]*)\];", src, re.M)}


class HardeningTest(unittest.TestCase):
    """(Codex r1 P3 on #1545) the raster's size and mode checked on its header, before any pixel is decoded; a missing
    file or a malformed names file is an error, never a silent empty map. Each case loads its own files; the module's
    loaded state is put back afterwards."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        saved = (er._grid, er._biome, er._realm, er._meta)

        def restore():
            er._grid, er._biome, er._realm, er._meta = saved
        self.addCleanup(restore)
        er._grid = er._biome = er._realm = er._meta = None

    def png(self, a):
        p = os.path.join(self.tmp.name, "eco.png")
        Image.fromarray(a).save(p)
        return p

    def meta(self, obj):
        p = os.path.join(self.tmp.name, "eco.json")
        with open(p, "w", encoding="utf-8") as f:
            json.dump(obj, f)
        return p

    def test_wrong_size_refused_before_decode(self):
        p = self.png(np.zeros((36, 72), np.uint16))
        with mock.patch.object(er, "PATH", p), \
                mock.patch.object(ImageFile.ImageFile, "load", side_effect=AssertionError("decoded")):
            with self.assertRaisesRegex(ValueError, "7200"):
                er.eco_many(np.array([0.0]), np.array([0.0]))

    def test_wrong_mode_refused(self):
        p = self.png(np.zeros((3600, 7200), np.uint8))          # (8-bit grey "L", not the 16-bit IDs)
        with mock.patch.object(er, "PATH", p):
            with self.assertRaisesRegex(ValueError, "I;16"):
                er.eco_many(np.array([0.0]), np.array([0.0]))

    def test_missing_raster_is_an_error(self):
        with mock.patch.object(er, "PATH", os.path.join(self.tmp.name, "none.png")):
            with self.assertRaises(FileNotFoundError):
                er.eco_many(np.array([0.0]), np.array([0.0]))

    def test_malformed_names_refused(self):
        for bad in ([1, 2], {"x": ["a", 1, "Palearctic"]}, {"5": ["a", 1]}, {"5": [3, 1, "Palearctic"]},
                    {"5": ["a", "1", "Palearctic"]}, {"70000": ["a", 1, "Palearctic"]},
                    {"5": ["a", 99, "Palearctic"]}, {}):
            with self.subTest(bad=bad), mock.patch.object(er, "META_PATH", self.meta(bad)):
                er._grid = None
                with self.assertRaises(ValueError):
                    er.eco_many(np.array([0.0]), np.array([0.0]))

    def test_points_of_different_lengths_refused(self):
        with self.assertRaises(ValueError):
            er.eco_many(np.array([1.0, 2.0]), np.array([1.0]))


if __name__ == "__main__":
    unittest.main()
