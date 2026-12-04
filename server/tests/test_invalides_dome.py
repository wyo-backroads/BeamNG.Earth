"""The Invalides lantern stays on its mapped four slender supports through LOD transitions."""
import unittest

import numpy as np

import buildings as bld
from test_building_parts_rules import Feats, frame_and_lonlat


class InvalidesDomeTest(unittest.TestCase):
    def setUp(self):
        self.frame, ll = frame_and_lonlat(48.855024, 2.312644)
        self.buildings = Feats([bld.INVALIDES_DOME_ID], [ll(-20, -25, 40, 50)],
                               {"class": ["church"], "src_record": ["w112452790@23"]})
        stack = [
            (bld.INVALIDES_BASE, ll(-20, -25, 40, 50), 0., 28., "flat", None),
            ("w227662016", ll(-18, -15, 36, 30), 0., 34.2, "flat", None),
            ("w1462443411", ll(-16, -14, 32, 28), 34.2, 46.3, "flat", None),
            ("w1462443412", ll(-17, -15, 34, 30), 46.3, 48.1, "flat", None),
            ("w227662013", ll(-13.5, -13.5, 27, 27), 48.1, 72., "dome", 16.8),
            (bld.INVALIDES_PEDESTAL, ll(-4.5, -4.5, 9, 9), 0., 77.6, "flat", None),
            (bld.INVALIDES_LANTERN_ROOF, ll(-3.9, -3.9, 7.8, 7.8), 81.6, 85.6, "pyramidal", 4.),
            ("w227662030", ll(-.6, -.6, 1.2, 1.2), 84., 100., "onion", 12.),
        ]
        for ref, (x, y) in zip(sorted(bld.INVALIDES_COLUMNS), ((-4.,-.5), (3.,-.5), (-.5,-4.), (-.5,3.))):
            stack.append((ref, ll(x, y, 1., 1.), 78.2, 85.6, "pyramidal", 4.))
        self.parts = Feats([ref for ref, *_ in stack], [p[1] for p in stack], {
            "src_record": [p[0] + "@1" for p in stack], "building_id": [bld.INVALIDES_DOME_ID]*len(stack),
            "min_height": [p[2] for p in stack], "height": [p[3] for p in stack],
            "roof_shape": [p[4] for p in stack], "roof_height": [p[5] for p in stack],
        })

    def items(self, sky=False):
        # A slope gives each sibling a different local ground datum unless it is explicitly tied to the pedestal.
        ground = lambda la, lo: 42. + (lo - 2.312644)*16000.
        opts = {"parts_min_top": bld.SKY_PARTS_MIN_M, "min_size": (bld.SKY_SLENDER_H, bld.SKY_MIN_AREA_M2)} if sky else {}
        return bld.tile_buildings(self.frame, -80., -80., 80., 80., [self.buildings], ground,
                                  part_layers=[self.parts], structures=(None, []), **opts)

    def test_columns_and_both_dome_apices_in_every_render_tier(self):
        for tier in ("near", "lite", "pack", "skyline"):
            items = self.items(sky=tier == "skyline")
            if tier == "skyline":
                items = bld._sky_simplify(items, copy=True)
            crown = {it[0].fr_invalides_dome: it for it in items}
            self.assertEqual(set(crown), bld.INVALIDES_STACK)
            datum = crown[bld.INVALIDES_PEDESTAL][2]
            self.assertTrue(all(it[2] == datum for it in items))

            def verts(source):
                item = crown[source]
                if tier == "skyline":
                    return bld._sky_mesh([item])[0][0]
                if tier == "pack":
                    return bld.pack_meshes([item], "sky")[0][0]
                return bld.build([item], lite=tier == "lite")[0]

            for source in bld.INVALIDES_COLUMNS:
                z = verts(source)[:, 2] - datum
                self.assertLess(z.min(), 77.6)
                self.assertGreater(z.max(), 81.6)
                self.assertLess(z.max(), 86.)
            self.assertAlmostEqual(float(verts("w227662013")[:, 2].max()) - datum, 72., places=3)
            self.assertAlmostEqual(float(verts(bld.INVALIDES_LANTERN_ROOF)[:, 2].max()) - datum, 85.6, places=3)
            self.assertAlmostEqual(float(verts("w227662030")[:, 2].max()) - datum, 100., places=3)

    def test_other_buildings_still_filter_tiny_upper_parts(self):
        self.buildings.attrs["src_record"][0] = "w1@5"
        items = self.items()
        self.assertTrue(all(it[0].fr_invalides_dome is None for it in items))
        self.assertFalse(any(77. < (it[0].min_h or 0.) < 79. for it in items))
