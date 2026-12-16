"""French house geography, conservative classification, real meshes, LOD and assets."""
import os
os.environ.setdefault("BNE_REGIONAL_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "regional"))  # (PR #505's data: the tests' slice)
import copy
from collections import Counter
import json
import math
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
import unittest.mock
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "server"), str(ROOT / "tools"), str(Path(__file__).parent)]
import buildings as b
import cdae
import francehouse_mesh as fm
import francehouses as fr
import geodesy
import house_regions
import mapgeom
import roads
import build_french_houses as assets
import mod_textures_dds
from test_buildings import front_face_hit
import test_regional_geotiles as regional_geo
import blockworker as bw


def rect(x=0., y=0., w=12., d=9.):
    return np.array([[x, y], [x + w, y], [x + w, y + d], [x, y + d]], float)


def features(frame, layer, records):
    coords, off = [], [0]
    columns = set().union(*(r[2] for r in records))
    for _, xy, _ in records:
        xy = np.asarray(xy)
        if not np.array_equal(xy[0], xy[-1]):
            xy = np.vstack([xy, xy[0]])
        lat, lon, _ = frame.enu_to_geodetic(xy[:, 0], xy[:, 1], 0.)
        coords.extend(zip(lon, lat));off.append(len(coords))
    n = len(records)
    return mapgeom.Features(layer, np.array([r[0] for r in records]), np.full(n, 3, np.uint8),
                           np.arange(n + 1), np.arange(n + 1), np.array(off), np.array(coords),
                           attrs={k: np.array([r[2].get(k, np.nan if k in {"height", "num_floors"} else "") for r in records]) for k in columns})


class HouseTest(unittest.TestCase):
    def setUp(self):
        for mock in (patch.object(fr, "ON", True), patch.object(fr, "INFER", True)):
            mock.start();self.addCleanup(mock.stop)

    def plan(self, **attrs):
        return b.plan(rect(), {"class": "house", "num_floors": 2, "seed_id": "h-1", **attrs}, lat=48.77, lon=7.85)

    def test_regional_selection_uses_actual_polygons_and_altitude(self):
        cases = [(48.77, 7.85, 150, "alsace"), (47.75, 7.34, 230, "alsace"),
                 (49.00, 7.52, 220, "east"), (47.64, 6.86, 350, "east"),
                 (48.11, -1.68, 30, "brittany"), (50.63, 3.06, 30, "north"),
                 (43.48, -1.55, 30, "basque"), (43.30, -.37, 200, "pyrenees"),
                 (43.66, -1.43, 10, "southwest"), (43.60, 1.44, 140, "toulouse"),
                 (45.92, 6.87, 1030, "alpine"), (45.90, 6.13, 450, "east"),
                 (48.85, 2.35, 40, "paris_basin"), (43.61, 3.88, 60, "mediterranean")]
        for lat, lon, alt, expected in cases:
            with self.subTest(expected=expected, location=(lat, lon)):
                self.assertEqual(house_regions.profile(lat, lon, alt), expected)
        for lat, lon in ((49., 8.2), (47.56, 7.59), (43.32, -1.98), (45., -73.), (float("nan"), 3.)):
            self.assertIsNone(house_regions.profile(lat, lon, 1000.))

    def test_alsace_has_more_timber_houses_and_varied_colours(self):
        specs = [self.plan(seed_id=str(i)) for i in range(500)]
        counts = Counter(s.fr_house["family"] for s in specs)
        self.assertTrue(150 < counts["render"] < 250, counts)
        self.assertTrue(150 < counts["timber"] < 250, counts)
        self.assertTrue(50 < counts["halfhip"] < 170, counts)
        self.assertGreater(len({s.facade for s in specs}), 8)
        self.assertTrue(any(s.fr_house["roller"] for s in specs))
        self.assertTrue(any(s.roof == "half-hipped" for s in specs))

    def test_alsace_rosy_facades_are_rare_but_mapped_pink_is_kept(self):
        colours = [tuple(b.LOOKS[self.plan(seed_id=str(i)).facade][1]) for i in range(2000)]
        rosy = sum(c in fr.ALSACE_ROSY for c in colours)
        self.assertGreater(rosy, 10)
        self.assertLess(rosy, 80, "Rosy facades must stay below 4% of this sample")
        self.assertGreater(sum(c in fr.NEUTRALS for c in colours), 1000)
        mapped = self.plan(facade_color="#f7d4d9")
        np.testing.assert_allclose(b.LOOKS[mapped.facade][1], np.array([247, 212, 217]) / 255.)

    def test_known_nonhouses_retain_base_models_with_optional_near_details(self):
        kinds = {"apartments", "office", "retail", "commercial", "school", "civic", "hotel",
                 "warehouse", "industrial", "garage", "garages", "shed", "farm", "barn", "roof"}
        for kind in sorted(kinds):
            with self.subTest(kind=kind):
                attrs = {"class": kind, "height": 8., "num_floors": 2, "seed_id": "same", "_fr_residential": True}
                with patch.object(fr, "ON", False):
                    old = b.plan(rect(), attrs, lat=48.77, lon=7.85)
                new = b.plan(rect(), attrs, lat=48.77, lon=7.85)
                self.assertIsNone(new.fr_house)
                for field in b.Spec.__slots__:
                    if field in ('fr_detail', 'fr_office', 'fr_apartment', 'fr_apartment_front', 'fr_commercial'):
                        continue
                    a, c = getattr(old, field), getattr(new, field)
                    if isinstance(a, np.ndarray):
                        np.testing.assert_array_equal(a, c)
                    else:
                        self.assertEqual(a, c, field)
                item = (new, 0, 0)
                original = (old, 0, 0)
                for a, c in zip(b.build([original], lite=True), b.build([item], lite=True)):
                    np.testing.assert_array_equal(a, c)
                for a, c in zip(b.collision_mesh([original]), b.collision_mesh([item])):
                    np.testing.assert_array_equal(a, c)
                new.fr_detail = None
                for a, c in zip(b.build([original]), b.build([item], variety=False)):
                    np.testing.assert_array_equal(a, c)

    def test_small_french_industrial_yard_outlines_do_not_get_office_windows(self):
        # Calais cadastral yard strip and an untyped footprint at the Rue des Sétives roundabout.
        cases = ((50.95265, 1.91592, 15.9, 5.0, "051875d9-14cc-4dce-ad3a-d84d36f28f9b", 1, False),
                 (45.56675, 5.42536, 7.6, 5.0, "fd0f85ce-987b-4698-8e62-65400427f603", 0, True))
        for lat, lon, width, depth, ident, neighbours, dense in cases:
            with self.subTest(location=(lat, lon)):
                ring = rect(w=width, d=depth)
                attrs = {"class": "", "_land": "industrial", "seed_id": ident, "height": np.nan, "num_floors": np.nan}
                spec = b.plan(ring, attrs, neighbours=neighbours, lat=lat, lon=lon, dense=dense)
                self.assertEqual(spec.floors, 1)
                self.assertLess(spec.height, 5.)
                self.assertTrue(spec.plain)
                self.assertFalse(spec.windows or spec.shop)
                self.assertIsNone(spec.fr_office)
                np.testing.assert_array_equal(b.drawn_ring(spec), ring)
                for lite in (False, True):
                    _, _, _, slots, mats, _ = b.build([(spec, 0., 0.)], lite=lite)
                    self.assertIn("bne_fr_bld_concrete", {mats[i] for i in slots})

    def test_yard_context_preserves_mapped_heights_floors_and_offices(self):
        ring, lat, lon = rect(w=16., d=8.), 50.95278, 1.91576
        context = {"_land": "industrial", "height": 14.8, "roof_shape": "flat"}
        utility = b.plan(ring, dict(context, facade_material="concrete"), lat=lat, lon=lon, dense=True)
        self.assertEqual((utility.height, utility.floors), (14.8, 1))
        self.assertTrue(utility.plain)
        self.assertTrue(utility.facade.startswith(b.CONCRETE))
        mapped = b.plan(ring, dict(context, num_floors=3), lat=lat, lon=lon, dense=True)
        self.assertEqual((mapped.height, mapped.floors, mapped.windows), (14.8, 3, True))
        for cls, subtype in (("office", "commercial"), ("commercial", "office")):
            attrs = {"class": cls, "subtype": subtype, "height": 7.8, "num_floors": 2, "roof_shape": "flat"}
            standard = b.plan(ring, attrs, lat=lat, lon=lon)
            on_campus = b.plan(ring, dict(attrs, _land="industrial"), lat=lat, lon=lon)
            self.assertEqual(on_campus.cls, standard.cls)
            self.assertEqual((on_campus.height, on_campus.floors, on_campus.facade, on_campus.fr_office),
                             (standard.height, standard.floors, standard.facade, standard.fr_office))
            self.assertTrue(on_campus.windows)

    def test_building_editions_use_mapped_use_and_stay_out_of_collision(self):
        choices = (
            ({'class': 'office', '_osm_year': 1934, 'facade_material': 'brick', 'roof_material': 'zinc'}, 'fr_office', 'O12'),
            ({'class': 'apartments', '_osm_year': 1978}, 'fr_apartment', 'A7'),
            ({'class': 'warehouse', 'name': 'Dépôt frigorifique', 'height': 7., 'num_floors': 1}, 'fr_commercial', 5),
        )
        for values, slot, expected in choices:
            with self.subTest(use=values['class']):
                attrs = {'height': 16., 'num_floors': 5, 'roof_shape': 'flat', **values}
                ring = rect(w=29., d=15.)
                current = b.plan(ring, attrs, lat=48.86, lon=2.35)
                abroad = b.plan(ring, attrs, lat=49., lon=8.2)
                fit = getattr(current, slot)
                self.assertEqual(getattr(fit, 'style', getattr(fit, 'number', fit)), expected)
                self.assertIsNone(getattr(abroad, slot))
                current.street = (0,)
                item = (current, 0., 0.)
                old_near = b.build([item], variety=False)
                new_near = b.build([item])
                self.assertFalse(np.array_equal(old_near[0], new_near[0]))
                old_lite = b.build([item], lite=True, variety=False)
                part, = b.build_parts([item], with_lod=True)
                for a, c in zip(old_lite, part[6]):
                    np.testing.assert_array_equal(a, c)
                shallow = copy.copy(current)
                setattr(shallow, slot, None)
                for a, c in zip(b.collision_mesh([item]), b.collision_mesh([(shallow, 0., 0.)])):
                    np.testing.assert_array_equal(a, c)

    def test_french_building_detail_failure_keeps_the_base_building(self):
        import frcommercial_offices
        import roadrecovery

        spec = b.plan(rect(w=26., d=16.), {'class': 'office', 'height': 16., 'num_floors': 5,
                                           'roof_shape': 'flat', '_osm_year': 1932}, lat=48.86, lon=2.35)
        self.assertIsNotNone(spec.fr_office)
        item = (spec, 0., 0.)
        expected = b.build([item], variety=False)
        with patch.object(frcommercial_offices, 'draw_walls', side_effect=ValueError('bad trim')), \
                roadrecovery.scope('sample') as omitted, self.assertLogs('earthd.roads', level='WARNING'):
            part, = b.build_parts([item])
        self.assertEqual(omitted, ['French building variety'])
        for a, c in zip(expected, part):
            np.testing.assert_array_equal(a, c)

    def test_mapped_church_uses_its_regional_church_model(self):
        attrs = {"class": "church", "height": 8., "num_floors": 2, "seed_id": "same", "_fr_residential": True}
        with patch.object(fr, "ON", False):
            old = b.plan(rect(), attrs, lat=48.77, lon=7.85)
        new = b.plan(rect(), attrs, lat=48.77, lon=7.85)
        self.assertIsNone(old.fr_church)
        self.assertIsNone(new.fr_house)
        self.assertEqual(new.fr_church, "alsace")
        np.testing.assert_array_equal(new.ring, old.ring)
        old_mesh, new_mesh = (b.build([(spec, 0., 0.)]) for spec in (old, new))
        self.assertGreater(len(new_mesh[2]), len(old_mesh[2]))

    def test_unknown_requires_residential_land_and_small_house_geometry(self):
        self.assertIsNone(self.plan(**{"class": "", "_fr_residential": False}).fr_house)
        self.assertTrue(self.plan(**{"class": "", "_fr_residential": True}).fr_house["inferred"])
        with patch.object(fr, "INFER", False):
            self.assertIsNone(self.plan(**{"class": "", "_fr_residential": True}).fr_house)
            self.assertIsNotNone(self.plan().fr_house)
        for attrs in ({"num_floors": 3}, {"height": 12.}, {"name": "École primaire"}, {"_fr_part": True},
                      {"roof_shape": "flat"}, {"height": .2}):
            self.assertIsNone(self.plan(**{"class": "", "_fr_residential": True, **attrs}).fr_house)
        s = b.plan(rect(w=30, d=20), {"class": "", "_fr_residential": True}, lat=48.77, lon=7.85)
        self.assertIsNone(s.fr_house)

    def test_residential_and_school_fragments_survive_cell_order(self):
        frame = geodesy.EnuFrame(48.77, 7.85)
        halves = []
        for x in (-40., 0.):
            cell = features(frame, "land_use", [
                ("homes", rect(x, -20., 40., 40.), {"class": "residential"}),
                ("school", rect(x, -5., 40., 10.), {"class": "school"}),
                ("whole", rect(65., 10., 15., 15.), {"class": "residential"})])
            cell.clipped = np.array([True, True, False])
            halves.append(cell)
        lat, lon, _ = frame.enu_to_geodetic(np.array([-20., 20., -20., 20., 70.]),
                                            np.array([10., 10., 0., 0., 15.]), 0.)
        for layers in (halves, halves[::-1]):
            land = fr.ResidentialLand(layers)
            self.assertEqual(len(land.areas), 5)
            np.testing.assert_equal(land.at_many(lat, lon), [True, True, False, False, True])

    def test_residential_land_institutional_overlap_excludes_guess(self):
        frame = geodesy.EnuFrame(48.77, 7.85)
        f = features(frame, "land_use", [("res", rect(-100, -100, 200, 200), {"class": "residential"}),
                                         ("school", rect(-10, -10, 20, 20), {"class": "school"})])
        land = fr.ResidentialLand([f])
        lat, lon, _ = frame.enu_to_geodetic(50., 0., 0.)
        self.assertTrue(land.at(float(lat), float(lon)))
        self.assertFalse(land.at(48.77, 7.85))
        self.assertFalse(land.at(48., 7.))

    def test_mapped_height_roof_material_and_colour_win(self):
        s = self.plan(height=9., roof_height=2., roof_shape="gabled", roof_material="slate",
                      facade_material="brick", facade_color="#c0b0a0", roof_color="#203040")
        self.assertEqual(s.roof, "gabled")
        self.assertEqual(s.fr_house["family"], "brick")
        self.assertAlmostEqual(s.height + 4.5 * math.tan(math.radians(s.pitch)), 9.)
        self.assertTrue(s.roof_mat.startswith("bne_fr_house_slate|c_0.125_0.188_0.251"))
        np.testing.assert_allclose(b.LOOKS[s.facade][1], np.array([192, 176, 160]) / 255.)

    def test_unsupported_mansards_and_building_parts_keep_upstream(self):
        for attrs in ({"roof_shape": "mansard"}, {"building_height": 12.}, {"min_height": 3.},
                      {"facade_material": "glass"}):
            self.assertIsNone(self.plan(**attrs).fr_house)

    def test_other_country_houses_and_off_keep_original(self):
        for lat, lon in ((49., 8.2), (39.2, -76.6), (47.56, 7.59)):
            self.assertIsNone(b.plan(rect(), {"class": "house"}, lat=lat, lon=lon).fr_house)
        with patch.object(fr, "ON", False):
            self.assertIsNone(self.plan().fr_house)

    def test_all_families_export_real_opaque_geometry_and_reduced_lods(self):
        found = {}
        for region, lat, lon, alt in (("alsace", 48.77, 7.85, 150), ("brittany", 48.39, -4.49, 30),
                                      ("north", 50.63, 3.06, 30), ("paris_basin", 48.84, 2.10, 100),
                                      ("basque", 43.48, -1.55, 30), ("alpine", 45.92, 6.87, 1030),
                                      ("loire", 47.39, .69, 50), ("pyrenees", 43.30, -.37, 200)):
            for i in range(40):
                s = b.plan(rect(), {"class": "house", "num_floors": 2, "seed_id": str(i), "_fr_altitude": alt}, lat=lat, lon=lon)
                found.setdefault(s.fr_house["family"], s)
        found["wood"] = self.plan(facade_material="wood")
        self.assertGreaterEqual(len(found), 10)
        for family, spec in found.items():
            with self.subTest(family=family):
                high = b.build([(spec, -1., 0.)]); low = b.build([(spec, -1., 0.)], lite=True)
                self.assertGreater(len(high[2]), len(low[2]) * 2)
                self.assertTrue(np.isfinite(high[0]).all())
                cross = np.cross(high[0][high[2][:, 1]] - high[0][high[2][:, 0]], high[0][high[2][:, 2]] - high[0][high[2][:, 0]])
                self.assertTrue((np.linalg.norm(cross, axis=1) > 1e-9).all())
                self.assertLess(high[3].max(), len(high[4]))
                self.assertGreater(high[0][:, 2].max(), spec.height)

    @unittest.mock.patch("shells.ON", False)
    def test_square_hipped_roof_and_collision_winding(self):
        for shape in ("gabled", "hipped", "half-hipped", "flat"):
            s = b.plan(rect(w=10, d=10), {"class": "house", "num_floors": 2, "roof_shape": shape}, lat=48.77, lon=7.85)
            out = b.collision_mesh([(s, 0., 0.)])
            p, t = out[0], out[2]
            normal = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
            self.assertTrue((np.linalg.norm(normal, axis=1) > 1e-9).all())
            vertical = np.abs(normal[:, 2]) < 1e-9
            centre = p[t].mean(axis=1)[:, :2] - [5., 5.]
            self.assertTrue((np.sum(normal[vertical, :2] * centre[vertical], axis=1) >= -1e-8).all())
            foundation = np.isclose(p[t, 2], -b.FOUNDATION_M).all(1)
            self.assertTrue((normal[~(vertical | foundation), 2] > 0).all())
            self.assertTrue((normal[foundation, 2] < 0).all())
            self.assertAlmostEqual(float(normal[foundation, 2].sum()), -200.)

    @unittest.mock.patch("shells.ON", False)
    def test_opaque_foundation_at_near_and_lite_detail(self):
        spec = self.plan(roof_shape="gabled")
        self.assertIsNotNone(spec.fr_house)
        for lite, skirt in ((False, b.SKIRT_M), (True, b.SKIRT_LITE_M)):
            points, _, tris, *_ = b.build([(spec, 82., 85.)], lite=lite)
            faces = points[tris]
            base = faces[np.isclose(faces[:, :, 2], 82. - skirt).all(1)]
            signed_area = np.cross(base[:, 1] - base[:, 0], base[:, 2] - base[:, 0])[:, 2] / 2.
            self.assertTrue(np.all(signed_area < 0.))
            self.assertAlmostEqual(float(-signed_area.sum()), 12. * 9.)

    @unittest.mock.patch("shells.ON", False)
    def test_pitched_house_eaves_are_visible_looking_up(self):
        for form in ("gabled", "hipped", "half-hipped"):
            spec = self.plan(roof_shape=form)
            c, u, _, hw = fm.model_box(b.drawn_ring(spec))
            outside = c + np.array([-u[1], u[0]]) * (hw + spec.fr_house["eave"] * .5)
            eave = spec.height
            for lite in (False, True):
                with self.subTest(form=form, lite=lite):
                    mesh = b.build([(spec, 0., 0.)], lite=lite)
                    ray = np.array([0., 0., 1.])
                    hit = front_face_hit(mesh, [*outside, eave - 2.], ray)
                    self.assertGreater(hit, 1.)
                    self.assertLess(hit, 2.)

    def test_hip_roof_uvs_cover_both_directions(self):
        for width, depth in ((12., 9.), (10., 10.)):
            for form in ("gabled", "hipped", "half-hipped"):
                with self.subTest(width=width, depth=depth, form=form):
                    spec = b.plan(rect(w=width, d=depth), {"class": "house", "num_floors": 2},
                                  lat=48.77, lon=7.85)
                    self.assertIsNotNone(spec.fr_house)
                    spec.roof = form
                    looks = b._Looks(spec.seed)
                    mesh = b.Mesh()
                    fm.roof(mesh, spec, 7.5, looks)
                    P, UV, T, M, _ = mesh.arrays()
                    roof = T[M == looks[spec.roof_mat][0]]
                    edge = P[roof[:, 1:]] - P[roof[:, :1]]
                    uv_edge = UV[roof[:, 1:]] - UV[roof[:, :1]]
                    area = np.linalg.norm(np.cross(edge[:, 0], edge[:, 1]), axis=1)
                    uv_area = abs(uv_edge[:, 0, 0]*uv_edge[:, 1, 1] - uv_edge[:, 0, 1]*uv_edge[:, 1, 0])
                    # Each facet maps both directions at the same world texel scale.
                    np.testing.assert_allclose(uv_area, area / 2.4**2, rtol=1e-6)

    def test_alsace_half_hip_chimney_meets_every_roof_corner(self):
        for width, depth, angle in ((12., 9., 0.), (14., 11., 32.), (16., 6., -43.), (8., 5., 17.)):
            with self.subTest(width=width, depth=depth, angle=angle):
                cos, sin = math.cos(math.radians(angle)), math.sin(math.radians(angle))
                ring = (rect(w=width, d=depth) - [width / 2, depth / 2]) @ [[cos, sin], [-sin, cos]]
                for seed in range(64):
                    spec = b.plan(ring, {"class": "house", "height": 8.8, "num_floors": 2,
                                         "_osm_year": 1892, "seed_id": f"half-hip-chimney-{seed}"},
                                  lat=48.77, lon=7.85)
                    if spec.roof == "half-hipped" and spec.fr_house["chimney"]:
                        break
                else:
                    self.fail("Expected an Alsace half-hip house with a chimney")

                P, _, T, M, _, C = b.build([(spec, -1.1, 2.8)])
                roof_mat, _ = b._Looks(spec.seed)[spec.roof_mat]
                brick, tint = b._Looks(spec.seed)[b.custom_look("bne_fr_house_brick", (.65, .42, .33))]
                roof = P[T[M == roof_mat]]
                stack = P[np.unique(T[(M == brick) & np.all(C[T] == tint, axis=(1, 2))])]
                corners = np.unique(stack[:, :2], axis=0)
                self.assertEqual(len(corners), 4)
                roof_z = []
                for xy in corners:
                    heights = []
                    for a, p, q in roof:
                        frame = np.column_stack((p[:2] - a[:2], q[:2] - a[:2]))
                        if abs(np.linalg.det(frame)) < 1e-10:
                            continue
                        s, t = np.linalg.solve(frame, xy - a[:2])
                        if min(s, t) >= -1e-8 and s + t <= 1. + 1e-8:
                            heights.append(a[2] + s * (p[2] - a[2]) + t * (q[2] - a[2]))
                    self.assertTrue(heights, "Chimney corner must lie over a rendered roof facet")
                    roof_z.append(max(heights))
                self.assertAlmostEqual(stack[:, 2].min(), min(roof_z) - .075, places=5)
                self.assertAlmostEqual(stack[:, 2].max(), max(roof_z) + .95, places=5)

    def test_no_flicker_in_window_states_when_ground_or_anchor_moves(self):
        s = self.plan(seed_id="0")
        a = b.build([(s, 0., 0.)])
        shifted = copy.deepcopy(s)
        shifted.ring += [1000., 2000.]
        c = b.build([(shifted, 327., 327.)])
        np.testing.assert_allclose(a[0] + [1000., 2000., 327.], c[0], atol=1e-6)
        np.testing.assert_array_equal(a[2], c[2])
        np.testing.assert_array_equal(a[3], c[3])
        np.testing.assert_array_equal(a[5], c[5])

    def test_lit_windows_each_one_cell_of_one_material(self):
        """Each lit window one cell of the lit glass's map (its own level and hour to go dark, GLASS_LIT), one lit
        material (S-moreo's PR #916 had three)."""
        lit, cells = None, set()
        for i in range(12):
            P, UV, T, M, mats, C = b.build([(self.plan(seed_id=str(i)), 0., 0.)])
            names = {mats[k] for k in set(M.tolist())}
            self.assertFalse({n for n in names if n.startswith("bne_fr_house_glass_lit_")}, names)
            if "bne_fr_house_glass_lit" not in names:
                continue
            lit = mats.index("bne_fr_house_glass_lit")
            for tri in T[M == lit]:
                uv = UV[tri]
                self.assertTrue(np.allclose(uv, uv[0]), uv)            # (a point: the cell's own level)
                k = uv[0, 0] * fm.LIT_GLASS_CELLS - .5
                self.assertAlmostEqual(k, round(k), 6)
                cells.add(round(k))
        self.assertIsNotNone(lit)
        self.assertGreater(len(cells), 2, cells)
        self.assertEqual(len(assets.GLASS_LIT), fm.LIT_GLASS_CELLS)

    def test_pickled_looks_keep_their_colours_without_process_dictionary(self):
        s = pickle.loads(pickle.dumps(self.plan()))
        expected = b.build([(s, 0., 0.)])[5]
        dynamic = {k: v for k, v in b.LOOKS.items() if k.startswith("bne_fr_house_")}
        for k in dynamic:
            del b.LOOKS[k]
        try:
            np.testing.assert_array_equal(b.build([(s, 0., 0.)])[5], expected)
        finally:
            b.LOOKS.update(dynamic)

    def test_dense_house_tile_keeps_all_buildings_within_native_mesh_slots(self):
        items = [(self.plan(seed_id=str(i)), 0., 0.) for i in range(150)]
        for i, (spec, _, _) in enumerate(items):
            spec.ring += [i * 20., 0.]
        apartment = b.plan(rect(x=4000), {"class": "apartments", "height": 30., "seed_id": "apartment"}, lat=48.77, lon=7.85)
        items.append((apartment, 0., 0.))
        parts = b.build_parts(items, with_lod=True)
        self.assertLessEqual(len(parts), roads.BLD_PARTS_MAX)
        self.assertTrue(all(len(p[0]) <= b.MAX_MESH_VERTS for p in parts))
        points = np.concatenate([p[0] for p in parts])
        for i in range(150):
            self.assertTrue(np.any((np.abs(points[:, 0] - i * 20.) < .01) & (points[:, 2] > 1.)))
        self.assertTrue(np.any(points[:, 0] >= 4000.))

    def test_native_cdae_contains_model_and_coarse_lod(self):
        parts = b.build_parts([(self.plan(), 0., 0.)], with_lod=True)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "house.cdae"
            b.write(str(path), parts[0])
            shape = cdae.read(path)
            self.assertGreaterEqual(len(shape["meshes"]), 2)
            self.assertTrue(any(m["name"].startswith("bne_fr_house_") for m in shape["materials"]))

    def test_actual_house_location_is_used_instead_of_tile_centre(self):
        frame = geodesy.EnuFrame(48.96, 7.62)
        records = []
        for name, lat, lon in (("lorraine", 49.00, 7.52), ("alsace", 48.96, 7.64)):
            x, y, _ = frame.geodetic_to_enu(lat, lon, 0.)
            records.append((name, rect(float(x), float(y)), {"class": "house", "num_floors": 2}))
        f = features(frame, "buildings", records)
        # (structures: no power plant chimneys; the real index has mapped ones in this 40 km box)
        items = b.tile_buildings(frame, -20000., -20000., 20000., 20000., [f], lambda la, lo: np.full(np.shape(la), 200.),
                                 structures=({}, []))
        self.assertEqual({s.fr_house["region"] for s, _, _ in items}, {"east", "alsace"})

    def test_original_textures_and_material_registration_are_reproducible(self):
        with tempfile.TemporaryDirectory() as td:
            assets.build(td)
            # (the tool draws PNGs and names them; the mod ships them as DDS, tools/mod_textures_dds.py)
            names = {p.name for p in Path(td).iterdir()}
            self.assertEqual(mod_textures_dds.shipped_names(assets.OUT), {mod_textures_dds.shipped(n) for n in names})
            for name in names:
                with self.subTest(asset=name):
                    if name.endswith(".png"):
                        self.assertGreater(mod_textures_dds.texture_psnr(Path(td) / name,
                                                                         assets.OUT / mod_textures_dds.shipped(name)), 40.0)
                    else:
                        self.assertEqual(json.loads((assets.OUT / name).read_text()),
                                         mod_textures_dds.shipped(json.loads((Path(td) / name).read_text())))
        material = json.loads((assets.OUT / "main.materials.json").read_text())
        self.assertEqual(set(material), set(fr.MATERIALS))
        self.assertTrue(all(not v["translucent"] for v in material.values()))
        lua = ROOT / "mod/beamng_earth/lua/ge/extensions/beamngEarth"
        self.assertIn("fr_houses/main.materials.json", (lua / "roads.lua").read_text())
        self.assertIn("bne_fr_house_glass_lit", (lua / "nightlights.lua").read_text())

    def test_startup_switches_have_separate_persistent_caches(self):
        import os
        values = []
        for enabled, infer in (("off", "on"), ("on", "on"), ("on", "off")):
            values.append(subprocess.check_output([sys.executable, "-c", "import revisit;print(revisit.code_key())"],
                          cwd=ROOT / "server", env=dict(os.environ, BNE_FR_HOUSES=enabled, BNE_FR_HOUSES_INFER=infer), text=True).strip())
        self.assertEqual(len(set(values)), 3)

    def test_real_haguenau_outlines_only_infer_untyped_with_residential_context(self):
        data = json.loads((Path(__file__).parent / "fixtures/haguenau_house_candidates.json").read_text())
        for item in data["features"]:
            ll = np.asarray(item["lonlat"])
            lon, lat = ll[:-1].mean(axis=0)
            frame = geodesy.EnuFrame(float(lat), float(lon))
            x, y, _ = frame.geodetic_to_enu(ll[:, 1], ll[:, 0], 0.)
            ring = b.clean_ring(np.c_[x, y])
            cls = item["tags"]["building"]
            attrs = {"class": "" if cls == "yes" else cls, "seed_id": item["id"]}
            s = b.plan(ring, attrs, lat=float(lat), lon=float(lon))
            self.assertIsNone(s.fr_house)
            s = b.plan(ring, dict(attrs, _fr_residential=True), lat=float(lat), lon=float(lon))
            self.assertEqual(s.fr_house is not None, cls == "yes")

    def test_non_french_tiles_do_not_infer_french_houses(self):
        # (land use is read everywhere now, already in the road tile's layers: industrial land, buildings.industrial_rings;
        # the French house inference stays France's: no residential land handed to tile_buildings elsewhere)
        seen = []
        orig = b.tile_buildings
        def spy(*a, **k):
            seen.append(list(k.get("house_land_layers", ())))
            return orig(*a, **k)
        class MD:
            def cell(self, key, layers=(), kind="demand"):
                return SimpleNamespace(layers={})
        b.tile_buildings = spy
        try:
            self.assertEqual(b.road_tile_items(geodesy.EnuFrame(39., -76.), 0, 0, MD(),
                                               lambda la, lo: np.zeros(np.shape(la))), ([], []))
        finally:
            b.tile_buildings = orig
        self.assertTrue(all(not ls for ls in seen))

    def test_mesh_builder_accepts_an_iterator_without_losing_buildings(self):
        item = (self.plan(), 0., 0.)
        a, c = b.build_parts([item]), b.build_parts(iter([item]))
        self.assertEqual(len(a), len(c))
        for av, cv in zip(a[0], c[0]):
            np.testing.assert_array_equal(av, cv)


class PipelineTest(unittest.TestCase):
    def setUp(self):
        regional_geo.RegionalGeoTest.setUp(self)
        for mock in (patch.object(fr, "ON", True), patch.object(fr, "INFER", True)):
            mock.start();self.addCleanup(mock.stop)
        self.frame = self.tile.frame
        self.buildings = features(self.frame, "buildings", [("house", rect(-30, 30), {"class": "", "num_floors": 2}),
                                                            ("apartment", rect(30, 30), {"class": "apartments", "num_floors": 3})])
        self.land = features(self.frame, "land_use", [("res", rect(-100, -100, 200, 200), {"class": "residential"})])
        old = bw._s.md.cell
        def cell(key, layers=(), kind="demand"):
            result = old(key, layers, kind)
            if key == bw._s.md.first:
                result.layers.update(buildings=self.buildings, land_use=self.land)
            return result
        bw._s.md.cell = cell

    def test_live_prebuilt_reuse_and_rebase_keep_house_models(self):
        scratch = self.root / "prebuilt"
        key = bw.prebuild_geo(self.gx, self.gy, 15, str(scratch), True, False, False, False, 0., None, "FR", pole_profile=self.profile)
        self.assertIsNotNone(key)
        out = self.root / "live";out.mkdir()
        with patch.object(bw, "_tile_parts", side_effect=AssertionError("must reuse prebuild")):
            bw._geo_content(self.gx, self.gy, 15, str(out), "/test", True, False, False, False, 0., None, "FR", self.profile)
        names = bw.geo_names(self.tile.key)
        data = json.loads((out / names["json"]).read_text())
        shape = out / Path(data["bld"]["shape"]).name
        mats = {m["name"] for m in cdae.read(shape)["materials"]}
        self.assertTrue(any(m.startswith("bne_fr_house_") for m in mats), mats)
        self.assertTrue(any(m.startswith("bne_fr_bld_") for m in mats), mats)
        self.assertFalse(any(m.startswith("bne_bld_") for m in mats), mats)
        original = shape.read_bytes()
        for aid, lon in ((1, 7.816), (2, 8.02)):
            bw._geo_skin(aid, 49.026, lon, 15, self.gx, self.gy, str(out), "/test", True, 0., 1 / 32,
                         lambda: self.fail("already built"))
        self.assertEqual(shape.read_bytes(), original)
