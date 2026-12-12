import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import cdae
import countrybounds
import franceroads
import frsurfaces
import geodesy
import imagery
import modtextures
import roadmesh
import sidewalks
import surface


MOD = Path(__file__).resolve().parents[2] / "mod" / "beamng_earth"
MATERIALS = MOD / "levels/beamng_earth/art/shapes/beamngEarth/fr_road_surfaces.materials.json"
TEXTURE_SOURCES = MOD.parent / "texture_sources"


class FrenchSurfaces(unittest.TestCase):
    def test_country_gate_uses_offline_departments(self):
        with patch.object(countrybounds, 'cached', return_value=countrybounds.Absent()):
            frsurfaces._country.cache_clear()
            with patch.object(franceroads, 'ON', True):
                for lat, lon in ((49.88237, 1.12765), (46.14959, 5.63924), (42.04, 9.3)):
                    self.assertTrue(frsurfaces.in_france(lat, lon))
                    self.assertTrue(frsurfaces.asphalt_cache_parts(geodesy.EnuFrame(lat, lon)))
                self.assertFalse(frsurfaces.in_france(48.55, 7.91))
                self.assertFalse(frsurfaces.in_france(50.85, 4.35))
                self.assertEqual(frsurfaces.asphalt_cache_parts(geodesy.EnuFrame(50.85, 4.35)), ())
            with patch.object(franceroads, 'ON', False):
                self.assertFalse(frsurfaces.in_france(49.88237, 1.12765))
            frsurfaces._country.cache_clear()

    def test_texture_manifest_covers_every_ground_layer(self):
        palette = json.loads((MOD / frsurfaces.PALETTE.lstrip('/')).read_text())
        self.assertEqual(palette, frsurfaces.palette())
        self.assertEqual(set(palette), {name for name, _ in surface.MATERIALS})
        for texture in {name for fields in palette.values() for name in fields.values()}:
            with Image.open(MOD / texture.lstrip('/')) as source:
                self.assertEqual(source.size, (1024, 1024), texture)

    def test_seasonal_crops_use_plowed_soil_in_french_packs(self):
        palette = frsurfaces.palette()
        for layer in ("bngEarthGroundCrop", "bngEarthGroundLavender"):
            for slot, suffix in (("baseColor", "b"), ("normal", "nm")):
                self.assertEqual(palette[layer][slot + "DetailTex"],
                                 f"/levels/beamng_earth/art/terrains/bngEarth_fr_plowed_{suffix}.png")

    def test_road_surface_materials_have_artwork_and_keep_fade_uv(self):
        mats = json.loads(MATERIALS.read_text())
        packed = json.loads((TEXTURE_SOURCES / 'textures.json').read_text())['textures']
        self.assertEqual(set(mats), {frsurfaces.road_material(name) for name in (*frsurfaces.ROAD, *frsurfaces.MARKINGS)})
        for key, mat in mats.items():
            self.assertEqual(mat['mapTo'], key)
            for field, value in mat['Stages'][0].items():
                if field.endswith('Map'):
                    path = MOD / value.lstrip('/')
                    if path.name == 'dirt_fade_o.data.dds':
                        # The original fade is compiled by modtextures.py from the shared texture manifest.
                        continue
                    if (entry := packed.get(value.lstrip('/'))) is not None:
                        self.assertTrue(Path(modtextures.source_path(entry)).is_file(), entry)
                        continue
                    self.assertTrue(path.is_file(), path)
        dirt = mats[frsurfaces.road_material('bne_dirt_gravel')]
        self.assertEqual(dirt['Stages'][0]['opacityMapUseUV'], 1)
        tread = mats[frsurfaces.road_material('bne_wear_tread')]
        self.assertEqual(tread['Stages'][0]['opacityDetailMapUseUV'], 1)
        self.assertFalse(tread['translucentZWrite'])

    def test_asphalt_relief_and_wear_do_not_create_stretched_grain(self):
        mats = json.loads(MATERIALS.read_text())
        main, slab = (mats[frsurfaces.road_material(name)]['Stages'][0]
                      for name in ('road_asphalt_2lane', 'bne_bridge_asphalt'))
        for field in ('baseColorFactor', 'baseColorMap', 'normalMap'):
            self.assertEqual(main[field], slab[field])
        for source in frsurfaces.ROAD_MASK:
            if frsurfaces.ROAD[source][0] != 'asphalt':
                continue
            stage = mats[frsurfaces.road_material(source)]['Stages'][0]
            self.assertIn('opacityMap', stage)
            self.assertNotIn('baseColorMap', stage)
            self.assertNotIn('normalMap', stage)
        with Image.open((MOD / main['normalMap'].lstrip('/')).with_suffix('.png')) as normal:
            xy = np.asarray(normal)[..., :2].astype(np.float64) / 127.5 - 1
            self.assertLess(np.sqrt(np.mean(xy ** 2)), .14)
        with Image.open(MOD / frsurfaces.DIR.lstrip('/') / 'variation_o.png') as opacity:
            mask = np.asarray(opacity)
            self.assertLessEqual(mask.max(), 67)
            self.assertFalse(mask[:, [0, -1]].any())

    def test_millau_deck_has_matte_aggregate_without_a_normal_pattern(self):
        mats = json.loads(MATERIALS.read_text())
        stage = mats[frsurfaces.road_material(frsurfaces.MILLAU_ASPHALT)]['Stages'][0]
        self.assertTrue(stage['baseColorMap'].endswith('/fr_ground/asphalt_b.dds'))
        self.assertNotIn('normalMap', stage)
        self.assertGreaterEqual(stage['roughnessFactor'], .94)

    def test_mesh_road_mask_preserves_linear_bc1_pixels(self):
        mask = np.arange(16 * 16, dtype=np.uint8).reshape((16, 16))
        france = geodesy.EnuFrame(49.88237, 1.12765)
        box = (-24, -24, 24, 24)
        with tempfile.TemporaryDirectory() as tmp:
            french, standard = Path(tmp) / 'french.dds', Path(tmp) / 'standard.dds'
            with patch.object(franceroads, 'ON', True):
                surface.write_road_mask(french, mask, france, box)
            with patch.object(franceroads, 'ON', False):
                surface.write_road_mask(standard, mask, france, box)
            normal, regional = standard.read_bytes(), french.read_bytes()
        self.assertEqual(imagery.read_dds_info(normal)[:4], (16, 16, 5, b'DXT1'))
        self.assertEqual(imagery.read_dds_info(regional)[:4], (16, 16, 5, b'DX10'))
        self.assertEqual(int.from_bytes(regional[128:132], 'little'), 71)
        self.assertEqual(normal[128:], regional[148:])
        with Image.open(io.BytesIO(normal)) as a, Image.open(io.BytesIO(regional)) as b:
            np.testing.assert_array_equal(a.convert('RGB'), b.convert('RGB'))

    def test_marking_masks_match_ribbon_uv_repeats_and_arrow_cells(self):
        directory = MOD / frsurfaces.DIR.lstrip('/')
        with Image.open(directory / 'zebra_o.png') as zebra, Image.open(directory / 'long_dash_o.png') as dash:
            self.assertAlmostEqual(np.asarray(dash).mean() / 255, .25)
            spans = np.asarray(zebra)[:, 0] > 0
            self.assertEqual(int(np.count_nonzero(~spans[:-1] & spans[1:])), 3)
        with Image.open(directory / 'arrows_o.png') as arrow:
            size = arrow.width // 4
            for x in range(3):
                self.assertIsNotNone(arrow.crop((x * size, 0, (x + 1) * size, size)).getbbox())
            self.assertIsNone(arrow.crop((0, size, arrow.width, arrow.height)).getbbox())

    def test_writing_french_deck_preserves_geometry_and_collision(self):
        points = np.array([(0, 0, 0), (5, 0, 0), (0, 4, 0)], np.float64)
        faces = np.array([(0, 1, 2)])
        uv = points[:, :2] / 11
        mesh = points, faces, uv, [roadmesh.DECK_TOP], np.array([0])
        with tempfile.TemporaryDirectory() as tmp:
            local, other = Path(tmp) / 'local.cdae', Path(tmp) / 'other.cdae'
            roadmesh.write(other, mesh, collider=True)
            roadmesh.write(local, mesh, collider=True, french=True)
            original = cdae.decode(other.read_bytes())
            localized = cdae.decode(local.read_bytes())
        self.assertEqual(original['materials'][0]['name'], roadmesh.DECK_TOP)
        self.assertEqual(localized['materials'][0]['name'], frsurfaces.road_material(roadmesh.DECK_TOP))
        for before, after in zip(original['meshes'], localized['meshes']):
            self.assertEqual(before['type'], after['type'])
            old, new = cdae.mesh_arrays(before), cdae.mesh_arrays(after)
            np.testing.assert_array_equal(old['verts'], new['verts'])
            np.testing.assert_array_equal(old['indices'], new['indices'])
            u, v = old['tverts'].T
            expected = np.c_[u * 11 / 4, 1 - (1 - v) * 11 / 4]
            np.testing.assert_allclose(new['tverts'], expected, atol=1e-5)

    def test_france_asphalt_repeat_matches_across_deck_and_road_tile_frames(self):
        # Compare the material at the same world positions across re-anchoring in both Occitanie and Normandy.
        for lat, lon in ((44.08553, 3.02174), (49.88237, 1.12765)):
            with self.subTest(lat=lat, lon=lon):
                deck_frame = geodesy.EnuFrame(lat, lon)
                road_frame = geodesy.EnuFrame(lat + .005, lon - .003)
                world = np.array([[2, 21, 6], [6, 21, 6], [2, 25, 6]], float)
                other = np.column_stack(road_frame.ecef_to_enu(*deck_frame.enu_to_ecef(*world.T)))
                t, m, uv = np.array([[0, 1, 2]]), np.array([0]), world[:, :2] / 11
                deck_pos, road_pos = (-10., -100., 0.), (-20., -90., 0.)
                deck = world - deck_pos, t, uv, [roadmesh.DECK_TOP], m
                road = other - road_pos, t, uv, ['road_asphalt_2lane'], m
                deck_uv = frsurfaces.asphalt_uv(deck, deck_frame, deck_pos)[2]
                road_uv = frsurfaces.asphalt_uv(road, road_frame, road_pos)[2]
                offset = deck_uv - road_uv
                np.testing.assert_allclose(offset, np.rint(offset), atol=1e-8)
                np.testing.assert_allclose(np.linalg.norm(deck_uv[1:] - deck_uv[0], axis=1), [1., 1.], atol=.005)

    def test_planar_uv_preserves_marking_and_secondary_masks_at_shared_vertices(self):
        p = np.array([[0, 0, 0], [4, 0, 0], [0, 4, 0], [4, 4, 0]], float)
        t, m = np.array([[0, 1, 2], [2, 1, 3]]), np.array([0, 1])
        uv, fade = p[:, :2] / 11, p[:, :2] / 5
        mats = ['road_asphalt_2lane', 'line_dashed_long']
        pp, tt, uu, _, _, ff = frsurfaces.asphalt_uv((p, t, uv, mats, m, fade), None, (0, 0, 0))
        np.testing.assert_array_equal(pp[tt], p[t])
        np.testing.assert_array_equal(uu[tt[1]], uv[t[1]])
        np.testing.assert_array_equal(ff[tt], fade[t])

    def test_walk_concrete_uses_grain_without_facade_formwork(self):
        mats = json.loads(MATERIALS.read_text())
        for source in frsurfaces.WALK_CONCRETE:
            stage = mats[frsurfaces.road_material(source)]['Stages'][0]
            self.assertTrue(stage['baseColorMap'].endswith('/eu_surfaces/concrete.color.dds'))
            self.assertNotIn('normalMap', stage)

    def test_curb_wall_and_top_retain_area_and_keep_shared_paint_uvs(self):
        p = np.array([[0., 0., 0.], [0., 1.7, 0.], [0., 0., .17], [.17, 0., 0.]])
        t, m = np.array([[0, 1, 2], [0, 1, 3], [1, 2, 3]]), np.array([0, 0, 1])
        uv, fade = p[:, :2] / 8, p[:, :2] / 3
        mats = ['bne_fr_surface_curbs', 'line_white']
        pp, tt, uu, _, _, ff = frsurfaces.walk_uv((p, t, uv, mats, m, fade), None, (0., 0., 0.))
        np.testing.assert_array_equal(pp[tt], p[t])
        np.testing.assert_array_equal(uu[tt[2]], uv[t[2]])
        np.testing.assert_array_equal(ff[tt], fade[t])
        for tri in tt[:2]:
            np.testing.assert_allclose(np.linalg.norm(uu[tri[1:]] - uu[tri[0]], axis=1), [2., .2])

    def test_walk_run_repeat_is_independent_of_width_and_preserves_native_collision(self):
        for v2 in (False, True):
            for width in (.65, 2.4, 5.1):
                with self.subTest(v2=v2, width=width), patch.object(sidewalks, 'V2', v2):
                    builder = sidewalks.Builder((0., 0., 0.), collision=True)
                    curb = [[0., 0., 0.], [8., 0., 0.]]
                    builder.add_run(curb, [[0., 1.], [0., 1.]], width, europe=True, surface='concrete')
                    p, t, uv, m = builder.arrays()
                    collision = tuple(a.copy() for a in builder.col.arrays())
                    mesh = p, t, uv, list(builder.materials), m
                    pp, tt, uu, _, mm = frsurfaces.walk_uv(mesh, None, (0., 0., 0.), sidewalk_mesh=True)
                    np.testing.assert_array_equal(pp[tt], p[t])
                    base = 'sidewalk1' if v2 else 'bne_eu_walk_concrete'
                    top = np.unique(tt[mm == builder.materials.index(base)])
                    self.assertGreater(len(top), 0)
                    np.testing.assert_allclose(uu[top], pp[top, :2] / 1.6)
                    with tempfile.TemporaryDirectory() as tmp:
                        local, collider = Path(tmp) / 'walk.cdae', Path(tmp) / 'walkcol.cdae'
                        self.assertTrue(builder.write(local, french=True))
                        self.assertTrue(builder.write_collision(collider))
                        shape = cdae.read(local)
                        self.assertIn(frsurfaces.road_material(base), {m['name'] for m in shape['materials']})
                    for prior, after in zip(collision, builder.col.arrays()):
                        np.testing.assert_array_equal(prior, after)

    def test_walk_projection_retains_phase_across_anchors_and_corner(self):
        walk = np.array([[2., 21., 6.], [3.6, 21., 6.], [2., 22.6, 6.]])
        straight_frame = geodesy.EnuFrame(43.48818, -1.48282)
        corner_frame = geodesy.EnuFrame(43.49318, -1.48982)
        points = np.column_stack(corner_frame.ecef_to_enu(*straight_frame.enu_to_ecef(*walk.T)))
        origin_a, origin_b = (-10., -100., 0.), (-20., -90., 0.)
        t, m, uv = np.array([[0, 1, 2]]), np.array([0]), walk[:, :2] / 45.
        a = frsurfaces.walk_uv((walk - origin_a, t, uv, ['sidewalk1'], m), straight_frame, origin_a)[2]
        b = frsurfaces.walk_uv((points - origin_b, t, uv, ['bne_eu_walk_concrete'], m), corner_frame, origin_b)[2]
        np.testing.assert_allclose(a - b, np.rint(a - b), atol=1e-7)
        np.testing.assert_allclose(np.linalg.norm(a[1:] - a[0], axis=1), [1., 1.], atol=.005)


if __name__ == '__main__':
    unittest.main()
