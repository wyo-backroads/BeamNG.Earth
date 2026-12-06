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
import roadmesh
import surface


MOD = Path(__file__).resolve().parents[2] / "mod" / "beamng_earth"
MATERIALS = MOD / "levels/beamng_earth/art/shapes/beamngEarth/fr_road_surfaces.materials.json"


class FrenchSurfaces(unittest.TestCase):
    def test_country_gate_uses_offline_departments(self):
        with patch.object(countrybounds, 'cached', return_value=countrybounds.Absent()):
            frsurfaces._country.cache_clear()
            with patch.object(franceroads, 'ON', True):
                for lat, lon in ((49.88237, 1.12765), (46.14959, 5.63924), (42.04, 9.3)):
                    self.assertTrue(frsurfaces.in_france(lat, lon))
                self.assertFalse(frsurfaces.in_france(48.55, 7.91))
                self.assertFalse(frsurfaces.in_france(50.85, 4.35))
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

    def test_road_surface_materials_have_artwork_and_keep_fade_uv(self):
        mats = json.loads(MATERIALS.read_text())
        self.assertEqual(set(mats), {frsurfaces.road_material(name) for name in (*frsurfaces.ROAD, *frsurfaces.MARKINGS)})
        for key, mat in mats.items():
            self.assertEqual(mat['mapTo'], key)
            for field, value in mat['Stages'][0].items():
                if field.endswith('Map'):
                    path = MOD / value.lstrip('/')
                    if path.name == 'dirt_fade_o.data.dds':
                        # The original fade is compiled by modtextures.py from the shared texture manifest.
                        continue
                    self.assertTrue(path.is_file(), path)
        dirt = mats[frsurfaces.road_material('bne_dirt_gravel')]
        self.assertEqual(dirt['Stages'][0]['opacityMapUseUV'], 1)
        tread = mats[frsurfaces.road_material('bne_wear_tread')]
        self.assertEqual(tread['Stages'][0]['opacityDetailMapUseUV'], 1)
        self.assertFalse(tread['translucentZWrite'])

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
        uv = points[:, :2] / 4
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


if __name__ == '__main__':
    unittest.main()
