"""Terrain-conforming, render-only cliff bank details and the road skin protocol."""
import hashlib
import json
from pathlib import Path
import pickle
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cdae
import cliffbanks
import cliffcuts
import cliffmaterial
import cliffrocks
import cliffscene
import cliffsettings
import cliffstrips
import geodesy
import geotiles
import roads


class Cover:
    def __init__(self, code):
        self.code = code

    def classes(self, lat, lon):
        return np.full(lat.shape, self.code, np.uint8), True

    def urban(self, lat, lon):
        return np.full(lat.shape, self.code == 50, bool)


class BankTests(unittest.TestCase):
    def setUp(self):
        # The cell-aligned overlay remains the legacy path outside France.
        self.frame = geodesy.EnuFrame(44., 12.)
        self.box = (-16., -16., 16., 16.)
        self.ring = np.array([[8., -14.], [12., -14.], [12., 14.], [8., 14.]])
        self.input = dict(mask=np.ones((48, 48), bool), origin=(-24, -24))
        self.surface = cliffstrips.TerrainSurface(self.frame, self.elev, 1/32)

    def elev(self, lat, lon):
        x, y, _ = self.frame.geodetic_to_enu(lat, lon, 0.)
        # Vary the rise along the bank so that swapping a terrain diagonal
        # changes the interpolated height inside at least one triangle.
        rise = 2. + .035 * np.clip(y, -8., 8.)
        return 180. + rise * np.clip(x - .5, 0., 2.)

    def build(self, code=50, defer=False, structures=(), enabled=True, **kw):
        with patch('surface._roads_list_enu', return_value=[]), patch.object(cliffsettings, "DEBUG", False):
            return cliffrocks.build(self.frame, self.box, self.elev, Cover(code), source_elev=self.elev,
                                    source_spacing=1., building_rings=[self.ring], structures=structures,
                                    settings=cliffsettings.CliffSettings(True, enabled), defer_strips=defer, **kw)

    def project(self, surface=None, capacity=1, box=None):
        return cliffbanks.project(self.input, self.frame, box or self.box, self.frame,
                                  surface or self.surface, capacity)

    def test_narrow_bank_follows_quantized_terrain_and_diagonals(self):
        part, = self.project()
        positions, triangles, uv, colors, _ = part
        self.assertGreater(len(triangles), 0)
        self.assertLessEqual(len(triangles), cliffbanks.LIMIT)
        self.assertTrue(np.isfinite(uv).all())
        self.assertEqual(colors.shape, (len(positions), 4))
        for p in (positions, positions[triangles].mean(axis=1)):
            np.testing.assert_allclose(p[:, 2], self.surface(p[:, :2]) + cliffstrips.GROUND_CLEARANCE_M,
                                       rtol=0, atol=1e-6)

    def test_half_open_ownership_and_repeat(self):
        def triangles(box):
            (p, t, *_), = self.project(box=box)
            return {tuple(sorted(map(tuple, face))) for face in p[t]}
        north = (-16., 0., 16., 16.)
        south = (-16., -16., 16., 0.)
        a, b = triangles(north), triangles(south)
        self.assertTrue(a and b)
        self.assertFalse(a & b)
        self.assertEqual(a | b, triangles(self.box))
        self.assertEqual((triangles(south), triangles(north)), (b, a))

    def test_rebased_receiver_uses_the_new_anchor_lattice(self):
        anchor = geodesy.EnuFrame(44.00005, 11.99995)
        surface = cliffstrips.TerrainSurface(anchor, self.elev, 1/32)
        (p, t, *_), = cliffbanks.project(self.input, self.frame, self.box, anchor, surface, 1)
        self.assertGreater(len(t), 0)
        np.testing.assert_allclose(p[:, :2] % cliffstrips.GROUND_GRID_M, 0.)
        np.testing.assert_allclose(p[:, 2], surface.corners(p[:, :2]) + cliffstrips.GROUND_CLEARANCE_M)
        cells = p[t, :2].min(axis=1) + cliffstrips.GROUND_GRID_M / 2
        points = geotiles.world_xy_map(anchor, self.frame, cells)
        self.assertTrue(geotiles.box_owns(self.box, *points.T).all())

    def test_ordinary_slope_no_capacity_and_excess_budget(self):
        def slope(la, lo):
            x, _, _ = self.frame.geodetic_to_enu(la, lo, 0.)
            return 180. + .35*x
        self.assertEqual(self.project(cliffstrips.TerrainSurface(self.frame, slope, None)), [])
        with patch.object(self.surface, 'corners', side_effect=AssertionError("unexpected sample")):
            self.assertEqual(self.project(capacity=0), [])
        with patch.object(cliffbanks, 'LIMIT', 1):
            self.assertEqual(self.project(), [])

    def test_compatibility_with_cover_and_disabled_cuts(self):
        self.assertTrue(self.build().bank_parts)
        for code in (0, 10, 40, 70, 80, 90):
            with self.subTest(code=code):
                self.assertIsNone(self.build(code))
        with patch.object(cliffbanks, 'prepare', side_effect=AssertionError("unexpected preparation")):
            self.assertIsNone(self.build(enabled=False))
        self.assertIsNone(self.build(source_valid=lambda x, y: np.zeros((len(y), len(x)), bool)))

    def test_french_terrace_never_bakes_a_second_surface(self):
        # Same stepped urban grade as above, through the normal country gate.
        self.frame = geodesy.EnuFrame(44., 3.)
        with patch.object(cliffbanks, 'prepare', side_effect=AssertionError("cell mask")), \
             patch.object(cliffbanks, 'project', side_effect=AssertionError("second surface")):
            for deferred in (False, True):
                self.assertIsNone(self.build(defer=deferred))

    def test_soil_is_continuous_on_short_steps_at_both_pitches(self):
        import surface
        import franceroads
        with patch.object(franceroads, "ON", True):
            for pitch in (1., 2.):
                x = np.arange(-16., 17., pitch)
                u = np.tile(1.5 * np.clip(x + 1., 0., 2.), (len(x), 1))
                lat, lon = np.full_like(u, 44.), np.full_like(u, 3.)
                for code in (20, 30, 40, 50, 60):
                    cls = np.full_like(u, code, dtype=np.uint8)
                    def paint(h):
                        return surface.classify(cls, h, pitch, lat, lon)
                    with patch.object(cliffsettings, 'SETTINGS', cliffsettings.CliffSettings(True, False)):
                        self.assertIn(surface.ROCK, paint(u))
                    with patch.object(cliffsettings, 'SETTINGS', cliffsettings.CliffSettings(False, True)):
                        if code == 60:
                            self.assertIn(surface.ROCK, paint(u))
                        else:
                            np.testing.assert_array_equal(paint(u), paint(u*0))
                        self.assertIn(surface.ROCK, paint(u*4))
                        self.assertIn(surface.ROCK, surface.classify(cls, u, pitch, lat, lon+9.))

    def test_stale_native_with_old_signatures_rejected(self):
        import franceroads
        import fast
        for name in ("cliff_supported_face", "cliff_road_toes", "cliff_transition_surface",
                     "cliff_cut_select", "landcover_classify", "sea_cell_lookup"):
            with patch.object(franceroads, 'ON', True), patch.object(fast._ef, name,
                    None if name in ("cliff_supported_face", "cliff_road_toes") else len):
                with self.assertRaisesRegex(fast.NativeMissing, name):
                    franceroads.require_native()

    def test_mapped_retaining_wall_without_generated_stone(self):
        line = np.array([[1., -50.], [1., 50.]])
        layer = SimpleNamespace(kind=np.array([2, 2, 1]),
                                attrs={"class": np.array(["retaining_wall", "fence", "wall"])},
                                xy_in=lambda frame: line, parts=lambda i, xy: [[xy]])
        walls = cliffbanks.mapped_walls(self.frame, [None, layer])
        self.assertEqual(len(walls), 1)
        self.assertIsNone(self.build(bank_walls=lambda: walls))
        self.assertTrue(self.build(bank_walls=[]).bank_parts)

    def test_mask_respects_buildings_walls_and_pavement_shoulders(self):
        line = np.array([[1., -50.], [1., 50.]])
        self.assertIsNone(self.build(structures=lambda: [(line, 2.)]))
        # Supply a local strip of otherwise eligible land to inspect every texel.
        axes = np.arange(-100., 104., 4.)
        xs = axes + self.frame.lon0 * cliffrocks.WORLD_M_PER_DEG
        ys = axes + self.frame.lat0 * cliffrocks.WORLD_M_PER_DEG
        land = np.ones((len(ys)-1, len(xs)-1), bool)
        highway = roads._Segs({'road': (line - [12., 0.], 2.)})
        mask = cliffbanks.prepare(self.frame, self.box, xs, ys, land, land, highway, [self.ring],
                                  [(line, .5)])
        y, x = np.nonzero(mask['mask'])
        xy = np.column_stack((x, y)) + .5 + mask['origin']
        self.assertTrue(len(xy))
        self.assertFalse(highway.near(xy, cliffcuts.SHOULDER_M + 1.).any())
        self.assertTrue((abs(xy[:, 0]-1.) > 1.75).all())
        self.assertFalse(((xy[:, 0] >= 7) & (xy[:, 0] <= 13) & (abs(xy[:, 1]) <= 15)).any())

    def test_bank_only_direct_and_deferred_payloads(self):
        direct = self.build()
        deferred = self.build(defer=True)
        self.assertFalse(len(direct.tris))
        self.assertFalse(deferred.strip_inputs)
        self.assertFalse(deferred.bank_parts)
        tile = SimpleNamespace(frame=self.frame, box=self.box)
        origin = [*self.box[:2], 0.]
        with tempfile.TemporaryDirectory() as folder:
            data = {}
            with patch.object(cliffsettings, 'DEBUG', True):
                cliffscene.write(data, folder, '/v', 1, 2, 3, origin, direct)
            self.assertEqual(data['debugCliffMesh']['bankParts'], 1)
            self.assertEqual(data['debugCliffMesh']['bankTriangles'], len(direct.bank_parts[0][1]))
            skin = {}
            cliffscene.write_contacts(skin, folder, '/v', cliffscene.skin_files('key', 1), [], tile,
                                       self.frame, self.elev, None, deferred.bank_input)
            for result, pos in ((data, origin), (skin, [0, 0, 0])):
                self.assertNotIn('colliders', result)
                item = result['cliffStrip1']
                self.assertTrue(item['bank'])
                self.assertEqual(item['pos'], pos)
                shape = cdae.read(Path(folder, Path(item['shape']).name))
                self.assertNotIn('Collision-1', shape['names'])
                self.assertEqual({m['name'] for m in shape['materials']}, {cliffmaterial.ROAD_CUT_MATERIAL})
            np.testing.assert_allclose(np.array(data['cliffStrip1']['bounds']) + origin*2,
                                       skin['cliffStrip1']['bounds'], atol=1e-6)

    def test_contacts_keep_first_claim_on_all_slots(self):
        rock = self.build()
        contact = (SimpleNamespace(positions=rock.bank_parts[0][0]), None)
        rock.strips = [contact] * (cliffscene.CONTACT_PARTS-1)
        rock.bank_parts *= 2
        with tempfile.TemporaryDirectory() as folder, patch.object(cliffstrips, 'write'):
            data = {}
            cliffscene.write(data, folder, '/v', 1, 2, 3, (0., 0., 0.), rock)
            self.assertTrue(data[f'cliffStrip{cliffscene.CONTACT_PARTS}']['bank'])
            self.assertNotIn('bank', data[f'cliffStrip{cliffscene.CONTACT_PARTS-1}'])
            self.assertNotIn(f'cliffStrip{cliffscene.CONTACT_PARTS+1}', data)
            with patch.object(cliffstrips, 'map_patches', return_value=[]), \
                 patch.object(cliffstrips, 'project_parts', return_value=rock.strips+[contact]), \
                 patch.object(cliffbanks, 'project', side_effect=AssertionError("no spare slots")):
                tile = SimpleNamespace(frame=self.frame, box=self.box)
                cliffscene.write_contacts({}, folder, '/v', cliffscene.skin_files('key', 1), [contact],
                                           tile, self.frame, self.elev, None, self.input)

    def test_cached_terrain_mask_changes_content_only_when_present(self):
        import blockworker
        tile = geotiles.geobox(*geotiles.tile_of(self.frame.lat0, self.frame.lon0))
        names = blockworker.geo_names(tile.key)
        rock = self.build(defer=True)
        parts = SimpleNamespace(chunks=[], ctx=[], walks_raw=[], dmesh=None, bld=None, props=None, wires=None,
                                park=None, tmesh=None, fuel=None, rmesh=None, guardrail_rows=None, garage_sound=(),
                                wells=[], cliff=rock)
        hashes = []
        with tempfile.TemporaryDirectory() as folder:
            for bit in (None, True, False, True):
                rock.bank_input = None if bit is None else dict(mask=np.full((2, 3), bit), origin=(0, 0))
                _, _, info = blockworker._write_geo_content(folder, '/v', tile, parts)
                data = json.loads(Path(folder, names['json']).read_text())
                inputs = pickle.loads(Path(folder, names['inputs']).read_bytes())
                self.assertEqual(data['h'], inputs['h'])
                self.assertEqual(info['h'], data['h'])
                hashes.append(info['h'])
                if bit is None:
                    self.assertNotIn('cliff_banks', inputs)
                    self.assertNotIn('bankHash', data)
                else:
                    np.testing.assert_array_equal(inputs['cliff_banks']['mask'], rock.bank_input['mask'])
                    digest = hashlib.sha256(pickle.dumps(rock.bank_input, protocol=4)).hexdigest()
                    self.assertEqual(data['bankHash'], digest)
        self.assertEqual(hashes[1], hashes[3])
        self.assertEqual(len(set(hashes)), 3)
