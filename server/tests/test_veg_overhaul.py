"""The experimental canopy path preserves the legacy tile and crop contracts."""
from contextlib import ExitStack
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import geotiles
import revisit
from test_vegetation import FakeMapData, KEY
import vegfar
import vegetation as veg
import vegoverhaul


class VegetationOverhaulTest(unittest.TestCase):
    def test_distant_tiles_reuse_session_files_after_leaving_range(self):
        import threading
        from collections import OrderedDict

        import earthd

        rows = [[veg.G_DECIDUOUS_CLUMP, 0., 0., 33., 180., 1., 18., .03]]
        with (tempfile.TemporaryDirectory() as folder,
              patch.object(vegoverhaul, "ON", True),
              patch.object(vegfar, "far_rows", return_value=(rows, 33.)) as build):
            server = SimpleNamespace(veg=object(), mapdata=SimpleNamespace(rasters=object()), dem=object(),
                                     _vegfar_geo_done=OrderedDict(), _vegfar_geo_lock=threading.Lock(),
                                     out_dir=folder, vfs_dir=folder, VEGFAR_GEO_KEPT=2)
            make = lambda gx: earthd.Server.build_vegfar_geo(server, gx, 11)
            first = make(5)
            contents = Path(first[0]).read_bytes()
            self.assertEqual(make(5), first)
            build.assert_called_once()
            Path(first[0]).unlink()
            self.assertEqual(make(5), first)
            self.assertEqual(Path(first[0]).read_bytes(), contents)
            self.assertEqual(build.call_count, 2)
            make(6)
            make(5)
            make(7)
            self.assertEqual(list(server._vegfar_geo_done), [(5, 11), (7, 11)])
            self.assertEqual(build.call_count, 4)
            build.return_value = ([], 0.)
            make(8)
            make(8)
            self.assertEqual(build.call_count, 6, "missing canopy can be fetched again")
            with patch.object(vegoverhaul, "ON", False):
                self.assertIsNone(make(5))
            self.assertEqual(build.call_count, 6)

    def test_group_prefix_retains_farms_mapped_trees_and_clumps(self):
        with patch.object(vegoverhaul, "ON", True):
            groups = veg.groups_list()
        self.assertEqual(groups[:len(veg.GROUPS)], list(veg.GROUPS))
        self.assertEqual(len(groups), len(set(groups)))
        self.assertEqual(tuple(groups[i] for i in veg.CROP_GROUPS), veg.frcrops.GROUPS)
        self.assertEqual(groups[veg.G_FR_COW], veg.frpasture.GROUP)
        self.assertEqual(groups[veg.G_FR_STRAW], "fr_round_straw_bale")
        self.assertEqual(groups[veg.G_BIRCH], "birch")
        self.assertEqual(groups[veg.G_REDWOOD], "redwood")
        self.assertEqual(groups[int(veg._SPECIES_GROUP_ID[26])], "birch")
        self.assertEqual(groups[int(veg._SPECIES_GROUP_ID[53])], "redwood")
        self.assertIn(veg.OVERHAUL_CLUMP_OF[veg.G_BIRCH], veg.OVERHAUL_CLUMP_GROUPS)

    def test_species_ids_and_french_groups_never_name_nz_assets(self):
        with patch.object(vegoverhaul, "ON", True), patch.object(veg, "FR_COVER", True):
            groups = veg.tile_groups([*veg._SPECIES_GROUP_ID, *veg.CROP_GROUPS, veg.G_FR_BANK, veg.G_FR_STRAW])
            self.assertEqual(tuple(groups[i] for i in veg._SPECIES_GROUP_ID), veg._SPECIES_GROUPS)
            self.assertEqual(groups[veg.G_FR_BANK], "fr_bank")
            self.assertTrue(all(groups[i] == "" for i in veg.NZ_IDS))
            self.assertEqual(veg.tile_groups([veg.G_NZ_PINE])[veg.G_NZ_PINE], "nz_pine")

    def test_overhaul_uses_local_species_maps_on_both_rings(self):
        # Synthetic dense forest at sample sites, using the real bundled maps and native selectors.
        gx = np.arange(128)
        gy = gx + 7
        h = np.full(len(gx), 15.)
        z = np.full(len(gx), 150.)
        land = np.full(len(gx), veg.WC["tree"])
        with patch.object(vegoverhaul, "ON", True):
            for lat, lon in ((49.44, 2.82), (49.35, .34), (48.86, 2.35), (42.32, 9.1),
                             (43., 6.1), (44.5, 3.1), (51.52, -.13)):
                with self.subTest(lat=lat, lon=lon):
                    la, lo = lat + .002 * np.cos(gx), lon + .002 * np.sin(gy)
                    near = veg.canopy_groups(h, la, lo, land, gx, gy, np.ones(len(gx), bool), elev=z)
                    far = vegfar.kinds(la, lo, h, gx, gy, z, lat)
                    self.assertFalse(np.isin(near, veg.NZ_IDS).any())
                    self.assertFalse(np.isin(far, veg.NZ_IDS).any())
                    self.assertTrue(np.isin(far, veg.OVERHAUL_CLUMP_GROUPS).all())

    def test_map_quantisation_independent_of_batch_size(self):
        # Thin tiles must sample the same species priors as dense neighbours.
        def points(n):
            return veg._on_grid(lambda x, y: np.column_stack((x, y)),
                                np.full(n, 44.32283), np.full(n, -1.00123))
        np.testing.assert_array_equal(points(1)[0], points(128)[0])

    def test_map_revision_and_mode_keep_independent_cells(self):
        with tempfile.TemporaryDirectory() as cache:
            folder = Path(cache)
            v = veg.Vegetation(FakeMapData(), cache)
            asset = folder / veg.DATA_FILES[0]
            get_digest = veg.data_key
            with patch.object(veg, "data_key", side_effect=lambda: get_digest(folder)) as digest:
                with patch.object(vegoverhaul, "ON", False):
                    legacy = v._path(KEY.x, KEY.y)
                    self.assertEqual(veg.cache_ident(), ())
                digest.assert_not_called()
                with (patch.object(vegoverhaul, "ON", True),
                      patch.object(v, "_build", side_effect=lambda x, y: veg._empty()) as build):
                    absent = v._path(KEY.x, KEY.y)
                    v._load(KEY.x, KEY.y)
                    self.assertTrue(Path(absent).is_file())
                    v._load(KEY.x, KEY.y)
                    build.assert_called_once()
                    asset.write_bytes(b"new raster")
                    changed = v._path(KEY.x, KEY.y)
                    self.assertNotEqual(changed, absent)
                    self.assertNotEqual(changed, legacy)
                    v._load(KEY.x, KEY.y)
                    self.assertEqual(build.call_count, 2)
                    self.assertTrue(Path(changed).is_file())
                    with patch.object(revisit, "code_key", return_value="changed-source"):
                        rebuilt = v._path(KEY.x, KEY.y)
                        self.assertNotEqual(rebuilt, changed)
                        v._load(KEY.x, KEY.y)
                        self.assertEqual(build.call_count, 3)
                with patch.object(vegoverhaul, "ON", False):
                    self.assertEqual(legacy, v._path(KEY.x, KEY.y))

    def test_legacy_crowns_do_not_call_overhaul(self):
        with (patch.object(vegoverhaul, "ON", False),
              patch.object(vegoverhaul, "require_native", side_effect=AssertionError),
              patch.object(veg, "_thin_trunks", side_effect=AssertionError),
              patch.object(veg, "canopy_groups", side_effect=AssertionError)):
            items = veg.Vegetation(FakeMapData()).cell(KEY)
            self.assertEqual(np.count_nonzero(items.kind == veg.KIND_TREE), 2)

    def test_species_route_uses_native_evidence_and_preserves_site_masks(self):
        ncalls = []

        def groups(group, height, lat, lon, land, koppen, elev, have_elev, *args):
            ncalls.append((lat.copy(), lon.copy(), elev.copy(), have_elev))
            return np.where(height >= veg.TREE_MIN_M, 26, group).astype(np.uint8)

        native = dict(conifer_share=lambda shares, *_: shares,
                      conifer_odds=lambda p, *_: p, species_groups=groups,
                      open_groups=lambda groups, _: groups,
                      veteran_oaks=lambda groups, *_: groups, shrub_groups=lambda groups, *_: groups)
        with ExitStack() as stack:
            stack.enter_context(patch.object(vegoverhaul, "ON", True))
            stack.enter_context(patch.object(vegoverhaul, "require_native"))
            for name, callback in native.items():
                stack.enter_context(patch.object(veg.fast._ef, name, callback, create=True))
            md = FakeMapData()
            v = veg.Vegetation(md)
            v.dem = SimpleNamespace(sample=lambda lat, lon, zoom: np.full(np.shape(lat), 240.))
            items = v.cell(KEY)
        trees = items.take(items.kind == veg.KIND_TREE)
        self.assertEqual(trees.group.tolist(), [veg.G_BIRCH, veg.G_BIRCH])
        self.assertEqual(len(ncalls), 1)
        self.assertTrue(ncalls[0][3])
        self.assertTrue(np.all(ncalls[0][2] == 240.))

    def test_shrub_adapter_changes_only_existing_eligible_shrub_groups(self):
        original = np.array([veg.G_SHRUB, veg.G_DESERT_SHRUB, veg.G_FR_COW, veg.CROP_GROUPS[0]], np.uint8)
        lat = np.array([43.25, 44.1, 44.2, 44.3])
        lon = np.array([5.4, 2.1, 3.0, 3.5])
        values = np.ones(len(lat), np.float32)
        items = veg.Items(lon, lat, values, values, np.full(len(lat), veg.KIND_BUSH, np.uint8),
                          original.copy(), values, values, values)
        calls = []

        def native(groups, heights, latitudes, longitudes, cover, koppen, med, u, u_floor, floor):
            calls.append((groups.tolist(), floor.tolist()))
            return np.array([37, 40], np.uint8)

        with (patch.object(vegoverhaul, "ON", True),
              patch.object(veg.fast._ef, "shrub_groups", native, create=True)):
            got = veg._regional_shrubs(items, np.array([20, 10, 30, 40]), [False, True, False, False])
        self.assertIs(items, got)
        self.assertEqual(calls, [([veg.G_SHRUB, veg.G_DESERT_SHRUB], [False, True])])
        self.assertEqual([veg.OVERHAUL_GROUPS[i] for i in got.group[:2]], ["maquis", "fern"])
        np.testing.assert_array_equal(got.group[2:], original[2:])
        np.testing.assert_array_equal(got.lon, lon)
        np.testing.assert_array_equal(got.lat, lat)

    def test_tall_trunks_keep_ground_clearance_and_leave_small_tops(self):
        height = np.full((40, 40), 19.0)
        height[5, 5] = 2.0
        clear = np.ones_like(height, bool)
        clear[20:, 20:] = False
        rr, cc = np.array([5, 12, 12, 12, 12]), np.array([5, 13, 15, 17, 19])
        rows, columns = veg._thin_trunks(rr, cc, height, clear, 1., 0., np.arange(40.), -np.arange(40.))
        self.assertIn((5, 5), set(zip(rows, columns)))
        tall = height[rows, columns] > 8.
        self.assertTrue(np.all(clear[rows[tall], columns[tall]]))
        lengths = np.hypot(rows[tall, None] - rows[tall], columns[tall, None] - columns[tall])
        self.assertTrue(np.all((lengths == 0.) | (lengths >= veg.TRUNK_MIN_M)))


class FrenchCoverTest(unittest.TestCase):
    def test_verges_are_near_only_and_exclude_farms_roads_and_bare_rock(self):
        from test_vegetation import Raster, Feats
        import natural
        import mapcells

        v = veg.Vegetation(None)
        bounds = mapcells.cell_of(49.87, .84812).bounds()
        left, bottom, right, top = bounds
        x0, y1 = veg._to3857(left, top)
        x1, y0 = veg._to3857(right, bottom)
        hs = np.zeros((512, 512))
        chm = Raster(hs, x0, y1, (x1 - x0) / 512.)
        blocked = np.zeros(hs.shape, bool)
        blocked[252:260] = True
        nat = np.zeros(hs.shape, np.uint8)
        nat[:, :8] = natural.GROUND_ROCKY
        grass = Raster(None, 0, 0, 1)
        cd = SimpleNamespace(bounds=bounds)
        lon = (left + right) / 2
        field = Feats(3, [[(lon, bottom), (right, bottom), (right, top), (lon, top), (lon, bottom)]], ["farmland"])
        with patch.object(veg, "_regional_shrubs", side_effect=lambda items, *_a, **_k: items):
            base = v._scatter(cd, grass, blocked, chm, hs, nat)
            exclusion = veg._wild_exclusions(blocked, field, chm)
            self.assertFalse(blocked[0, -1], "farm exclusion must not block the crop generator")
            self.assertTrue(exclusion[0, -1] and exclusion[255, 60])
            after = v._scatter(cd, grass, exclusion, chm, hs, nat, verges=veg._dilate(blocked, 5))
            repeat = v._scatter(cd, grass, exclusion, chm, hs, nat, verges=veg._dilate(blocked, 5))
        np.testing.assert_array_equal(after.rank, repeat.rank)
        self.assertTrue((after.lon < lon).all())
        self.assertTrue(veg._keep_off_mask(after, exclusion, chm).all())
        bushes = after.take(after.kind == veg.KIND_BUSH)
        self.assertTrue(veg._keep_off_mask(bushes, nat != 0, chm).all())
        before = set(zip(base.lon, base.lat))
        added = [(x, y, rank) for x, y, rank in zip(after.lon, after.lat, after.rank) if (x, y) not in before]
        self.assertTrue(added)
        self.assertTrue(all(rank > .6 for _, _, rank in added))

    def test_saplings_reuse_open_woodland_positions_and_avoid_the_verge(self):
        from test_vegetation import Raster
        import mapcells

        bounds = mapcells.cell_of(44.34, 3.39).bounds()
        x0, y1 = veg._to3857(bounds[0], bounds[3])
        x1, _ = veg._to3857(bounds[2], bounds[1])
        hs = np.zeros((256, 256))
        chm = Raster(hs, x0, y1, (x1 - x0) / 256.)
        forest = SimpleNamespace(sample=lambda lon, lat: np.full(len(lon), veg.WC["tree"], np.uint8))
        cd = SimpleNamespace(bounds=bounds)
        free = np.zeros(hs.shape, bool)
        verge = free.copy()
        verge[:, :128] = True
        hs[128:] = 14.
        v = veg.Vegetation(None)
        with (patch.object(veg, "_regional_shrubs", side_effect=lambda items, *_a, **_k: items),
              patch.object(veg, "canopy_groups", side_effect=lambda h, *_a, **_kw: np.full(len(h), veg.G_BIRCH))):
            out = v._scatter(cd, forest, free, chm, hs, verges=verge)
        young = out.take(out.kind == veg.KIND_TREE)
        self.assertGreater(len(young), 0)
        self.assertTrue((young.group == veg.G_BIRCH).all())
        self.assertTrue(veg._keep_off_mask(young, verge | (hs > 0), chm).all())
        self.assertEqual(len(set(zip(out.lon, out.lat))), len(out))

    def test_regional_gate_requires_overhaul_and_french_pack(self):
        import franceroads
        with patch.object(vegoverhaul, "ON", True), patch.object(franceroads, "ON", True):
            self.assertTrue(veg.french_cover(49.87, .84812))
            self.assertFalse(veg.french_cover(50.85, 4.35))
            with patch.object(franceroads, "ON", False):
                self.assertFalse(veg.french_cover(49.87, .84812))
        with patch.object(vegoverhaul, "ON", False):
            self.assertFalse(veg.french_cover(49.87, .84812))


class FarVegetationTest(unittest.TestCase):
    def test_far_nz_clumps_use_the_local_mix(self):
        idx = np.arange(512)
        with patch.object(veg, "canopy_groups", side_effect=AssertionError):
            groups = vegfar.kinds(np.full(len(idx), -36.85), np.full(len(idx), 174.76),
                                  np.full(len(idx), 15.), idx, idx, np.full(len(idx), 1200.), -36.85)
        self.assertEqual(set(groups), {veg.G_NZ_BROADLEAF_CLUMP, veg.G_MEDITERRANEAN_CLUMP, veg.G_CONIFER_CLUMP})

    def test_disabled_ring_never_reads_overviews(self):
        with patch.object(vegoverhaul, "ON", False):
            self.assertEqual(vegfar.far_rows(0, 0, object(), None), ([], 0.))

    def test_dense_french_woodland_reuses_proxies_in_outer_rings(self):
        tile = geotiles.tile_of(44.14, 3.04, vegfar.Z)

        def coarse(x0, y0, x1, y1):
            pixel = (x1 - x0) / 64.
            return SimpleNamespace(data=np.full((64, 64), 21, np.uint8),
                                   dx=pixel, dy=pixel, x0=x0, y0=y1)

        def rows(active):
            with patch.object(veg, "french_cover", return_value=active):
                return vegfar.far_rows(*tile, SimpleNamespace(canopy_coarse=coarse), lambda *_: 600.)[0]
        with (patch.object(vegoverhaul, "ON", True),
              patch.object(veg, "canopy_groups", side_effect=lambda h, *_a, **_kw: np.full(len(h), veg.G_BIRCH))):
            before, after = rows(False), rows(True)
        self.assertEqual([row[:-1] for row in before], [row[:-1] for row in after])
        self.assertGreater(sum(row[-1] < .07 for row in after), sum(row[-1] < .07 for row in before))

    def test_far_rows_emit_shared_clump_ids_and_remain_tile_local(self):
        tile = geotiles.tile_of(44.14, 3.04, vegfar.Z)

        def coarse(x0, y0, x1, y1):
            pixel = (x1 - x0) / 64.
            return SimpleNamespace(data=np.full((64, 64), 21, np.uint8),
                                   dx=pixel, dy=pixel, x0=x0, y0=y1)

        rasters = SimpleNamespace(canopy_coarse=coarse)
        elevation = lambda lat, lon: np.full(len(lat), 600.)
        with (patch.object(vegoverhaul, "ON", True),
              patch.object(veg, "canopy_groups", side_effect=lambda h, *_a, **_kw: np.full(len(h), veg.G_BIRCH))):
            first, pivot = vegfar.far_rows(*tile, rasters, elevation)
            self.assertEqual(vegfar.far_rows(*tile, rasters, elevation), (first, pivot))
        self.assertGreater(len(first), 20)
        self.assertEqual({row[0] for row in first}, {veg.OVERHAUL_CLUMP_OF[veg.G_BIRCH]})
        frame = geotiles.frame(*tile, vegfar.Z)
        for _, e, n, z, *props in first:
            lat, lon, _ = frame.enu_to_geodetic(e, n, z)
            self.assertEqual(geotiles.tile_of(lat, lon, vegfar.Z), tile)
            self.assertLessEqual(props[-1], vegfar.RANK_MAX)


if __name__ == "__main__":
    unittest.main()
