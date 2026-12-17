"""Offline regressions for French landscape placement. No scenery downloads."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fast  # noqa: E402
import frlandscape as land  # noqa: E402
import mapgeom  # noqa: E402
import maprasters  # noqa: E402
import natural  # noqa: E402
import vegetation as veg  # noqa: E402

N, X, Y = 176, 10000., 5550000.
GRID = [X, Y, 1.]
BOUNDS = [X, Y - N, X + N, Y]


def shape(c0, r0, c1, r1):
    return [(c0, r0), (c1, r0), (c1, r1), (c0, r1), (c0, r0)]


def source(*features):
    """One part, any number of inner rings per test feature."""
    coords, rings, parts, kinds, classes, tags = [], [0], [0], [], [], []
    for kind, cls, tag, geometry in features:
        for ring in geometry:
            coords.extend([veg._to4326(X + c, Y - r) for c, r in ring])
            rings.append(len(coords))
        parts.append(len(rings) - 1)
        kinds.append(kind)
        classes.append(cls)
        tags.append(json.dumps(tag))
    return mapgeom.Features("test", np.arange(len(features)).astype(str), np.array(kinds, np.uint8),
                            np.arange(len(features)+1, dtype=np.int64), np.array(parts, np.int64),
                            np.array(rings, np.int64), np.array(coords, np.float64).reshape(-1, 2),
                            attrs={"class": np.array(classes, str), "tags": np.array(tags, str)})


class NativeCoverTest(unittest.TestCase):
    def setUp(self):
        self.mask = np.zeros((N, N), np.uint16)
        self.height = np.zeros((N, N), np.float32)
        self.road = np.full((N, N), 255, np.uint8)
        self.lc = np.full((N, N), 30, np.uint8)
        self.slope = np.zeros((1, 1), np.float32)

    def get(self, bounds=BOUNDS, occupied=()):
        out, reasons = fast._ef.landscape_cover(self.mask, self.road, self.height, self.lc, self.slope, N,
                                                np.array(occupied, np.float64).reshape(-1, 4), GRID, bounds, .8)
        self.assertEqual(reasons[0], sum(reasons[1:10]))
        self.assertEqual(reasons[9], len(out))
        self.assertEqual(len(np.unique(out[:, :2], axis=0)), len(out))
        self.assertTrue(np.all((out[:, 0] >= bounds[0]) & (out[:, 0] < bounds[2]) &
                               (out[:, 1] >= bounds[1]) & (out[:, 1] < bounds[3])))
        return out

    def test_bands_slope_support_and_reservations(self):
        road = np.zeros((N, N), np.uint8)
        road[:, 70:80] = 1
        self.road = fast._ef.landscape_bands(road, .8)
        self.assertEqual(self.road[52, 81], 16)
        self.slope[:] = .18
        roots = [[X + 83.5, Y - 81.5, 2.3, 4.0]]
        a = self.get(occupied=roots)
        self.assertTrue(np.array_equal(a, self.get(occupied=roots)))
        c, r = (a[:, 0] - X).astype(int), (Y - a[:, 1]).astype(int)
        self.assertTrue(np.all((c-83)**2 + (r-81)**2 > 7))
        self.assertFalse(road[r, c].any())
        close = self.road[r, c] <= 36
        self.assertGreater(int(close.sum()), 20)
        self.assertTrue(np.all(a[close, 5] == 2))
        self.assertTrue(np.all(a[close, 2] <= 1.1))
        self.assertTrue(np.any(a[~close, 2] > 1.45))
        self.assertFalse(np.any((self.road[r, c] <= 80) & (a[:, 5] == 1)))
        self.slope[:] = .93
        self.assertEqual(len(self.get()), 0)

    def test_fallback_is_not_a_new_meadow_or_a_mature_canopy(self):
        self.assertEqual(len(self.get()), 0)
        self.lc[:] = 10
        self.assertEqual(len(self.get()), 0)
        self.mask[:] = land.UNKNOWN | land.WOOD
        self.assertEqual(len(self.get()), 0)
        self.mask[:, :46] |= land.SCRUB
        self.slope[:] = -1.
        a = self.get()
        self.assertGreater(len(a), 30)
        self.assertTrue(np.all((a[:, 0] < X+46) & (a[:, 2] <= 1.1) & (a[:, 5] == 0)))

    def test_wood_edge_and_gap_need_local_support(self):
        self.lc[:] = 10
        self.height[:] = 8
        self.height[::7, :] = 0
        a = self.get()
        self.assertGreater(int((a[:, 4] == 8).sum()), 10)
        self.assertTrue(np.any(a[:, 5] == 1))
        self.height[45:120, 45:120] = 0
        self.mask[45:47, :] |= land.BLOCK
        self.mask[118:120, :] |= land.BLOCK
        a = self.get()
        self.assertFalse(np.any((a[:, 0] > X+62) & (a[:, 0] < X+102) &
                                (a[:, 1] < Y-62) & (a[:, 1] > Y-102)))

    def test_control_classes_win_over_mapped_patch(self):
        self.mask[:] = land.SCRUB
        for cls in (40, 60, 70, 80, 100):
            self.lc[:] = cls
            self.assertEqual(len(self.get()), 0)
        self.lc[:] = 20
        self.mask[:] = land.BLOCK
        self.assertEqual(len(self.get()), 0)
        self.mask[:] = land.PASTURE
        self.assertEqual(len(self.get()), 0)
        self.mask[:] = land.TOWN
        self.assertEqual(len(self.get()), 0)
        self.lc[:] = 50
        self.mask[:] |= land.PLANTED
        self.road[:] = 55
        a = self.get()
        self.assertGreater(len(a), 20)
        self.assertTrue(np.all((a[:, 4] == 9) & (a[:, 5] == 0)))

    def test_water_field_and_thicket_are_different_layers(self):
        self.mask[:56] |= land.WATER
        self.lc[:56] = 20
        self.mask[56:112] |= land.MARGIN
        self.mask[112:] |= land.HEDGE
        a = self.get()
        for layer in (4, 5, 6):
            self.assertTrue(np.any(a[:, 4] == layer), layer)
        self.assertTrue(np.any(a[:, 5] == 3))
        self.assertFalse(np.any((a[:, 5] == 1) & (a[:, 4] == 5)))

    def test_half_open_ownership_and_repeat_order(self):
        self.mask[:] = land.SCRUB
        left, right = [X, Y-N, X+88., Y], [X+88., Y-N, X+N, Y]
        a, b = self.get(left), self.get(right)
        self.assertTrue(np.array_equal(b, self.get(right)))
        self.assertTrue(np.array_equal(a, self.get(left)))
        self.assertFalse(set(map(tuple, a[:, :2])) & set(map(tuple, b[:, :2])))
        self.assertTrue(np.any(a[:, 0] >= X+86.))
        self.assertTrue(np.any(b[:, 0] < X+90.))

    def test_malformed_raster_raises_before_generation(self):
        self.lc = self.lc[:, 1:].copy()
        with self.assertRaises(ValueError):
            self.get()


class ClaimTest(unittest.TestCase):
    def setUp(self):
        self.chm = maprasters.Raster(np.zeros((N, N), np.uint8), "EPSG:3857", X, Y, 1., 1., 255)
        self.height = np.zeros((N, N), np.float32)
        self.road = np.zeros((N, N), bool)
        self.ex = np.zeros((N, N), bool)
        self.ground = np.zeros((N, N), np.uint8)
        self.builder = veg.Vegetation(None)
        self.builder.dem = True
        self.builder._slope = lambda x, y: np.zeros_like(x)
        self.lc = maprasters.Raster(np.full((2, 2), 30, np.uint8), "EPSG:4326", -.5, 45.0, 1., 1.)
        self.args = dict(chm=self.chm, hs=self.height, mx=X+.5+np.arange(N), my=Y-.5-np.arange(N),
                         latitude=44.5, lc=self.lc, road=self.road, excluded=self.ex, ground=self.ground,
                         lands=source(), roads=[], waters=[], land_use=source(), infrastructure=source(), mapped=None)

    def test_closed_hedge_area_open_line_and_tagged_polygon(self):
        feats = source((2, "hedge", {"area": "yes"}, [shape(0, 0, 22, 33)]),
                       (2, "hedge", {"area": "yes"}, [[(1, 1), (2, 22)]]),
                       (3, "hedge", {"area": "no"}, [shape(30, 42, 40, 80)]),
                       (3, "other", {"barrier": "hedge"}, [shape(80, 90, 120, 130)]))
        scrub, area, line = land._area_tags(feats, natural.classes(feats))
        self.assertFalse(scrub.any())
        self.assertEqual(area.tolist(), [True, False, False, True])
        self.assertEqual(line.tolist(), [False, True, True, False])

    def test_holes_gates_channels_paths_trees_and_exposed_stone(self):
        self.args.update(
            lands=source((3, "other", {"natural": "scrub"}, [shape(2, 2, 172, 172), shape(18, 18, 50, 50)])),
            infrastructure=source((1, "gate", {}, [[(63, 21)]]), (3, "parking", {}, [shape(60, 60, 90, 90)])),
            waters=[source((2, "stream", {}, [[(118, 0), (118, 176)]]))],
            mapped=(np.array([X + 45.]), np.array([Y - 85.])))
        self.ground[95:125] = natural.GROUND_ROCKY
        path = source((2, "cycleway", {}, [[(0, 142), (175, 142)]]))
        with (patch("roads.unbuilt", return_value=False),
              patch("roads.ground_parts", return_value=[path.lonlat]),
              patch("frpaths.profile", return_value=SimpleNamespace(width=5.4))):
            land.mask_paths(path, self.ex, self.chm)
        self.assertTrue(self.ex[138:146, 30].all())
        original = self.ex.copy()
        wild, _, state = land.prepare(self.builder, **self.args)
        self.assertTrue(np.array_equal(original, self.ex))
        self.assertFalse(wild[25, 25])
        self.assertTrue(wild[25, 60])
        self.assertFalse(state[0][25, 25] & land.SCRUB)
        self.assertTrue(state[0][85, 45] & land.BLOCK)
        it = land.additions(self.builder, state, self.chm, self.height, BOUNDS, [], 44.5)
        x, y = veg._to3857(it.lon, it.lat)
        c, r = x-X, Y-y
        self.assertGreater(len(it), 100)
        self.assertFalse(np.any((r > 18) & (r < 50) & (c > 18) & (c < 50)))
        self.assertFalse(np.any((r > 60) & (r < 90) & (c > 60) & (c < 90)))
        self.assertFalse(np.any((r > 95) & (r < 125)))
        self.assertFalse(np.any(abs(r-142) < 3.5))
        self.assertFalse(np.any(abs(c-118) < 1.5))
        self.assertFalse(np.any((c-63)**2 + (r-21)**2 < 8))
        self.assertTrue(np.all(it.source == natural.S_DERIVED))
        self.assertTrue(np.all(it.gsource == natural.S_PRIOR))
        self.assertTrue(np.all(it.hsource == natural.S_DEFAULT))

    def test_missing_infrastructure_does_not_mean_empty(self):
        self.args.update(infrastructure=None)
        _, _, state = land.prepare(self.builder, **self.args)
        self.assertTrue(np.all(state[0] & land.BLOCK))
        self.assertTrue(self.builder._tl.short)

    def test_authored_crop_and_lavender_reservations_survive_scrub_overlap(self):
        lu = source((3, "farmland", {}, [shape(0, 0, 35, 175)]),
                    (3, "meadow", {"crop": "lavender"}, [shape(35, 0, 70, 175)]),
                    (3, "orchard", {}, [shape(70, 0, 105, 175)]),
                    (3, "vineyard", {}, [shape(105, 0, 140, 175)]))
        paved, orchard, vines, sports = (np.zeros_like(self.ex) for _ in range(4))
        veg._farm_land_masks(lu, None, self.chm, paved, orchard, vines, sports)
        self.args.update(land_use=lu, excluded=veg._wild_exclusions(paved | orchard | vines | sports, lu, self.chm),
                         lands=source((3, "scrub", {}, [shape(0, 0, 175, 175)])))
        _, _, state = land.prepare(self.builder, **self.args)
        self.assertTrue((state[0][80, :140] & land.BLOCK).all())
        self.assertFalse((state[0][80, 141:] & land.BLOCK).any())
        self.assertTrue((state[0][80, :140] & land.SCRUB).all())

    def test_line_body_reserved_without_erasing_wider_area(self):
        self.args.update(lands=source((3, "scrub", {}, [shape(0, 0, 175, 175)])),
                         infrastructure=source((2, "hedge", {}, [[(0, 88), (175, 88)]])))
        wild, _, state = land.prepare(self.builder, **self.args)
        self.assertTrue(wild[87:89, :175].all())
        self.assertTrue((state[0][87:89, :175] & land.BLOCK).all())
        self.assertFalse((state[0][75, :175] & land.BLOCK).any())
        self.assertTrue((state[0][75, :175] & land.SCRUB).all())

    def test_missing_canopy_is_not_a_permanent_cache_hit_or_a_foreign_override(self):
        a, b = veg._to4326(X, Y-N)
        c, d = veg._to4326(X+N, Y)
        bounds = (a, b, c, d)
        absent = maprasters.Raster(np.full((N, N), 255, np.uint8), "EPSG:3857", X, Y, 1., 1., 255)
        layers = dict(canopy=None, landcover=self.lc, buildings=source(), roads=source(), water=source(),
                      land=source((3, "scrub", {}, [shape(10, 10, 160, 160)])),
                      land_use=source(), infrastructure=source())
        md = SimpleNamespace(cell=lambda *a, **kw: SimpleNamespace(bounds=bounds, layers=layers))
        b = veg.Vegetation(md)
        with (patch.object(veg, "FR_COVER", "dense"), patch.object(natural, "mapped_active", return_value=False),
              patch.object(land, "no_canopy", return_value=absent) as grid):
            with patch.object(veg, "french_cover", return_value=False):
                self.assertEqual(len(b._load(0, 0)), 0)
                grid.assert_not_called()
            with patch.object(veg, "french_cover", return_value=True):
                it = b._load(0, 0)
                self.assertTrue(b._tl.short)
                self.assertGreater(len(it), 0)
                self.assertTrue(np.all(it.kind == veg.KIND_BUSH))
                self.assertTrue(np.all(it.height <= 1.1))
                self.assertTrue(np.all(it.source == natural.S_DERIVED))

    def test_dry_cut_pockets_are_low_candidates_only(self):
        self.road[:, 76:90] = True
        self.ex |= self.road
        self.builder._slope = lambda x, y: np.full_like(x, .69)
        self.ground[:35] = natural.GROUND_ROCKY
        self.args.update(lands=source((3, "wetland", {}, [shape(0, 110, 176, 176)])))
        wild, _, state = land.prepare(self.builder, **self.args)
        pocket = (state[0] & land.POCKET) != 0
        self.assertTrue(wild[pocket].all())
        self.assertTrue(pocket[40:100, 72].all())
        self.assertFalse(pocket[:35].any() or pocket[110:].any())
        rows = land.additions(self.builder, state, self.chm, self.height, BOUNDS, [], 44.5)
        x, y = veg._to3857(rows.lon, rows.lat)
        c, r = (x-X).astype(int), (Y-y).astype(int)
        chosen = pocket[r, c]
        self.assertGreater(int(chosen.sum()), 45)
        self.assertTrue(np.all(rows.height[chosen] <= 1.15))
        self.assertTrue(np.all(rows.kind[chosen] == veg.KIND_BUSH))
        self.assertTrue(np.all(rows.group[chosen] == veg.G_FR_BANK))

    def test_cut_infill_keeps_measured_woodland_edge_beyond_clear_strip(self):
        self.road[:, 76:90] = True
        self.ex |= self.road
        self.height[:] = 5.
        self.lc.data[:] = 10
        self.builder._slope = lambda x, y: np.full_like(x, .60)
        wild, _, state = land.prepare(self.builder, **self.args)
        pocket = (state[0] & land.POCKET) != 0
        near = pocket & (state[1] <= 20)
        outer = pocket & ~near
        self.assertTrue(near.any() and outer.any())
        self.assertTrue(wild[near].all())
        self.assertFalse(wild[outer].any())
        self.assertTrue(wild[self.road].all())

    def test_meadow_allows_only_evidenced_roadside_with_all_claims_clear(self):
        self.road[:, 76:90] = True
        self.ex |= self.road
        self.ex[55:70] = True
        self.height[30:90] = 2.
        self.args.update(land_use=source((3, "meadow", {}, [shape(0, 0, N, N)])))
        _, _, state = land.prepare(self.builder, **self.args)
        p = state[0] & land.PASTURE
        self.assertTrue(p[5, 74] and p[140, 74])   # Open pasture, no woody cover.
        self.assertTrue(p[50, 32] and p[65, 74])   # Distant canopy and road access.
        self.assertFalse(p[50, 74])
        self.lc.data[:] = 10
        _, _, state = land.prepare(self.builder, **self.args)
        self.assertFalse(state[0][5, 74] & land.PASTURE)
        self.lc.data[:] = 30
        self.builder._slope = lambda x, y: np.full_like(x, .45)
        _, _, state = land.prepare(self.builder, **self.args)
        self.assertTrue(state[0][5, 74] & land.POCKET)
        self.assertFalse(state[0][65, 74] & land.POCKET)

    def test_wooded_park_is_not_an_open_lawn_or_a_private_garden(self):
        self.args.update(land_use=source((3, "park", {}, [shape(0, 0, N, N)]),
                                         (3, "garden", {}, [shape(0, 0, 20, N)]),
                                         (3, "residential", {}, [shape(20, 0, 40, N)])))
        self.road[:, 76:90] = True
        self.ex |= self.road
        self.ex[120:145] = True
        self.height[:150] = 6.
        self.lc.data[:] = 10
        wild, _, state = land.prepare(self.builder, **self.args)
        green = (state[0] & land.PLANTED) != 0
        self.assertFalse(green[:, :40].any() or green[150:].any() or green[120:145].any())
        self.assertTrue(green[50, 74] and wild[50, 74])  # low only
        self.assertTrue(green[50, 60] and not wild[50, 60])
        self.assertTrue(wild[50, 30] and wild[50, 10])
        self.lc.data[:] = 30
        wild, _, state = land.prepare(self.builder, **self.args)
        self.assertFalse((state[0] & land.PLANTED).any())
        self.assertTrue(wild.all())
