"""Native vegetation rules on a fixed world grid, using the maps distributed with the overhaul."""
import hashlib
import os
import sys
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import climate  # noqa: E402
import ecoregion  # noqa: E402
import fast  # noqa: E402
import leaftype  # noqa: E402
import treegenus  # noqa: E402
import vegetation as veg  # noqa: E402

# (lat0, lat1, lon0, lon1, step in degrees): the world's climates, then the regions the rules are for
BOXES = ((-58, 72, -180, 180, 2.0), (35, 70, -10, 40, 0.5), (30, 45, 128, 146, 0.5), (25, 50, -125, -70, 0.5),
         (36, 44, -10, 4, 0.2), (-23, 23, -180, 180, 3.0), (-45, -20, 110, 155, 1.5), (-55, -30, -75, -55, 1.5))
GROUPS_IN = (0, 0, 0, 1, 1, 1, 2, 4, 5, 6, 7, 9, 10, 11, 26, 27, 28, 29, 30)     # the regional() groups and the rest
LAND_COVER = (10, 10, 10, 20, 30, 40, 50, 60, 80, 90, 95, 100)
UPDATE = os.environ.get("BNGE_UPDATE_GOLDEN") == "1"

# Fixture uses shipped LC100 and ForestPaths data with raw RESOLVE ecoregions.
GOLDEN = {
    'coast_palms': '|u1[92244]:1be1013fff3e0a6d0e4832ee',
    'conifer_odds': '<f8[92244]:255671c2fe0b3db2b82c99d7',
    'conifer_odds is_tree': '<f8[92244]:7665ef191582bc0a6b067927',
    'conifer_odds no trees': '<f8[92244]:865d7873ca7a522cfc5463be',
    'conifer_share': '<f8[92244]:55dc4b01b778beee05d79ceb',
    'conifer_share 10': '<f8[10]:d977ed7b22239f067707ab55',
    'conifer_share north=False': '<f8[92244]:3acf751436f561f3b3416c8b',
    'open_groups': '|u1[92244]:b335f0991877dafef2158b52',
    'species_groups elev=False stand=True alt=False': '|u1[92244]:10973c96170afdeb54b0896b',
    'species_groups elev=True stand=False alt=True': '|u1[92244]:9cee189f50897863bd29293f',
    'species_groups elev=True stand=True alt=True': '|u1[92244]:480822b339228aef67875329',
    'species_groups subset 1': '|u1[1]:58f7b0780592032e4d8602a3',
    'species_groups subset 300': '|u1[300]:6b33e5410b908ff9f766dc9f',
    'species_groups subset 63': '|u1[63]:7129e922d6a341252dba36ce',
    'species_groups subset 64': '|u1[64]:3a226d84002e39b26d7d4d18',
    'species_groups subset 65': '|u1[65]:4e46134050427ffedce15d45',
    'species_groups subset 7': '|u1[7]:0e8e9ac5ffbf5fe3a6e76931',
    'veteran_oaks': '|u1[92244]:252d6b95fe9482553ed9dafa',
}


def _u(seed, n):
    """n hashed floats in [0, 1) (splitmix64 of the index and the seed): the same on every machine and numpy."""
    with np.errstate(over="ignore"):
        z = np.arange(n, dtype=np.uint64) + np.uint64(seed) * np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
    return (z >> np.uint64(11)).astype(np.float64) / float(1 << 53)


def _pick(seed, n, values):
    v = np.asarray(values)
    return v[np.minimum((_u(seed, n) * len(v)).astype(np.int64), len(v) - 1)]


def _points():
    la, lo = [], []
    for a0, a1, o0, o1, st in BOXES:
        A, B = np.meshgrid(np.arange(a0, a1, st, dtype=np.float64), np.arange(o0, o1, st, dtype=np.float64),
                           indexing="ij")
        la.append(A.ravel())
        lo.append(B.ravel())
    return np.concatenate(la), np.concatenate(lo)


def _trees(seed, per_point=3):
    """The world's trees: per point, per_point trees with groups, heights, land cover and hashes (the same kinds of
    values the tiles pass)."""
    la, lo = _points()
    lat, lon = np.repeat(la, per_point), np.repeat(lo, per_point)
    n = len(lat)
    s = seed * 100
    group = _pick(s + 1, n, GROUPS_IN).astype(np.uint8)
    height = (1.0 + 34.0 * _u(s + 2, n)).astype(np.float32).astype(np.float64)
    lcls = _pick(s + 3, n, LAND_COVER).astype(np.uint8)
    h = [_u(s + 10 + k, n) for k in range(6)]
    return lat, lon, group, height, lcls, h


def _species_args(lat, lon, group, height, lcls, h, elev_on, stand_on, alt_on):
    n = len(lat)
    eco = ecoregion.eco_many(lat, lon).astype(np.int64)
    elevation = -5.0 + 2605.0 * _u(n + 7, n) if elev_on else np.zeros(n)
    eurasia = veg._in_box(lat, lon, (23.5, -25., 75., 180.))
    genera = veg._on_grid(treegenus.shares, lat, lon) if eurasia.any() else np.full((n, 7), np.nan)
    leaf = veg._on_grid(leaftype.conifer_share, lat, lon)
    evergreen = np.nan_to_num(veg._on_grid(leaftype.evergreen_broad_share, lat, lon), nan=0.0)
    return (group, height, lat, lon, lcls, climate.koppen_many(lat, lon).astype(np.int64), elevation, elev_on,
            *h[:4], h[4] if alt_on else h[2], h[5] if stand_on else None, eco, eco,
            ecoregion.biome_of(eco).astype(np.int64), ecoregion.realm_of(eco).astype(np.int64),
            leaf, genera, evergreen, veg._species_ecoregion_ids(), veg._sea_within)


def _conifer_share(lat, lon, north=True):
    lat, lon = np.asarray(lat, np.float64), np.asarray(lon, np.float64)
    la, lo = lat.ravel(), lon.ravel()
    m = np.ascontiguousarray(veg._on_grid(leaftype.conifer_share, la, lo), np.float64)
    eco = np.ascontiguousarray(ecoregion.eco_many(la, lo), np.int64) if north else None
    return fast._ef.conifer_share(m, la, lo, eco, veg._species_ecoregion_ids()[0]).reshape(lat.shape)


def _digest(a):
    a = np.ascontiguousarray(a)
    return f"{a.dtype.str}{list(a.shape)}:" + hashlib.sha256(a.tobytes()).hexdigest()[:24]


class SpeciesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not hasattr(fast._ef, "species_groups"):
            raise unittest.SkipTest("requires a local native rebuild with the optional vegetation kernels")
        bundled_maps = patch.object(leaftype, "PATHS", (leaftype.PATH,))
        bundled_maps.start()
        cls.addClassCleanup(bundled_maps.stop)
        cls.seen = {}

    @classmethod
    def tearDownClass(cls):
        if UPDATE:
            print("\nGOLDEN = {")
            for k in sorted(cls.seen):
                print(f"    {k!r}: {cls.seen[k]!r},")
            print("}")

    def check(self, name, out):
        d = _digest(out)
        self.seen[name] = d
        if not UPDATE:
            self.assertEqual(d, GOLDEN.get(name), f"{name}: another output (a changed rule: see the module's notes)")

    def test_species_groups_world_grid(self):
        lat, lon, group, height, lcls, h = _trees(1)
        for elev_on, stand_on, alt_on in ((True, True, True), (False, True, False), (True, False, True)):
            args = _species_args(lat, lon, group, height, lcls, h, elev_on, stand_on, alt_on)
            out = fast._ef.species_groups(*args)
            self.assertEqual(out.dtype, np.uint8)
            self.assertGreater(len(np.unique(out)), 20, "the grid reaches many of the species")
            self.check(f"species_groups elev={elev_on} stand={stand_on} alt={alt_on}", out)

    def test_species_groups_small_subsets(self):
        """under the 64-point grid of _on_grid (its points read unquantized), and a few sizes over it."""
        lat, lon, group, height, lcls, h = _trees(2, per_point=1)
        for n in (1, 7, 63, 64, 65, 300):
            idx = np.argsort(_u(500 + n, lat.size), kind="stable")[:n]
            sub = [a[idx] for a in (lat, lon, group, height, lcls)]
            args = _species_args(*sub, [x[idx] for x in h], True, True, True)
            self.check(f"species_groups subset {n}", fast._ef.species_groups(*args))

    def test_conifer_odds(self):
        lat, lon, group, height, lcls, h = _trees(3)
        share = _conifer_share(lat, lon)
        self.check("conifer_odds is_tree", fast._ef.conifer_odds(share, height, h[0] < 0.8))
        self.check("conifer_odds", fast._ef.conifer_odds(share, height))
        self.check("conifer_odds no trees", fast._ef.conifer_odds(share, height, np.zeros(lat.size, bool)))

    def test_conifer_share(self):
        """vegetation._conifer_share: the leaf type map read here, the rule (the coarse share, the north factor) the
        kernel's (species.rs conifer_share_at); under 64 points read off the grid."""
        lat, lon, *_ = _trees(3)
        self.check("conifer_share", _conifer_share(lat, lon))
        self.check("conifer_share north=False", _conifer_share(lat, lon, north=False))
        self.check("conifer_share 10", _conifer_share(lat[:10] * 1.0 + 0.123, lon[:10] + 0.456))
        self.assertEqual(np.shape(_conifer_share(50.0, 20.0)), (), "a point: a scalar")

    def test_veteran_oaks_and_open_groups(self):
        lat, lon, group, height, lcls, h = _trees(4)
        group = np.where(h[1] < 0.5, 27, veg.G_DECIDUOUS).astype(np.uint8)
        self.check("veteran_oaks", fast._ef.veteran_oaks(group, height, lat, lcls, h[2], h[3]))
        self.check("open_groups", fast._ef.open_groups(group, h[4] < 0.3))

    def test_coast_palms(self):
        lat, lon, group, height, lcls, h = _trees(6)
        group = np.where(h[2] < 0.5, veg.G_DECIDUOUS, veg.G_TROPICAL).astype(np.uint8)
        self.check("coast_palms", fast._ef.coast_palms(group, lat, lon, lcls, h[1] < 0.2, h[3], climate.koppen_many))

    def test_coast_callback_requires_a_value_for_each_tree(self):
        def empty_climate(lat, lon):
            return np.empty(0, np.int64)

        with self.assertRaisesRegex(ValueError, "callback returned a wrong length"):
            fast._ef.coast_palms(np.array([0], np.uint8), np.array([0.]), np.array([0.]),
                                 np.array([10], np.uint8), np.array([True]), np.array([0.]), empty_climate)

    def test_shrub_shapes_follow_climate_and_understory(self):
        group = np.array([2, 2, 2, 2, 2, 7, 9, 2], np.uint8)
        n = len(group)
        out = fast._ef.shrub_groups(
            group, np.ones(n, np.float32), np.array([43., 65., -12., 46., -12., 30., 30., 40.]),
            np.array([5., 24., -60., 5., -60., -110., -110., 20.]), np.full(n, 20, np.uint8),
            np.array([8, 29, 1, 15, 1, 4, 4, 7], np.int64),
            np.array([True, False, False, False, False, False, False, False]), np.zeros(n), np.zeros(n),
            np.array([True, False, False, True, True, False, False, False]),
        )
        self.assertEqual(out.tolist(), [37, 38, 39, 40, 54, 55, 9, 7])

    def test_inputs_are_fixed(self):
        # (the hashes themselves: a change here, not in the rules, would move every digest above)
        self.assertEqual(_digest(_u(1, 1000)), "<f8[1000]:" + GOLDEN_U)


GOLDEN_U = 'c7c35df565d046261d90238b'


if __name__ == "__main__":
    unittest.main()
