"""Enhanced French vegetation. Exercise actual kernel entry points without a map download."""
import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import natural  # noqa: E402
import vegetation as v  # noqa: E402


def mixed(n):
    i = np.arange(n)
    f = np.zeros(n, np.float32)
    it = v.Items(i.astype(float), np.zeros(n), f + 1., f + .5, np.zeros(n, np.uint8),
                 np.full(n, v.G_PINE, np.uint8), i.astype(np.float32) / n, f, f + 1.)
    it.group[-4:] = [v.G_VINE_ROW, v.G_FR_BANK, v.G_FR_SCREEN, v.G_OAK]
    it.kind[-3:-1] = v.KIND_BUSH
    v._sourced(it, natural.S_MEASURED)
    it.source[-1] = natural.S_MAPPED
    return it


class CoverTest(unittest.TestCase):
    def setUp(self):
        for p in [patch.object(v.vegoverhaul, "ON", True), patch.object(v, "FR_COVER", "scatter"),
                  patch.object(v, "french_cover", return_value=True), patch.object(natural, "FR_MAPPED", True)]:
            p.start()
            self.addCleanup(p.stop)

    def test_cap_after_grade_and_stable_priority(self):
        it = mixed(19500)
        kept = set()
        for profile, limit in v.FR_LIMITS.items():
            with patch.object(v, "FR_COVER", profile):
                stages = {}
                got, e, n, z = v._fit_tile(None, it, it.lon % 180, it.lon // 180, (44., 3.),
                                            lambda a, b: a, lambda a, b: (b < 1000) * 3., None,
                                            lambda label, part: stages.update({label: len(part)}))
                self.assertEqual(stages, dict(dry=19500, supported=18500, retained=limit))
                self.assertTrue(kept.issubset(got.lon))
                self.assertTrue({19496, 19497, 19498, 19499}.issubset(got.lon))
                self.assertTrue((np.diff(got.lon) > 0).all())
                kept = set(got.lon)

    def test_incidental_shrub_on_trunk_does_not_erase_field_or_clump(self):
        it = mixed(6)
        it.group[:] = [v.G_OAK, v.G_SHRUB, v.G_SHRUB, v.G_VINE_ROW, v.G_FR_BANK, v.G_CONIFER_CLUMP]
        it.kind[:] = [v.KIND_TREE, v.KIND_BUSH, v.KIND_BUSH, v.KIND_BUSH, v.KIND_BUSH, v.KIND_TREE]
        x = np.array([0., .01, .3, .02, 1., 1.])
        got = v._fit_tile(None, it, x, x*0., (45., 2.), lambda a, b: b*0., None, None)[0]
        self.assertEqual(list(got.lon), [0, 2, 3, 4, 5])

    def test_root_contact_requires_dry_bank_soil(self):
        it = mixed(4)
        fr = SimpleNamespace(enu_to_geodetic=lambda x, y, z: (x, y, z))
        def survivors(wet=False, rough=False, change=2.):
            sea = SimpleNamespace(water=lambda a, b: (np.full(len(a), wet),))
            return v._fit_tile(fr, it, it.lon, it.lat, (44., 3.),
                               lambda a, b: a * rough, lambda a, b: np.full(len(a), change), sea)[0].group.tolist()
        self.assertEqual(survivors(), [v.G_FR_BANK])
        self.assertEqual(survivors(wet=True), [])
        self.assertEqual(survivors(rough=True), [])
        self.assertEqual(survivors(change=8.), [v.G_FR_BANK])
        self.assertEqual(survivors(change=-5.), [])
        self.assertEqual(survivors(change=15.), [])

    def test_cache_profiles_and_foreign_control(self):
        with patch.object(natural, "TREES", False):
            self.assertTrue(natural.mapped_active(44., 3.))
            with patch.object(v, "french_cover", return_value=False):
                self.assertFalse(natural.mapped_active(51., 11.))
            with tempfile.TemporaryDirectory() as path:
                veg = v.Vegetation(SimpleNamespace(versions=lambda: ("fixture",)), path)
                def key(active):
                    with patch.object(natural, 'FR_MAPPED', active):
                        return veg._path(8400, 5500)
                self.assertNotEqual(key(True), key(False))
                self.assertEqual(key(True), key(True))

    def test_disk_round_trip_and_worker_keys(self):
        import blockworker
        import geotiles
        import revisit

        md = SimpleNamespace(versions=lambda: ("fixture",))
        keys = []
        gx, gy = geotiles.tile_of(46., 2.)
        self.assertFalse(revisit.keyed_env("BNE_FR_COVER"))
        self.assertFalse(revisit.keyed_env("BNE_FR_MAPPED_TREES"))
        with (tempfile.TemporaryDirectory() as path,
              patch.object(blockworker, "_s", SimpleNamespace(md=md, cache_dir=path, veg=v.Vegetation(md, path))),
              patch.object(blockworker, "_md_versions", return_value=("md",)),
              patch.object(blockworker, "_ground_rules", return_value=()),
              patch.object(revisit, "ON", True), patch.object(revisit, "load", return_value=None) as load,
              patch.object(blockworker, "_veg_geo", return_value=None)):
            for mode, active, count in (("scatter", False, 20), ("scatter", True, 40),
                                        ("full", True, 80), ("scatter", False, 20)):
                with patch.object(v, "FR_COVER", mode), patch.object(natural, "FR_MAPPED", active):
                    blockworker.veg_geo(1, 46., 2., 15, int(gx), int(gy), ".", "vfs", True)
                    keys.append(load.call_args.args[2])
                    cold = v.Vegetation(md, path)
                    data = mixed(count)
                    with patch.object(cold, "_build", return_value=data) as build:
                        one = cold.cell((14, 8283, 5800))
                        self.assertEqual(build.call_count, int(len(keys) < 4))
                    warm = v.Vegetation(md, path)
                    with patch.object(warm, "_build", side_effect=AssertionError("uncached")):
                        two = warm.cell((14, 8283, 5800))
                    self.assertEqual(len(two), count)
                    self.assertEqual(one.rs, two.rs)
                    for field in v.Items.__dataclass_fields__:
                        np.testing.assert_array_equal(getattr(one, field), getattr(two, field))
        self.assertEqual(keys[0], keys[-1])
        self.assertEqual(len(set(keys)), 3)

    def test_one_join_matches_previous_pairwise_joins(self):
        parts = [mixed(n) for n in (30, 498, 6, 1123)]
        for missing in (False, True):
            if missing:
                parts[2].source = None
            expected = parts[0]
            for part in parts[1:]:
                expected = v._concat(expected, part)
            got = v._concat_all(parts)
            for field in vars(expected):
                np.testing.assert_array_equal(getattr(expected, field), getattr(got, field))

    def test_teleport_retirement_and_concurrent_single_builder(self):
        veg = v.Vegetation(None)
        calls = []
        release = threading.Event()
        def build(x, y, *, folder):
            calls.append(x)
            release.wait(1.)
            return x
        veg._load = build
        with ThreadPoolExecutor(4) as pool:
            work = [pool.submit(veg.cell, (14, 0, 1)) for _ in range(8)]
            release.set()
            self.assertEqual([w.result() for w in work], [0]*8)
        self.assertEqual(len(calls), 1)
        for i in range(1000):
            veg.cell((14, i, 1))
        self.assertEqual(len(veg._cell_locks), 0)
        self.assertEqual(len(veg._mem), v.MEM_CELLS)
        veg._path = lambda x, y, *, folder: __file__
        for i in range(2*v.DISK_HINTS):
            self.assertTrue(veg.ready((14, i, 2)))
        self.assertEqual(len(veg._on_disk), v.DISK_HINTS)

    def test_curb_and_canopy_deduplication(self):
        grid = np.zeros((25, 25), np.uint8)
        road = grid.copy()
        road[5, 5] = 1
        road[15, 15] = 1
        push = np.zeros((3, 25, 25), np.float32)
        push[0, 5, 5], push[0, 15, 15] = 2., 4.
        trees = np.array([[5.5, 19.5], [7.6, 19.5], [15.5, 9.5]])
        f, u = np.zeros(0, np.float32), np.zeros(0, np.uint8)
        stats = {}
        got = natural.require().natural_trees(
            trees, np.zeros(3, np.uint8), np.full(3, 7, np.float32), np.full(3, 4, np.float32),
            np.full(3, np.nan, np.float32), trees[:0], np.array([0], np.int64), u, f, f,
            grid.astype(np.float32), grid, road, grid, push, [0., 25., 1., 1.], [0., 0., 25., 25.],
            trees[1:].copy(), 1., [6., 1.5, 3., 2., .5], [natural.DEFAULT_H[s] for s in natural.SPECIES], audit=stats)
        self.assertEqual(list(got[0]), [7.5])
        self.assertEqual(list(got[-1]), [False, True])
        self.assertEqual((stats['moved'], stats['max_move_cm'],
                          stats['duplicate_stem'], stats['excess_move']), (1, 200, 1, 1))


if __name__ == "__main__":
    unittest.main()
