"""Relief stays continuous when terrain generation switches from full blocks to new chunks."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import farmheight
import geodesy
import heightmap
import mapcells
import mapgeom
import revisit


class FieldHeightsTest(unittest.TestCase):
    def setUp(self):
        self.frame = geodesy.EnuFrame(47.40692, 5.08173)
        x = np.array([-350., 350., 350., -350., -350.])
        y = np.array([-350., -350., 350., 350., -350.])
        lat, lon, _ = self.frame.enu_to_geodetic(x, y, 0.)
        ring = np.column_stack((lon, lat))
        field = mapgeom.build("land_use", np.array(["field"]), [(mapgeom.POLYGON, [[ring]])])
        field.attrs["class"] = np.array(["farmland"])
        self.surveys = SimpleNamespace(
            lots=lambda lat, lon, waiting: [field], roads=lambda lat, lon, waiting: ([None], True), md=None,
            classes=lambda lat, lon, waiting: (np.full(lat.shape, 40, np.uint8), True),
        )

    def test_cold_and_incremental_heights_match_on_both_resolutions(self):
        side = heightmap.CHUNK
        for square in (1., 2.):
            with self.subTest(square=square), patch.object(heightmap, "SQUARE", square):
                whole = farmheight.FieldHeights(self.frame, self.surveys, 0., 0., 2 * side)
                x = whole.x0 + square * np.arange(whole.size, dtype=np.float64)
                y = whole.y0 + square * np.arange(whole.size, dtype=np.float64)
                lat, lon = farmheight._coords(self.frame, x, y)
                initial = np.full(lat.shape, 100., np.float64)
                cold = whole.add(lat, lon, initial)
                self.assertGreater(float(cold.max()), 100.04)
                self.assertTrue(np.all(initial == 100.))
                chunks = np.s_[:side, side:]
                lats, lons = lat[chunks].ravel(), lon[chunks].ravel()
                warm = farmheight.FieldHeights(self.frame, self.surveys, 0., 0., 2 * side)
                hot = warm.add(lats, lons, np.full(lats.shape, 100., np.float64))
                np.testing.assert_array_equal(hot.reshape(side, side), cold[chunks])
                self.assertEqual(warm.incomplete, set())

    def test_missing_cover_defers_and_discards_only_affected_chunks(self):
        cell = mapcells.cell_of(47.40692, 5.08173)

        def pending_cover(lat, lon, waiting):
            waiting.add((cell, 'landcover'))
            return None, False

        self.surveys.classes = pending_cover
        side = heightmap.CHUNK
        heights = farmheight.FieldHeights(self.frame, self.surveys, 0., 0., 2 * side)
        x = np.arange(side, dtype=np.float64) * heightmap.SQUARE
        lat, lon = farmheight._coords(self.frame, x, x)
        original = np.ones(side * side)
        with revisit.scope() as build:
            self.assertIs(heights.add(lat.ravel(), lon.ravel(), original), original)
            self.assertFalse(build.complete)
        self.assertEqual(heights.incomplete, {(0, 0)})
        self.assertEqual(heights.waiting, {(cell, 'landcover')})

        cache = heightmap.ChunkCache()
        cache.put((0, 0), original)
        cache.put((-1, 0), original)
        cache.discard(heights.incomplete)
        self.assertIsNone(cache.get((0, 0)))
        self.assertIs(cache.get((-1, 0)), original)

    def test_coarse_terrain_file_preserves_shallow_furrows(self):
        with TemporaryDirectory() as directory, patch.object(heightmap, 'SQUARE', 2.):
            size = 128
            centre = (0., 0.)
            field = farmheight.FieldHeights(self.frame, self.surveys, *centre, size)
            path = Path(directory)
            q = 1 / 256

            def bake(name, relief):
                keep = {}

                def elevation(lat, lon):
                    base = np.full(lat.shape, 100., np.float64)
                    return field.add(lat, lon, base) if relief else base

                info = heightmap.generate(self.frame, elevation, str(path / f'{name}.png'), *centre,
                                          q=q, size=size, keep=keep)
                target = path / f'{name}.ter'
                heightmap.write_ter(str(target), keep['qgrid'], np.zeros((size, size), np.uint8), ['dirt'])
                samples = np.frombuffer(target.read_bytes(), '<u2', size * size, 5).reshape((size, size))
                return info['zBase'] + q * samples

            displacement = bake('furrows', True) - bake('flat', False)
            # Each terrain file quantizes its height samples before their difference is measured.
            self.assertAlmostEqual(float(np.ptp(displacement)), .16, delta=2 * q)
            self.assertLess(float(np.abs(np.diff(displacement, axis=0)).max()) / 2., .075)


if __name__ == "__main__":
    unittest.main()
