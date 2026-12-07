"""Offline IGN tower measurements. Run with numpy, scipy and pyproj installed."""

from email.message import Message
import io
import unittest
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

import numpy as np

from tools import fr_cathedral_lidar as lidar


X, Y = 337830.0, 6275950.0


def ring(left, bottom, right, top):
    xy = ((X + left, Y + bottom), (X + right, Y + bottom),
          (X + right, Y + top), (X + left, Y + top))
    return [lidar._WGS84.transform(x, y) for x, y in xy]


def grid(bounds):
    height, width = lidar._shape(bounds)
    left, _, _, top = bounds
    x = left - X + lidar.CELL_M * (np.arange(width) + 0.5)
    y = top - Y - lidar.CELL_M * (np.arange(height) + 0.5)
    return np.meshgrid(x, y)


class CathedralLidarTest(unittest.TestCase):
    def test_tower_measurement_respects_holes_and_rejects_isolated_peaks(self):
        def survey(bounds):
            x, y = grid(bounds)
            z = np.full(x.shape, 28.0)
            for cx, cy, peak in ((11, 9, 80), (11, 24, 78), (40, 25, 140), (47, 16, 43)):
                d = np.hypot(x - cx, y - cy)
                z = np.maximum(z, np.where(d <= 4, peak - 6 * d, 0))
            spike = np.argmin(np.hypot(x - 24, y - 13))
            z.flat[spike] = 211
            return z

        result = lidar.measure([[ring(0, 0, 52, 33), ring(33, 18, 47, 32)]], fetch=survey)
        self.assertEqual(result["roof_m"], 28)
        self.assertEqual(len(result["towers"]), 2)
        for tower, expected in zip(result["towers"], [(11, 9, 80), (11, 24, 78)]):
            x, y = lidar._LAMBERT.transform(tower["lon"], tower["lat"])
            self.assertAlmostEqual(x - X, expected[0], delta=0.6)
            self.assertAlmostEqual(y - Y, expected[1], delta=0.6)
            self.assertAlmostEqual(tower["peak_m"], expected[2], delta=3)
            self.assertGreater(tower["half_width_m"], 1.5)

    def test_valid_low_roof_and_missing_coverage_are_distinct(self):
        polygons = [[ring(0, 0, 50, 25)]]

        def incomplete(bounds):
            x, _ = grid(bounds)
            return np.where(x < 25, 22.0, -9999.0)

        self.assertIsNone(lidar.measure(polygons, fetch=incomplete))
        self.assertEqual(lidar.measure(polygons, fetch=lambda b: np.full(lidar._shape(b), 22.0)),
                         {"roof_m": 22.0, "towers": []})

    def test_wms_reads_exact_number_of_little_endian_cells(self):
        payload = np.array([[20.5, -9999.0], [27.0, 35.25]], dtype="<f4")

        def response(data):
            stream = io.BytesIO(data)
            stream.headers = Message()
            stream.headers["Content-Type"] = "image/x-bil;bits=32"
            return stream

        with patch.object(lidar, "_wait_for_request"), patch.object(lidar, "urlopen") as open_url:
            open_url.return_value = response(payload.tobytes())
            np.testing.assert_array_equal(lidar.fetch_raster((0, 0, 1, 1)), payload)
            query = parse_qs(urlsplit(open_url.call_args.args[0].full_url).query)
            self.assertEqual(query["CRS"], ["EPSG:2154"])
            self.assertEqual(query["LAYERS"], [lidar.LAYER])
            open_url.return_value = response(payload.tobytes()[:-1])
            with self.assertRaisesRegex(ValueError, "unexpected length"):
                lidar.fetch_raster((0, 0, 1, 1))


if __name__ == "__main__":
    unittest.main()
