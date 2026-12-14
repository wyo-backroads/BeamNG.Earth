import threading
import unittest
from types import SimpleNamespace

import numpy as np

import farmrelief_mask as fm
import farmrelief
import geodesy
import mapgeom


FRAME = geodesy.EnuFrame(47.40653, 5.07927)


def lonlat(points):
    x, y = np.asarray(points, np.float64).T
    lat, lon, _ = FRAME.enu_to_geodetic(x, y, 0.)
    return np.column_stack((lon, lat))


def tile(origin, square, n):
    x, y = np.meshgrid(origin[0] + np.arange(n) * square, origin[1] + np.arange(n) * square)
    return FRAME.enu_to_geodetic(x, y, np.zeros(x.shape))[:2]


class FarmReliefMaskTest(unittest.TestCase):
    def test_managed_ground_inside_a_regional_crop_keeps_its_own_height(self):
        def rect(l, b, r, t):
            return lonlat([(l, b), (r, b), (r, t), (l, t), (l, b)])

        land = mapgeom.build("land_use", np.array(["farm", "launch", "grass"]), [
            (mapgeom.POLYGON, [[rect(-90, -90, 90, 90)]]),
            (mapgeom.POLYGON, [[rect(-42, -40, 10, 30), rect(-30, -28, -5, 19)]]),
            (mapgeom.POLYGON, [[rect(25, -30, 45, 30)]])])
        land.attrs = {"class": np.array(["farmland", "pitch", "meadow"]),
                      "tags": np.array(['{"source":"CORINE Land Cover"}', '{"sport":"free_flying"}', '{}'])}
        land.clipped = np.array([True, True, False])
        origin, square = (-60., -60.), 2.
        lat, lon = tile(origin, square, 60)
        cover = np.full(lat.shape, 40, np.uint8)
        blocked = fm.blocked(FRAME, lat, lon, None, origin=origin, square=square,
                             classes=cover, land=[land], road_layers=[])
        bump = farmrelief.offset(FRAME, lat, lon, [land], cover, blocked, origin=origin, square=square)
        self.assertFalse(bump[11:43, 10:14].any(), "no crest through a draped pitch")
        self.assertFalse(bump[16:44, 44:51].any(), "a meadow keeps its grade")
        self.assertGreater(abs(bump[24:33, 20:24]).max(), .06, "the farm in the hole is retained")
        self.assertGreater(abs(bump[51:55]).max(), .06, "normal cropland still has relief")

    def test_tracks_and_wider_access_roads_use_cached_geometry(self):
        fs = mapgeom.build("roads", np.array(["track", "access"]), [
            (mapgeom.LINE, [[lonlat([(-40, 0), (40, 0)])]]),
            (mapgeom.LINE, [[lonlat([(-40, 30), (40, 30)])]]),
        ])
        fs.attrs = {"class": np.array(["track", "service"]), "osm_width": np.array(["", "20"])}
        origin, square = (-20., -20.), 2.
        lat, lon = tile(origin, square, 35)
        md = SimpleNamespace(_mem_lock=threading.Lock(), _mem={})
        self.assertIsNone(fm.blocked(FRAME, lat, lon, md, origin=origin, square=square))
        for key in fm.road_keys(lat, lon):
            md._mem[str(key), "roads"] = (fs, None, 0)
        mask = fm.blocked(FRAME, lat, lon, md, origin=origin, square=square)
        self.assertTrue(mask[7, 10], "track and its shoulder are clear")
        self.assertFalse(mask[4, 10])
        self.assertTrue(mask[18, 10], "the mapped access width is preserved")
        self.assertFalse(mask[16, 10], "outside the service road and track buffers")
        shifted = (-12., -20.)
        la, lo = tile(shifted, square, 35)
        other = fm.blocked(FRAME, la, lo, None, origin=shifted, square=square, road_layers=[fs])
        np.testing.assert_array_equal(mask[:, 4:], other[:, :-4])

    def test_missing_roads_are_distinct_from_complete_empty_roads(self):
        origin = (0., 0.)
        lat, lon = tile(origin, 1., 32)
        self.assertIsNone(fm.blocked(FRAME, lat, lon, None, origin=origin, square=1.))
        self.assertIsNone(fm.blocked(FRAME, lat, lon, None, origin=origin, square=1., road_layers=[None]))
        self.assertFalse(fm.blocked(FRAME, lat, lon, None, origin=origin, square=1., road_layers=[]).any())

    def test_parking_holes_and_water_keep_the_exact_map_shape(self):
        def ring(a, b, c, d):
            return lonlat([(a, b), (c, b), (c, d), (a, d), (a, b)])

        land = mapgeom.build("land_use", np.array(["lot"]), [
            (mapgeom.POLYGON, [[ring(4, 4, 24, 24), ring(8, 8, 18, 18)]])
        ])
        land.attrs = {"class": np.array(["parking"])}
        water = mapgeom.build("water", np.array(["pond"]), [(mapgeom.POLYGON, [[ring(23, 23, 30, 30)]])])
        origin = (0., 0.)
        lat, lon = tile(origin, 1., 32)
        classes = np.full(lat.shape, 40, np.uint8)
        classes[1, 5:8] = (10, 50, 80)
        mask = fm.blocked(FRAME, lat, lon, None, origin=origin, square=1., classes=classes,
                          land=[land, water], road_layers=[])
        self.assertTrue(mask[6, 6])
        self.assertFalse(mask[12, 12], "the explicitly mapped hole stays open")
        self.assertTrue(mask[27, 27], "mapped water wins over the coarse crop classification")
        self.assertTrue(mask[1, 5:8].all(), "woodland, built ground and water are always excluded")


if __name__ == "__main__":
    unittest.main()
