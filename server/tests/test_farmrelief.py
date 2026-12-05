"""Physical French farm relief uses the terrain lattice and stays out of mapped openings."""
import unittest

import numpy as np

import farmrelief
import geodesy
import mapgeom


class FarmReliefTest(unittest.TestCase):
    def setUp(self):
        self.frame = geodesy.EnuFrame(47.40653, 5.07927)

    def rect(self, x0, y0, x1, y1):
        lat, lon, _ = self.frame.enu_to_geodetic(np.array([x0, x1, x1, x0, x0]),
                                                  np.array([y0, y0, y1, y1, y0]), 0.)
        return np.column_stack((lon, lat))

    @staticmethod
    def features(geometries, kinds, names, tags=None, clipped=None):
        feats = mapgeom.build("land_use", np.array(names), [(mapgeom.POLYGON, p) for p in geometries])
        feats.attrs["class"] = np.array(kinds)
        if tags is not None:
            feats.attrs["tags"] = np.array(tags)
        if clipped is not None:
            feats.clipped = np.array(clipped, bool)
        return feats

    def grid(self, x0=-64., y0=-64., square=1., n=128):
        xx, yy = np.meshgrid(x0 + square*np.arange(n), y0 + square*np.arange(n))
        lat, lon, _ = self.frame.enu_to_geodetic(xx, yy, 0.)
        return xx, yy, lat, lon

    def test_shallow_field_aligned_waves_clear_roads_holes_and_development(self):
        feats = self.features([
            [[self.rect(-55., -36., 55., 36.), self.rect(-5., -6., 9., 6.)]],
            [[self.rect(22., 15., 38., 29.)]],
            [[self.rect(-43., -13., -31., 13.)]],
        ], ["farmland", "residential", "pond"], ["crop", "village", "water"])
        xx, yy, lat, lon = self.grid()
        road = (xx >= 40.) & (xx <= 45.)
        out = farmrelief.offset(self.frame, lat, lon, [feats], blocked=road, origin=(-64., -64.), square=1.)
        self.assertEqual(out.dtype, np.float32)
        self.assertTrue((out[road] == 0).all())
        self.assertTrue((out[(abs(xx) < 4.) & (abs(yy) < 5.)] == 0).all(), "field hole")
        self.assertTrue((out[(xx > 24.) & (xx < 36.) & (yy > 17.) & (yy < 28.)] == 0).all(), "settlement")
        self.assertTrue((out[(xx > -41.) & (xx < -33.) & (abs(yy) < 10.)] == 0).all(), "pond")
        self.assertTrue((out[abs(yy) > 37.] == 0).all())
        self.assertGreater(float(out.max()), .15)
        self.assertLess(float(out.min()), -.19)
        self.assertLessEqual(float(out.max()), farmrelief.RIDGE_HEIGHT_M + 1e-7)
        self.assertLessEqual(float(abs(out).max()), farmrelief.AMPLITUDE_M + 1e-7)
        crop = out[84:90, 20:46]
        self.assertGreater(float(crop.std(axis=0).mean()), 2.*float(crop.std(axis=1).mean()))

    def test_coarse_land_needs_cropland_evidence_and_fades_at_boundary(self):
        feats = self.features([[[self.rect(-70., -70., 70., 70.)]]], ["farmland"], ["coarse"],
                              ['{"source": "CORINE Land Cover"}'])
        xx, yy, lat, lon = self.grid()
        self.assertIsNone(farmrelief.offset(self.frame, lat, lon, [feats]))
        self.assertIsNone(farmrelief.offset(self.frame, lat, lon, [feats], np.full(lat.shape, 30, np.uint8)))
        classes = np.where(xx > 0., 40, 50).astype(np.uint8)
        out = farmrelief.offset(self.frame, lat, lon, [feats], classes)
        self.assertTrue((out[xx <= 1.] == 0).all())
        self.assertTrue((abs(out[xx == 2.]) < .01).all())
        self.assertGreater(float(abs(out[(xx > 20.) & (abs(yy) < 40.)]).max()), .19)

    def test_visible_depth_survives_the_shared_two_metre_grid(self):
        feats = self.features([[[self.rect(-90., -70., 90., 70.)]]], ["farmland"], ["test-furrows"])
        _, _, lat, lon = self.grid(-100., -100., 2., 100)
        out = farmrelief.offset(self.frame, lat, lon, [feats], origin=(-100., -100.), square=2.)
        central = out[30:70, 30:70]
        self.assertGreater(float(np.ptp(central)), .34)
        # The relief crosses the wheel path without a sudden step or steep face at a boundary.
        self.assertGreater(float(np.max(np.abs(np.diff(central, axis=0)))), .20)
        for axis in (0, 1):
            self.assertLessEqual(float(np.max(np.abs(np.diff(out, axis=axis)))) / 2., .20)

    def test_overlap_agrees_on_both_terrain_grids_and_across_clipped_fields(self):
        feats = self.features([[[self.rect(-60., -60., 0., 60.)]], [[self.rect(0., -60., 80., 60.)]]],
                              ["farmland", "farmland"], ["same", "same"], clipped=[True, True])
        for square in (1., 2.):
            with self.subTest(square=square):
                a = self.grid(-48., -48., square, 96)
                b = self.grid(-32., -48., square, 96)
                def relief(grid, x0):
                    xx, yy, lat, lon = grid
                    return farmrelief.offset(self.frame, lat, lon, [feats], blocked=abs(xx-13.) < 2.,
                                             origin=(x0, -48.), square=square)

                left, right = relief(a, -48.), relief(b, -32.)
                n, shift = int(farmrelief.FADE_M/square), int(16./square)
                np.testing.assert_array_equal(left[n:-n, shift+n:-n], right[n:-n, n:-n-shift])
                self.assertTrue(np.any(left[6:-6, int(48./square)]), "the map cell cut isn't a field edge")


if __name__ == "__main__":
    unittest.main()
