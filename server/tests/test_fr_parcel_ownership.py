"""Real agricultural source classes and competing leisure or transport surfaces."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import farmrelief
import fast
import franceroads
import frcrops
import genground
import geodesy
import mapgeom
import sportssource
import surface
import vegetation as veg
import vegoverhaul

from tests.test_sportssource import rectangle, feature


def lot(tags, cls="pitch", bounds=None, clipped=False):
    if bounds is None:
        bounds = rectangle(-.0007, -.0007, .0007, .0007)
    return feature("land_use", mapgeom.POLYGON, [[bounds]], tags, cls=cls, clipped=clipped)


class ParcelTest(unittest.TestCase):
    def setUp(self):
        self.frame = geodesy.EnuFrame(0., 0.)
        self.box = (-100., -100., 100., 100.)
        p = np.linspace(-.001, .001, 101)
        self.lon, self.lat = np.meshgrid(p, p)

    def test_open_course_does_not_get_grading_turf_or_white_perimeter(self):
        for tags, material, kind in (({"sport": "motocross"}, surface.DIRT, genground.BARE),
                                     ({"sport": "karting", "surface": "asphalt"}, surface.ASPHALT, genground.PAVED),
                                     ({"sport": "free_flying"}, surface.GRASS, genground.GRASS)):
            field = lot(tags)
            self.assertEqual(len(list(sportssource.classifications(field))), 1)
            self.assertEqual(sportssource.sites(self.frame, self.box, [field]), [])
            self.assertEqual(genground.polygon_kind("land_use", field, 0), (kind, 1))
            idx = np.full(self.lat.shape, surface.FRENCH_CROP, np.uint8)
            self.assertEqual(surface.paint_sports(idx, self.lat, self.lon, [field])[50, 50], material)
        for tags in ({"sport": "soccer"}, {"sport": "multi"}, {"sport": "rugby_union"}, {}):
            self.assertEqual(len(sportssource.sites(self.frame, self.box, [lot(tags)])), 1)

    def test_protected_plantations_and_pasture_over_broad_arable(self):
        farm = lot({}, "farmland", rectangle(-.002, -.002, .002, .002))
        for cls in ("orchard", "vineyard", "meadow", "pasture"):
            for enabled in (False, True):
                with patch.object(vegoverhaul, "ON", enabled):
                    small = lot({}, cls)
                    relief = farmrelief.offset(self.frame, self.lat, self.lon, [farm, small],
                                               origin=(-100., -100.), square=2.)
                    self.assertIsNotNone(relief)
                    self.assertTrue(np.any(relief))
                    self.assertFalse(relief[20:80, 20:80].any())
                    self.assertTrue(frcrops.open_fields(small)[1][0])
                    with patch.object(surface, 'french_field_style', return_value=True):
                        soil = np.full(self.lat.shape, surface.FRENCH_CROP, np.uint8)
                        mapped = surface.paint_fields(soil, self.lat, self.lon, [small, farm])
                        self.assertEqual(mapped[50, 50], surface.GRASS)
                        self.assertEqual(mapped[2, 2], surface.FRENCH_CROP)

    def test_specific_pasture_subtype_survives_both_vegetation_settings(self):
        small = lot({}, "farmland")
        small.attrs['subtype'] = np.array(['pasture'])
        for enabled in (False, True):
            with patch.object(vegoverhaul, "ON", enabled):
                self.assertFalse(frcrops.open_fields(small)[0][0])

    def test_coastal_cells_use_country_when_department_missing(self):
        with patch.object(franceroads, "ON", True), patch("house_regions.department", return_value=None):
            for expected in (True, False):
                with patch("frsurfaces.in_france", return_value=expected):
                    self.assertEqual(surface.french_field_style(45., 1.), expected)

    def test_regional_orchard_requires_canopy_and_obstacle_clearance(self):
        canopy = np.zeros((80, 80), np.float32)
        canopy[:40, :] = 4.
        canopy[12, 20] = 18.
        blocked = np.zeros_like(canopy, np.uint8)
        blocked[12, 30] = 1
        p = np.array([[10., 68.], [20., 68.], [31., 68.], [12., 15.], [100., 100.]])
        got = fast._ef.orchard_candidates(p, canopy, blocked, (0., 80., 1., 1.), True)
        self.assertEqual(list(got), [True, False, False, False, False])
        got = fast._ef.orchard_candidates(p, canopy, blocked, (0., 80., 1., 1.), False)
        self.assertEqual(list(got), [True, False, False, True, False])

    def test_orchard_world_phase_and_clipped_joins(self):
        chm = SimpleNamespace(x0=-128., y0=128., dx=1., dy=1.)
        blocked = np.zeros((256, 256), bool)
        canopy = np.full_like(blocked, 4., np.float32)
        tags = {"source": "CORINE Land Cover"}
        def positions(x0, x1):
            field = lot(tags, "orchard", rectangle(x0, -.0009, x1, .0009), clipped=True)
            trees = veg.orchard_items(field, chm, blocked, (x0, -.0009, x1, .0009), canopy=canopy)
            return set(zip(trees.lon, trees.lat, trees.height))
        whole = positions(-.0009, .0009)
        self.assertGreater(len(whole), 10)
        self.assertEqual(whole, positions(-.0009, 0.) | positions(0., .0009))


if __name__ == "__main__":
    unittest.main()
