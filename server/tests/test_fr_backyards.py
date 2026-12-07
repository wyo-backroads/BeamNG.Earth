import unittest
from types import SimpleNamespace

import numpy as np

import frbackyards
import roads
import streetfront


BOX = (-10., -16., 52., 68.)
RESIDENTIAL = roads.Spec(6., "paved", True, "residential")


def rectangle(x0, y0, x1, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])


def street(y=0., spec=RESIDENTIAL):
    return "street", spec, np.array([[-10., y, 0.], [50., y, 0.]]), 0.


def flat(x, y):
    return np.zeros_like(x)


def home(seed, ring, cls="house"):
    return SimpleNamespace(seed=seed, cls=cls, door=None), ring


def gardens(owners, *, rings=None, streets=None, barriers=(), paved=(), green=(), drives=(), walks=(),
            public=(), residential=(), driveways=(), photo=None, box=BOX, z_at=flat):
    return frbackyards.plan(owners, [ring for _, ring in owners] if rings is None else rings,
                            walks, [street()] if streets is None else streets,
                            barriers, paved, green, drives, z_at, photo, box=box,
                            residential=residential, public=public, driveways=driveways)


class BackyardPlanningTest(unittest.TestCase):
    def test_close_terraced_fronts_produce_separate_back_gardens(self):
        # These houses face the cobbled street with only half a metre of setback.
        a, b = rectangle(4., 3.5, 14., 14.), rectangle(14., 3.5, 24., 14.)
        roads_here = [street(spec=roads.Spec(6., "cobble", True, "residential"))]
        first, second = gardens([home(1, a, "terrace"), home(2, b, "terrace")], streets=roads_here)
        self.assertLess(first.poly[:, 0].max(), second.poly[:, 0].min())
        for yard in (first, second):
            self.assertGreater(yard.poly[:, 1].min(), 14.)
            np.testing.assert_array_equal(yard.boundaries[0], yard.poly[[0, 3, 2, 1]])
        # Ownership may supply only one of the houses. The nearby ring of its
        # neighbour still places the same side boundary.
        separate, = gardens([home(1, a, "terrace")], rings=[a, b], streets=roads_here)
        np.testing.assert_allclose(first.poly, separate.poly)

    def test_properties_backing_onto_each_other_keep_a_gap(self):
        first, second = rectangle(4., 4., 14., 14.), rectangle(4., 32., 14., 42.)
        south, north = gardens([home(1, first), home(2, second)], streets=[street(), street(48.)])
        self.assertLess(south.poly[:, 1].max() + 1., north.poly[:, 1].min())

    def test_the_mapped_ring_of_a_fitted_house_is_excluded_from_its_neighbours(self):
        mapped = rectangle(4., 4., 10., 14.)
        spec, drawn = home(1, rectangle(4., 4., 14., 14.))
        spec.ring = mapped - BOX[:2]
        yard, = gardens([(spec, drawn)], rings=[mapped])
        np.testing.assert_allclose(yard.poly[:2, 0], [4.5, 13.5])

    def test_protected_space_and_mapped_access_interrupt_the_inference(self):
        owners = [home(1, rectangle(4., 4., 14., 14.))]
        diagonal = np.array([[1., 16., 0.], [16., 17.4, 0.]])
        row = ("path", roads.Spec(1.2, "paved", True, "footway"), diagonal, 0.)
        box = (3., -12., 15., 40.)  # No side strip to use when the rear is inaccessible.
        self.assertFalse(gardens(owners, streets=[street(), row], box=box))
        self.assertFalse(gardens(owners, driveways=[("drive", roads.Spec(1.2, "paved", True, "service"), diagonal)],
                                 box=box))
        self.assertFalse(gardens(owners, barriers=[diagonal[:, :2]], box=box))
        self.assertFalse(gardens(owners, public=[rectangle(3., 15., 15., 36.)], box=box))

    def test_only_plausible_residential_ground_gets_grass_and_fences(self):
        house = rectangle(4., 4., 14., 14.)
        self.assertFalse(gardens([home(1, house, "retail")]))
        self.assertFalse(gardens([home(1, house, "building")]))
        self.assertTrue(gardens([home(1, house, "building")], residential=[rectangle(0., 2., 24., 35.)]))
        owners = [home(1, house)]
        paved_photo = streetfront.PhotoPaving(np.full((80, 80, 3), 110, np.uint8), -15., -15., 85.)
        self.assertFalse(gardens(owners, photo=paved_photo))
        self.assertFalse(gardens(owners, box=(3., -12., 15., 17.)))

    def test_terrain_check_accepts_a_gentle_grade_and_rejects_steep_ground(self):
        owners = [home(1, rectangle(4., 4., 14., 14.))]
        self.assertTrue(gardens(owners, z_at=lambda x, y: x * .12 + y * .15))
        self.assertFalse(gardens(owners, z_at=lambda x, y: y * .70))
        self.assertFalse(gardens(owners, z_at=lambda x, y: np.where(y >= 17., 4., 0.),
                                 box=(3., -12., 15., 68.)))

    def test_garden_can_fit_one_end_of_the_rear_and_stop_at_a_tile_edge(self):
        owner = home(1, rectangle(4., 4., 14., 14.))
        public = [rectangle(9., 14., 24., 30.)]
        yard, = gardens([owner], public=public, box=(3., -12., 15., 19.))
        self.assertGreaterEqual(yard.poly[:, 1].min(), 14.)
        self.assertLessEqual(yard.poly[:, 1].max(), 18.6)
        self.assertLess(yard.poly[:, 0].max(), 9.)
        self.assertGreaterEqual(abs(np.linalg.det(np.stack((yard.poly[1] - yard.poly[0], yard.poly[3] - yard.poly[0])))),
                                frbackyards.MIN_COMPACT_AREA_M2)

    def test_mapped_home_on_a_service_lane_gets_a_side_garden_if_its_rear_is_blocked(self):
        owner = home(1, rectangle(4., 4., 14., 14.), "residential")
        lane = street(spec=roads.Spec(4., "paved", True, "service"))
        yard, = gardens([owner], streets=[lane], public=[rectangle(-2., 14.01, 22., 40.)])
        self.assertLess(yard.poly[:, 1].max(), 14.)
        self.assertTrue(yard.poly[:, 0].min() > 14. or yard.poly[:, 0].max() < 4.)

    def test_mapped_residential_structure_with_apartment_model_stays_out(self):
        spec, ring = home(1, rectangle(4., 4., 14., 14.), "residential")
        spec.fr_apartment = {"panels": True}
        self.assertFalse(gardens([(spec, ring)]))
