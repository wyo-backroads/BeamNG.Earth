import unittest

import numpy as np

import buildings
import frcommercial_apartments as apartments


def block(width=19., depth=13., floors=7, cls='apartments'):
    ring = np.array(((0., 0.), (width, 0.), (width, depth), (0., depth)))
    return buildings.Spec(ring=ring, floors=floors, floor_h=2.82, height=floors*2.82,
                          cls=cls, seed=.44, street=(0,), roof='flat')


class ApartmentEditionsTest(unittest.TestCase):
    def test_period_and_footprint_choose_all_eleven_editions(self):
        choices = ((1965, block(31.), {}, 'A1'), (1974, block(16.), {}, 'A2'),
                   (2018, block(), {'facade_material': 'brick'}, 'A3'), (1932, block(), {}, 'A4'),
                   (1958, block(), {}, 'A5'), (1968, block(), {}, 'A6'), (1979, block(27.), {}, 'A7'),
                   (1986, block(), {}, 'A8'), (1995, block(), {}, 'A9'), (2007, block(), {}, 'A10'),
                   (2024, block(), {'facade_material': 'timber'}, 'A11'))
        for year, spec, attrs, want in choices:
            with self.subTest(edition=want):
                self.assertEqual(apartments.variant_for(spec, attrs, year), want)

    def test_excludes_generic_historic_house_and_building_parts(self):
        self.assertIsNone(apartments.variant_for(block(), {}, 1880))
        self.assertIsNone(apartments.variant_for(block(cls='house'), {}, 1960))
        self.assertIsNone(apartments.variant_for(block(), {'_fr_part': True}, 1980))
        self.assertIsNone(apartments.variant_for(block(floors=2), {}, 2020))
        self.assertIsNone(apartments.variant_for(block(8., 3.), {}, 1952))

    def test_native_mesh_reflows_preserving_safe_bounds_and_base_spec(self):
        for width, depth, angle in ((9.5, 7.6, .0), (19., 13., .48), (33., 14., 2.9)):
            for edition in apartments.PROFILES:
                with self.subTest(edition=edition, width=width):
                    s = block(width, depth)
                    direction = np.array([np.cos(angle), np.sin(angle)])
                    outward = np.array([direction[1], -direction[0]])
                    rotation = np.array([direction, -outward])
                    s.ring = s.ring @ rotation + (14., -30.)
                    ring = s.ring.copy()
                    m = buildings.Mesh()
                    rows = apartments.add_details(m, s, ring, s.height, buildings._Looks(s.seed), edition, grade=1.2)
                    self.assertGreater(rows, 0)
                    points, _, tris, _, _ = m.arrays()
                    self.assertTrue(np.isfinite(points).all())
                    self.assertLessEqual(len(tris), apartments.MAX_TRIS)
                    self.assertLessEqual(len(points), apartments.MAX_VERTS)
                    along, reach = (points[:, :2]-ring[0]) @ direction, (points[:, :2]-ring[0]) @ outward
                    self.assertGreaterEqual(along.min(), .40)
                    self.assertLessEqual(along.max(), width-.40)
                    self.assertLessEqual(reach.max(), .85)
                    self.assertGreaterEqual(points[:, 2].min(), 1.2+4.62)
                    self.assertLess(points[:, 2].max(), s.height)
                    np.testing.assert_array_equal(s.ring, ring)
                    self.assertEqual(s.floors, 7)

    def test_unconfirmed_or_too_low_has_no_extra_geometry(self):
        for spec, grade in ((block(), 19.), (block(floors=2), 0.), (block(), 0.)):
            if grade == 0. and spec.floors > 2:
                spec.street = ()
            m = buildings.Mesh()
            self.assertEqual(apartments.add_details(m, spec, spec.ring, spec.height,
                                                    buildings._Looks(spec.seed), 'A1', grade=grade), 0)
            self.assertEqual(m.n, 0)

    def test_tower_gets_runtime_frontage_without_getting_a_door_or_changing_lod(self):
        ring = block(width=16., depth=13.).ring
        spec = buildings.plan(ring, {'class': 'apartments', 'height': 25.4, 'num_floors': 9,
                                     'roof_shape': 'flat', 'seed_id': 'apartment-tower-bay'}, lat=48.8, lon=2.4)
        spec.fr_apartment = 'A2'
        item = spec, 0., 0.
        lines = [(np.array([[-14., -6.], [34., -6.]]), 3., 'residential', True)]
        lod_before = buildings.build([item], lite=True)
        collision_before = buildings.collision_mesh([item])
        self.assertEqual(buildings.doors([item], lines, 0., 0.), [])
        self.assertIsNone(spec.door)
        self.assertIsNone(spec.street)
        self.assertEqual(spec.fr_apartment_front, (0,))
        more_detail = buildings.build([item])
        plain = buildings.build([item], variety=False)
        self.assertGreater(len(more_detail[2]), len(plain[2]))
        for a, b in zip(lod_before, buildings.build([item], lite=True)):
            np.testing.assert_array_equal(a, b)
        for a, b in zip(collision_before, buildings.collision_mesh([item])):
            np.testing.assert_array_equal(a, b)
