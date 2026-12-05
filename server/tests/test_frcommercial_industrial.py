"""Native geometry checks for the twelve approved French business frontages."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import buildings as b
import frcommercial_industrial as kits
from test_buildings import rect


class CommercialFrontageTest(unittest.TestCase):
    def setUp(self):
        self.country = patch('countrybounds.bundled', return_value=SimpleNamespace(at=lambda *_: 'FR'))
        self.country.start()
        self.addCleanup(self.country.stop)

    def make_spec(self, cls, name='', facade=None, look=.04):
        attrs = dict(class_=cls, name=name, roof_shape='flat', height=6.4, num_floors=1)
        attrs['class'] = attrs.pop('class_')
        if facade:
            attrs['facade_material'] = facade
        spec = b.plan(rect(0., 0., 34., 22.), attrs, lat=48., lon=2., look=look)
        spec.fr_commercial = kits.profile(spec, attrs, 48., 2.)
        return spec, attrs

    def test_profiles_are_distinct_stable_and_bounded_in_geometry(self):
        cases = (
            ('warehouse', '', None), ('retail', '', None), ('manufacture', '', None),
            ('workshop', '', None), ('warehouse', 'Entrepôt frigorifique', None), ('warehouse', '', 'brick'),
            ('warehouse', 'Dépôt de messagerie', None), ('retail', 'Jardinerie', None),
            ('industrial', 'Laboratoire', None), ('manufacture', 'Menuiserie', None),
            ('commercial', 'Le dépôt de matériaux', None), ('industrial', 'Services techniques', None),
        )
        shapes = set()
        for index, case in enumerate(cases, 1):
            with self.subTest(kit=index):
                spec, _ = self.make_spec(*case, look=.30 if index == 4 else .04)
                self.assertEqual(spec.fr_commercial.number, index)
                meshes = [b.Mesh(), b.Mesh()]
                for mesh in meshes:
                    self.assertTrue(kits.walls(mesh, spec, spec.ring, -1.8, 6.4, b._Looks(spec.seed)))
                results = [mesh.arrays() for mesh in meshes]
                for first, second in zip(*results):
                    np.testing.assert_array_equal(first, second)
                vertices, _, tris, _, colors = results[0]
                self.assertGreater(len(tris), 16)
                self.assertLessEqual(len(tris), 120)
                self.assertAlmostEqual(vertices[:, 2].max(), 6.4)
                self.assertAlmostEqual(vertices[:, 2].min(), -1.8)
                self.assertTrue((vertices[:, :2].min(0) >= spec.ring.min(0) - .12).all())
                self.assertTrue((vertices[:, :2].max(0) <= spec.ring.max(0) + .12).all())
                shapes.add((vertices.tobytes(), colors.tobytes()))
        self.assertEqual(len(shapes), 12)

    def test_native_paint_physics_and_lite_fallback(self):
        spec, attrs = self.make_spec('warehouse', facade='brick')
        attrs['facade_color'] = 'brown'
        spec.fr_commercial = kits.profile(spec, attrs, 48., 2.)
        self.assertEqual(b.LOOKS[spec.fr_commercial.paint], (b.BRICK_WALL, b.facade_tone(b.COLOR_NAMES['brown'])))
        items = [(spec, 0., 0.)]
        collider = b.collision_mesh(items)
        lite = b.build(items, lite=True)
        spec.fr_commercial = None
        for expected, actual in ((collider, b.collision_mesh(items)), (lite, b.build(items, lite=True))):
            for a, q in zip(expected[:4], actual[:4]):
                np.testing.assert_array_equal(a, q)

    def test_short_street_edge_does_not_hide_a_fitting_frontage(self):
        spec, _ = self.make_spec('warehouse')
        spec.ring = rect(0., 0., 9.15, 42.)
        for street, expected_edge in (((0, 3), 'left'), ((0,), 'right')):
            with self.subTest(street=street):
                spec.street = street
                mesh = b.Mesh()
                self.assertTrue(kits.walls(mesh, spec, spec.ring, -1.8, 6.4, b._Looks(spec.seed)))
                x = mesh.arrays()[0][:, 0]
                if expected_edge == 'left':
                    self.assertLess(x.min(), -.01)
                else:
                    self.assertGreater(x.max(), 9.16)

    def test_untyped_foreign_glass_parts_and_invalid_fronts_fall_back(self):
        spec, attrs = self.make_spec('warehouse')
        with patch('countrybounds.bundled', return_value=SimpleNamespace(at=lambda *_: 'BE')):
            self.assertIsNone(kits.profile(spec, attrs, 50.8, 4.3))
        self.assertIsNone(kits.profile(spec, dict(attrs, facade_material='glass'), 48., 2.))
        self.assertIsNone(kits.profile(spec, dict(attrs, building_height=9.), 48., 2.))
        invalid_ring = spec.ring.copy()
        invalid_ring[0, 0] = np.nan
        mesh = b.Mesh()
        self.assertFalse(kits.walls(mesh, spec, invalid_ring, 0., 6.4, b._Looks(spec.seed)))
        self.assertEqual(mesh.n, 0)
        spec.cls = ''
        self.assertIsNone(kits.profile(spec, dict(attrs, _land='industrial'), 48., 2.))

    def test_fourviere_cafeteria_hospital_and_other_generic_businesses_keep_regular_walls(self):
        cases = (
            {'class': 'commercial', 'name': 'Cafétéria Universitaire Horizon'},
            {'class': 'industrial', 'name': 'Hôpital de Fourvière'},
            {'class': 'hospital', 'subtype': 'medical'},
            {'class': 'laboratory', 'name': 'Laboratoire universitaire'},
            {'class': 'commercial', 'name': 'Le Hangar'},
        )
        for use in cases:
            with self.subTest(use=use):
                attrs = {'height': 6.4, 'num_floors': 2, 'roof_shape': 'flat', 'facade_material': 'metal'} | use
                spec = b.plan(rect(0., 0., 52., 38.), attrs, lat=45.76239, lon=4.82180)
                self.assertIsNone(spec.fr_commercial)
                self.assertTrue(spec.windows)
                for lite in (False, True):
                    _, _, _, slots, mats, _ = b.build([(spec, 0., 0.)], lite=lite)
                    self.assertNotIn(b.METALWALL, {mats[i] for i in slots})
