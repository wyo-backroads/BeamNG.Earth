"""Near facade kits on irregular French building footprints."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import buildings as b
import francehouses
import frcommercial_offices as offices
import frurban


class ModularFacadeTest(unittest.TestCase):
    def setUp(self):
        enable = patch.object(francehouses, 'ON', True)
        country = patch('countrybounds.bundled', return_value=SimpleNamespace(at=lambda *_: 'FR'))
        for setting in (enable, country):
            setting.start()
            self.addCleanup(setting.stop)

    def test_older_office_style_on_angled_footprint(self):
        ring = np.array([(0., 0.), (49., 0.), (44., 11.), (14., 11.), (14., 27.), (0., 27.)])
        attrs = {'class': 'office', 'num_floors': 5, 'height': 18., 'roof_shape': 'flat',
                 'start_date': '1966', 'facade_material': 'brick', 'facade_color': '#965a42'}
        spec = b.plan(ring, attrs, lat=50.95, lon=1.9)
        self.assertEqual(spec.fr_office.style, 'O14')
        self.assertEqual(b.LOOKS[spec.fr_office.wall][0], b.BRICK_WALL)
        self.assertEqual(spec.floors, 5)
        mesh = b.Mesh()
        self.assertTrue(offices.draw_walls(mesh, spec, ring, -1., spec.height, b._Looks(spec.seed)))
        points, _, tris, _, _ = mesh.arrays()
        self.assertTrue(np.isfinite(points).all())
        self.assertLessEqual(len(tris), 2*offices.MAX_WALL_QUADS)
        for x, y in ring:
            self.assertTrue(np.any(np.isclose(points[:, 0], x) & np.isclose(points[:, 1], y)))

    def test_busy_footprint_uses_compact_office_walls(self):
        theta = np.linspace(0., 2*np.pi, 32, endpoint=False)
        ring = np.column_stack((27*np.cos(theta), 19*np.sin(theta)))
        spec = b.plan(ring, {'class': 'office', 'height': 48., 'num_floors': 15, 'roof_shape': 'flat'},
                      lat=50.95, lon=1.9)
        self.assertTrue(spec.fr_office.compact)
        mesh = b.Mesh()
        self.assertTrue(offices.draw_walls(mesh, spec, ring, -1., spec.height, b._Looks(spec.seed)))
        self.assertEqual(len(mesh.arrays()[2]), 2*len(ring)*(spec.floors+1))

    def test_modern_metal_office_uses_smooth_panels(self):
        ring = np.array([(0., 0.), (43., 0.), (43., 26.), (0., 26.)])
        attrs = {'class': 'office', 'num_floors': 3, 'height': 10., 'roof_shape': 'flat'}
        for material, expected in (('metal', b.PANEL), ('corrugated_iron', b.METALWALL)):
            with self.subTest(material=material):
                spec = b.plan(ring, dict(attrs, facade_material=material), lat=48.8566, lon=2.3522)
                self.assertEqual(b.LOOKS[spec.fr_office.wall][0], expected)
                self.assertTrue(spec.windows)
        for style in offices.STYLES.values():
            self.assertNotEqual(style.cladding[0], 'METALWALL')

    def test_hospital_batches_denser_windows_without_changing_collision(self):
        ring = np.array([(0., 0.), (42., 0.), (42., 21.), (0., 21.)])
        attrs = {'class': 'hospital', 'height': 20.8, 'num_floors': 1, 'roof_shape': 'flat'}
        spec = b.plan(ring, attrs, lat=45.76129, lon=4.82062)
        with patch.object(francehouses, 'ON', False):
            original = b.plan(ring, attrs, lat=45.76129, lon=4.82062)
        self.assertEqual((spec.height, spec.floors, spec.roof), (20.8, 1, 'flat'))
        self.assertEqual(spec.fr_hospital, 6)
        self.assertEqual(spec.band, b.BAND_PANEL)
        self.assertFalse(spec.shop)
        for current, prior in zip(b.collision_mesh([(spec, 0., 0.)]), b.collision_mesh([(original, 0., 0.)])):
            np.testing.assert_array_equal(current, prior)
        for lite in (False, True):
            mesh = b.Mesh()
            b._walls(mesh, spec, ring, 0., spec.height, b._Looks(spec.seed), lite=lite)
            positions, uv, triangles, _, _ = mesh.arrays()
            self.assertEqual(len(triangles), 2 * len(ring) * 6)
            self.assertAlmostEqual(float(np.ptp(uv.reshape(-1, 4, 2)[:, :, 0], axis=1).max()), 5., places=6)
            self.assertEqual(len(np.unique(positions[:, 2])), 7)

    def test_historic_hospital_uses_masonry_and_school_campus_is_excluded(self):
        ring = np.array([(0., 0.), (32., 0.), (32., 18.), (0., 18.)])
        attrs = {'height': 12.6, 'num_floors': 3, 'start_date': '1889', 'roof_shape': 'flat',
                 'facade_material': 'stone', 'facade_color': '#bfb59b'}
        hospital = b.plan(ring, attrs | {'class': 'hospital'}, lat=48.83680, lon=2.36442)
        school = b.plan(ring, attrs | {'class': 'university'}, lat=48.83680, lon=2.36442)
        self.assertIsNone(school.fr_hospital)
        self.assertEqual(hospital.fr_hospital, 3)
        self.assertEqual(b.LOOKS[hospital.facade], (frurban.STONE, b.facade_tone(b.parse_color('#bfb59b'))))

    def test_wide_apartment_slab_uses_period_from_map(self):
        ring = np.array([(0., 0.), (72., 1.), (71., 11.), (40., 11.), (38., 16.), (0., 15.)])
        attrs = {'class': 'apartments', 'num_floors': 4, 'height': 12.8, 'roof_shape': 'flat',
                 'start_date': '1968', 'facade_color': '#8e6662'}
        spec = b.plan(ring, attrs, lat=50.94957, lon=1.90167)
        self.assertEqual(spec.fr_apartment, 'A1')
        self.assertEqual(b.LOOKS[spec.facade][0], frurban.RENDER)
        self.assertEqual(spec.band, (1, 4))
        self.assertEqual(spec.height, 12.8)
        self.assertEqual(spec.floors, 4)
        np.testing.assert_array_equal(spec.ring, ring)

    def test_bent_warehouse_frontage(self):
        theta = np.linspace(0., np.pi, 24)
        ring = np.vstack((np.column_stack((22*np.cos(theta), 11*np.sin(theta))), [(-22., -12.), (22., -12.)]))
        spec = b.plan(ring, {'class': 'warehouse', 'height': 6.5, 'num_floors': 1, 'roof_shape': 'flat'},
                      lat=50.72403, lon=2.17114)
        self.assertIsNotNone(spec.fr_commercial)
        points, _, tris, _, _, _ = b.build([(spec, 0., 0.)])
        self.assertTrue(np.isfinite(points).all())
        self.assertGreater(len(tris), 2*len(ring))

    def test_unnamed_measured_estate_block_without_mapped_use(self):
        ring = np.array([(0., 0.), (46.1, 0.), (46.1, 12.9), (0., 12.9)])
        attrs = {'height': 11.7, 'height_src': 'ign_bdtopo_eave', '_fr_residential': True, 'roof_shape': 'flat'}
        spec = b.plan(ring, attrs, lat=50.94957, lon=1.90167)
        self.assertEqual(spec.cls, '')
        self.assertEqual(spec.fr_apartment, 'A1')
        for edit in ({'_fr_residential': False}, {'height_src': ''}, {'name': 'Gymnase'}, {'_land': 'industrial'}):
            spec = b.plan(ring, {**attrs, **edit}, lat=50.94957, lon=1.90167)
            self.assertIsNone(spec.fr_apartment)
