import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

import buildings
import countrybounds
import francehouses
import frurban
import geodesy
import mapgeom


PARIS = (48.8506, 2.3347)
FOOTPRINT = np.array([[0., 0.], [17., 0.], [17., 11.], [0., 11.]])


class UrbanFacadesTest(unittest.TestCase):
    def setUp(self):
        state = patch.object(francehouses, 'ON', True)
        state.start()
        self.addCleanup(state.stop)

    def plan(self, at=PARIS, **attrs):
        base = {'class': 'apartments', 'height': 20., 'num_floors': 5, 'seed_id': 'fr-urban-test'}
        return buildings.plan(FOOTPRINT, {**base, **attrs}, neighbours=2, lat=at[0], lon=at[1])

    def test_paris_has_four_repeatable_facade_bands_and_textured_roofs(self):
        plans = [self.plan(seed_id=f'building-{i}') for i in range(64)]
        self.assertEqual({s.band for s in plans}, {(0, 4), (1, 4), (2, 4), (3, 4)})
        self.assertTrue(all(s.facade.startswith(frurban.STONE + '|') for s in plans))
        mansards = [s for s in plans if s.roof == 'mansard']
        self.assertGreater(len(mansards), len(plans) // 2)
        self.assertEqual({s.roof_mat.split('|', 1)[0] for s in mansards},
                         {buildings.ROOF_SLATE_DARK, buildings.ROOF_METAL})
        self.assertEqual(mansards[0].floors, 5)
        self.assertGreater(mansards[0].floor_h, 2.4)

    def test_modern_buildings_keep_their_native_roof_and_skip_historic_styling(self):
        for attrs in ({'_osm_year': 2006}, {'_year': 1974}, {'facade_material': 'glass'},
                      {'facade_material': 'concrete'}, {'roof_shape': 'flat'},
                      {'class': 'office'}, {'class': 'school'}, {'building_height': 28.}):
            with self.subTest(**attrs):
                s = self.plan(**attrs)
                with patch.object(francehouses, 'ON', False):
                    baseline = self.plan(**attrs)
                self.assertEqual((s.roof, s.roof_mat), (baseline.roof, baseline.roof_mat))
                self.assertNotEqual(s.fr_detail, 'historic')
                if not s.fr_apartment:
                    self.assertEqual(s.facade, baseline.facade)

    def test_city_palettes_and_mapped_materials(self):
        tests = {'paris': frurban.STONE, 'toulouse': frurban.BRICK, 'lille': frurban.BRICK, 'bordeaux': frurban.STONE,
                 'lyon': frurban.RENDER, 'marseille': frurban.RENDER, 'strasbourg': frurban.RENDER, 'sens': frurban.STONE}
        cores = {core.name: core for core in frurban.CORES}
        looks = []
        for name, material in tests.items():
            with self.subTest(city=name):
                c = cores[name]
                self.assertEqual(frurban.profile(c.lat, c.lon), c)
                style = self.plan(at=(c.lat, c.lon), roof_shape='hipped', _osm_year=1887)
                self.assertEqual(style.facade.split('|', 1)[0], material)
                looks.append(style.facade)
        self.assertEqual(len(set(looks)), len(looks))
        self.assertIsNone(frurban.profile(48.97, 2.56))
        s = self.plan(roof_shape='gabled', roof_material='slate', facade_material='brick', facade_color='#ad704f')
        self.assertIn(s.roof_mat.split('|')[0], (buildings.ROOF_SLATE_DARK, buildings.ROOF_SLATE_ROUND))
        self.assertEqual(s.roof, 'gabled')
        self.assertTrue(s.facade.startswith(frurban.BRICK + '|'))

    def test_mesh_keeps_the_street_shopfront_and_a_closed_roof(self):
        spec = self.plan(**{'class': 'retail'}, roof_shape='mansard', roof_height=4.2, _year=1901)
        spec.street = (0,)
        item = (spec, 0., 0.)
        parts = buildings.build_parts([item], with_lod=True)
        (mesh,) = parts
        materials = {mesh[4][int(k)] for k in mesh[3]}
        self.assertIn(frurban.STONE, materials)
        self.assertIn("bne_fr_bld_shop", materials)
        self.assertTrue({"bne_fr_bld_roof_slate_dark", "bne_fr_bld_roof_metal"} & materials)
        self.assertTrue(np.isfinite(mesh[0]).all())
        self.assertAlmostEqual(np.asarray(mesh[0])[:, 2].max(), 20., delta=.2)
        lod = mesh[6]
        self.assertIn(frurban.STONE, {lod[4][int(k)] for k in lod[3]})

    def test_adjacent_untyped_paris_footprints_use_the_street_style(self):
        frame = geodesy.EnuFrame(*PARIS)
        records = []
        for dx in (20., 37.):
            xy = np.vstack((FOOTPRINT, FOOTPRINT[:1])) + [dx, 20.]
            lat, lon, _ = frame.enu_to_geodetic(*xy.T, 0.)
            records.append((mapgeom.POLYGON, [[np.c_[lon, lat]]]))
        layer = mapgeom.build('buildings', np.array(['historic-block', 'modern-block']), records)
        layer.attrs.update({'class': np.array(['', '']), 'height': np.array([20., 20.]),
                            'num_floors': np.array([5., 5.]), 'roof_shape': np.array(['', 'flat']),
                            'facade_material': np.array(['', 'glass'])})
        items = buildings.tile_buildings(frame, 0., 0., 256., 256., [layer], lambda la, lo: np.zeros_like(la))
        self.assertEqual(len(items), 2)
        old, new = (item[0] for item in items)
        self.assertTrue(old.facade.startswith(frurban.STONE + '|'))
        self.assertFalse(new.facade.startswith('bne_fr_urban_'))
        self.assertEqual(new.roof, 'flat')

    def test_packaged_materials_have_all_runtime_maps(self):
        mod = Path(__file__).resolve().parents[2] / 'mod/beamng_earth'
        source = mod / 'levels/beamng_earth/art/shapes/beamngEarth/buildings.materials.json'
        data = json.loads(source.read_text())
        for material in frurban.MATERIALS:
            stage = data[material]['Stages'][0]
            self.assertTrue(stage['vertColor'])
            for key in ('baseColorMap', 'emissiveMap'):
                self.assertEqual((mod / stage[key].lstrip('/')).read_bytes()[:4], b'DDS ')

    def test_historic_detail_moves_with_wall_dimensions_and_stays_below_the_ridge(self):
        for shape in ((17., 11.), (22., 14.)):
            w, d = shape
            ring = np.array([[0., 0.], [w, 0.], [w, d], [0., d]])
            s = buildings.plan(ring, {'class': 'apartments', 'roof_shape': 'mansard', 'height': 22.,
                                      'num_floors': 5, 'seed_id': 'native-fit'},
                               neighbours=2, lat=PARIS[0], lon=PARIS[1])
            item = (s, 0., 0.)
            self.assertEqual(s.fr_detail, 'historic')
            near = buildings.build([item])
            lite = buildings.build([item], True)
            collision = buildings.collision_mesh([item])
            self.assertTrue(np.isfinite(near[0]).all())
            self.assertTrue(buildings.MATERIALS.index('bne_fr_house_glass') in near[3])
            s.fr_detail = None
            plain = buildings.build([item])
            self.assertGreater(len(near[2]), len(plain[2]))
            np.testing.assert_allclose(near[0][:, 2].max(), plain[0][:, 2].max())
            np.testing.assert_array_equal(lite[0], buildings.build([item], True)[0])
            np.testing.assert_array_equal(collision[0], buildings.collision_mesh([item])[0])
            np.testing.assert_allclose(near[0][:, :2].min(0), plain[0][:, :2].min(0), atol=.40)
            np.testing.assert_allclose(near[0][:, :2].max(0), plain[0][:, :2].max(0), atol=.40)

    def test_french_modern_detail_keeps_its_glazing_palette(self):
        class France:
            def at(self, *_):
                return 'FR'

        with patch.object(countrybounds, 'bundled', return_value=France()):
            s = self.plan(_year=2008, facade_material='glass', roof_shape='flat')
        self.assertEqual(s.fr_detail, 'modern')
        self.assertTrue(s.facade.startswith(buildings.OFFICE))
        hi = buildings.build([(s, 0., 0.)])
        s.fr_detail = None
        base = buildings.build([(s, 0., 0.)])
        self.assertEqual(set(hi[3]) - set(base[3]), {buildings.MATERIALS.index('bne_fr_house_metal')})
        self.assertGreater(len(hi[2]), len(base[2]))


if __name__ == '__main__':
    unittest.main()
