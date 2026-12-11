import unittest
from unittest.mock import patch

import numpy as np

import buildings
from frchurchfacades import CATHEDRAL_BUTTRESS_DEPTH_M
import frlandmarkbuildings as landmarks
import geodesy
import mapgeom


def footprint(length, width):
    return np.array([[-length, -width], [length, -width], [length, width], [-length, width]])


class FrenchLandmarkTest(unittest.TestCase):
    def setUp(self):
        self.site = (48.1978, 3.2835)
        for mocked in (patch.object(buildings.francehouses, 'ON', True),
                       patch('house_regions.profile', return_value='paris_basin')):
            mocked.start()
            self.addCleanup(mocked.stop)

    def plan(self, label, seed, **kwargs):
        attrs = {'class': label, 'seed_id': seed, 'height': 42. if label == 'cathedral' else 18., **kwargs}
        return buildings.plan(footprint(33., 9.), attrs, lat=self.site[0], lon=self.site[1])

    def test_standalone_variants_share_the_mapped_outline_and_height_across_lods(self):
        targets = {
            'cathedral': {'gothic', 'asymmetric'},
            'castle': {'round_keep', 'square_keep'},
            'chateau': {'loire', 'classical'},
        }
        for family, target in targets.items():
            variants = {}
            for seed in range(30):
                spec = self.plan(family, seed)
                self.assertEqual(spec.fr_church, 'paris_basin')
                variants[spec.fr_landmark[0]] = spec
            self.assertEqual(set(variants), target)
            profiles = []
            for design, spec in variants.items():
                with self.subTest(design=design):
                    items = [(spec, -1., 0.)]
                    near, = buildings.build_parts(items, with_lod=True)
                    lite = near[6]
                    collision = buildings.collision_mesh(items)
                    self.assertLess(len(lite[2]), len(near[2]))
                    self.assertLess(len(collision[2]), len(near[2]))
                    self.assertGreater(len(collision[2]), 0)
                    allowance = CATHEDRAL_BUTTRESS_DEPTH_M+.01 if family == 'cathedral' else .04
                    for mesh in (near, lite, collision):
                        vertices = mesh[0]
                        margin = allowance if mesh is near else .04
                        self.assertTrue(np.isfinite(vertices).all())
                        self.assertAlmostEqual(float(vertices[:, 2].max()), spec.fr_landmark[1], places=4)
                        self.assertTrue(np.all(vertices[:, :2].min(0) >= spec.ring.min(0)-margin))
                        self.assertTrue(np.all(vertices[:, :2].max(0) <= spec.ring.max(0)+margin))
                    if family == 'cathedral':
                        self.assertAlmostEqual(float(spec.ring.min(0)[1]-near[0][:, 1].min()),
                                               CATHEDRAL_BUTTRESS_DEPTH_M, places=4)
                    profiles.append(tuple(np.unique(lite[0][:, 2].round(3))))
            self.assertEqual(len(set(profiles)), len(target))

    def test_southern_variants_and_mapped_name_classification(self):
        with patch('house_regions.profile', return_value='mediterranean'):
            cathedrals = {self.plan('religious', seed, name='Cathédrale Saint-Jean').fr_landmark[0] for seed in range(30)}
            self.assertIn('southern', cathedrals)
            manor = self.plan('house', 'm', name='Manoir de la Baume')
            self.assertEqual(manor.fr_landmark[0], 'southern_manor')
            self.assertFalse(manor.fr_house)
            for attrs in ({'class': 'office', 'name': 'Château de France'}, {'name': "Château d’Eau"},
                          {'historic': 'ruins', 'name': 'Château de France'}, {'class': 'chapel', 'name': 'Chapelle'}):
                with self.subTest(attrs=attrs):
                    spec = self.plan('', 'a', **attrs)
                    self.assertIsNone(spec.fr_landmark)
        self.assertEqual(landmarks.kind({'historic': 'castle', 'castle_type': 'fortress'}), 'fort')
        self.assertIsNone(self.plan('cathedral', 'a', facade_material='glass').fr_landmark)
        self.assertIsNone(self.plan('cathedral', 'a', start_date='1995').fr_landmark)
        self.assertIsNone(self.plan('cathedral', 'a', religion='muslim').fr_landmark)
        self.assertIsNone(self.plan('cathedral', 'a', has_parts=True).fr_landmark)

    def test_same_large_footprint_uses_different_church_and_cathedral_models(self):
        ring = footprint(50., 20.)
        where = dict(lat=self.site[0], lon=self.site[1])
        for era, variant in (('gothic', 'parish_spire'), ('romanesque', 'parish_romanesque'),
                             ('baroque', 'parish_classical')):
            with self.subTest(era=era):
                attrs = {'class': 'church', 'architecture': era, 'seed_id': 'same footprint'}
                church = buildings.plan(ring, attrs, **where)
                cathedral = buildings.plan(ring, {**attrs, 'building': 'cathedral'}, **where)
                self.assertEqual(church.fr_landmark[0], variant)
                self.assertEqual(landmarks.DESIGNS[variant].family, 'church')
                self.assertEqual(len(landmarks.DESIGNS[variant].towers), 1)
                self.assertEqual(landmarks.DESIGNS[cathedral.fr_landmark[0]].family, 'cathedral')
                self.assertGreater(cathedral.fr_landmark[1], church.fr_landmark[1])
                for spec in (church, cathedral):
                    near, = buildings.build_parts([(spec, 0., 0.)], with_lod=True)
                    for mesh in (near, near[6]):
                        self.assertAlmostEqual(mesh[0][:, 2].max(), spec.fr_landmark[1], places=4)

    def test_cathedral_height_grows_with_footprint_when_a_height_is_missing(self):
        attrs = {'class': 'cathedral', 'seed_id': 'same region'}
        where = dict(lat=self.site[0], lon=self.site[1])
        totals = [buildings.plan(footprint(half_length, half_width), attrs, **where).fr_landmark[1]
                  for half_length, half_width in ((12., 7.), (30., 12.5), (50., 20.), (60., 25.))]
        self.assertEqual(totals, sorted(set(totals)))
        self.assertGreater(totals[2], 62.)
        self.assertEqual(totals[-1], 88.)
        measured = buildings.plan(footprint(60., 25.), {**attrs, 'height': 36.}, **where)
        self.assertEqual(measured.fr_landmark[1], 36.)

    def test_specific_cathedral_identity_and_ordinary_basilica_names(self):
        cases = (
            ({'class': 'basilica'}, 'church'),
            ({'class': 'religious', 'name': 'Basilique Notre-Dame'}, 'church'),
            ({'class': 'basilica', 'name': 'Basilique cathédrale de Saint-Denis'}, 'cathedral'),
            ({'class': 'religious', 'name': 'Co-cathédrale Notre-Dame'}, 'cathedral'),
            ({'class': 'religious', 'wikidata': 'Q1736171'}, 'cathedral'),
            ({'class': 'religious', '_src_way': 'w72680580'}, 'cathedral'),
            ({'class': 'office', 'name': 'Cathédrale Bureau'}, None),
        )
        for attrs, category in cases:
            with self.subTest(attrs=attrs):
                self.assertEqual(landmarks.kind(attrs), category)
        small = buildings.plan(footprint(12., 6.), {'class': 'religious', 'name': 'Église Saint-Martin'},
                               lat=self.site[0], lon=self.site[1])
        self.assertEqual(small.fr_church, 'paris_basin')
        self.assertIsNone(small.fr_landmark)

    def test_gothic_cathedrals_keep_distinct_fitted_towers_at_mapped_height(self):
        variants = {}
        for seed in range(40):
            spec = self.plan('cathedral', seed, architecture='gothic', height=52.)
            variants[spec.fr_landmark[0]] = spec
        self.assertEqual(set(variants), {'gothic_needle', 'gothic_flanked', 'gothic_twin_spire', 'gothic_crossing'})
        heights = set()
        for variant, spec in variants.items():
            with self.subTest(variant=variant):
                item = (spec, -1., 2.)
                near, = buildings.build_parts([item], with_lod=True)
                lite = near[6]
                collision = buildings.collision_mesh([item])
                self.assertLess(len(near[2]), 4500)
                self.assertLess(len(lite[2]), 400)
                for mesh in (near, lite, collision):
                    self.assertAlmostEqual(mesh[0][:, 2].max(), 54.)
                    self.assertTrue(np.isfinite(mesh[0]).all())
                self.assertLess(spec.height, 52.*.37)
                ridge = 2.+52.*landmarks.DESIGNS[variant].ridge
                slate = lite[4].index("bne_fr_bld_roof_slate_dark")
                roof = lite[0][lite[2][lite[3] == slate]]
                spires = roof[roof[:, :, 2].max(axis=1) > ridge+(54.-ridge)*.25]
                spire_roof_clearance = float(spires[:, :, 2].min())-ridge
                self.assertGreater(spire_roof_clearance, 52.*.12)
                self.assertLess(spire_roof_clearance, 52.*.25)
                self.assertTrue(np.all(lite[0][:, :2].min(0) >= spec.ring.min(0)-1e-6))
                self.assertTrue(np.all(lite[0][:, :2].max(0) <= spec.ring.max(0)+1e-6))
                tips = lite[0][lite[0][:, 2] > 53.95, :2]
                if variant == 'gothic_twin_spire':
                    self.assertGreater(float(np.ptp(tips, axis=0).max()), 6.)
                else:
                    self.assertLess(float(np.ptp(tips, axis=0).max()), 1.)
                heights.add(tuple(np.unique(lite[0][:, 2].round(4))))
        self.assertEqual(len(heights), 4)

    def test_gothic_church_preserves_a_surveyed_eave_without_treating_it_as_the_spire_tip(self):
        spec = self.plan('church', 'Notre-Dame', height=18.5, height_src='ign_bdtopo_eave', _osm_year=1250)
        self.assertEqual(spec.height, 18.5)
        variant, total = spec.fr_landmark
        self.assertIn(variant, landmarks.SPIRED_CATHEDRALS)
        self.assertGreater(total, 40.)
        self.assertLess(total, 50.)
        mesh = buildings.build([(spec, 0., 0.)], lite=True)
        self.assertAlmostEqual(float(mesh[0][:, 2].max()), total, places=5)

    def test_parish_roof_is_independent_of_measured_or_fallback_tower_tip(self):
        for attrs, total in (({}, 24.), ({'tower:height': '31 m'}, 31.),
                             ({'steeple:height': '9', 'steeple:height:reference': 'roof'}, 21.),
                             ({'steeple': 'no'}, 12.)):
            with self.subTest(attrs=attrs):
                spec = self.plan('church', 'parish', height=12., height_src='ign_bdtopo',
                                 roof_rise=3., **attrs)
                self.assertEqual((spec.height, spec.fr_nave_rise), (9., 3.))
                self.assertAlmostEqual(spec.fr_landmark[1], total)
                for mesh in (buildings.build([(spec, -2., 0.)]),
                             buildings.build([(spec, -2., 0.)], lite=True),
                             buildings.collision_mesh([(spec, -2., 0.)])):
                    self.assertAlmostEqual(float(mesh[0][:, 2].max()), total, places=4)

    def test_bayonne_uses_the_nave_eave_and_two_documented_spires(self):
        site = (43.49055, -1.47731)
        ring = footprint(44., 12.)
        for identity in ({'_src_way': 'w72680580'}, {'wikidata': 'Q1736171'},
                         {'name': 'Cathédrale Sainte-Marie de Bayonne'}):
            with self.subTest(identity=identity), patch('house_regions.profile', return_value='basque'):
                spec = buildings.plan(ring, {'class': 'cathedral', 'height': 14.6,
                                            'height_src': 'ign_bdtopo_eave', **identity}, lat=site[0], lon=site[1])
                self.assertEqual(spec.fr_church_era, 'gothic')
                self.assertEqual(spec.fr_landmark, ('bayonne_sainte_marie', 85.))
                self.assertEqual(spec.height, 29.5)
                item = (spec, 0., 0.)
                near, = buildings.build_parts([item], with_lod=True)
                for mesh in (near, near[6], buildings.collision_mesh([item])):
                    vertices = mesh[0]
                    self.assertAlmostEqual(float(vertices[:, 2].max()), 85.)
                    spires = vertices[vertices[:, 2] > 84.95]
                    self.assertGreater(float(np.ptp(spires[:, 1])), 6.)
                    self.assertTrue((spires[:, 0] < -15.).all())

    def test_french_cathedral_survey_roof_and_tagged_total_height_are_distinct(self):
        with patch('house_regions.profile', return_value='southwest'):
            attrs = {'building': 'cathedral', 'architecture': 'gothique', 'roof_shape': 'flat'}
            survey = self.plan('religious', 'survey', height_src='ign_bdtopo', height=24., roof_rise=8., **attrs)
            tagged = self.plan('religious', 'survey', height_src='OpenStreetMap', height=53., **attrs)
            self.assertEqual(survey.height, 16.)
            self.assertIn(survey.fr_landmark[0], landmarks.SPIRED_CATHEDRALS)
            self.assertGreater(survey.fr_landmark[1], 50.)
            self.assertEqual(tagged.fr_landmark, (survey.fr_landmark[0], 53.))

    def test_missing_cathedral_part_heights_fall_back_to_one_complete_model(self):
        frame = geodesy.EnuFrame(*self.site)
        ring = [[-28., -9.], [28., -9.], [28., 9.], [-28., 9.], [-28., -9.]]
        lat, lon, _ = frame.enu_to_geodetic(*np.asarray(ring).T, 0.)
        layer = mapgeom.build('buildings', np.array(['cathedral']),
                              [(mapgeom.POLYGON, [[np.column_stack((lon, lat))]])])
        layer.attrs.update({'class': np.array(['church']), 'building': np.array(['cathedral']),
                            'has_parts': np.array([True]), 'start_date': np.array(['1250'])})
        with patch.object(buildings, 'ground_pieces', side_effect=AssertionError('cathedral split into pieces')):
            items = buildings.tile_buildings(frame, -45., -20., 45., 20., [layer],
                                             lambda lat, lon: np.zeros_like(lat), structures=({}, []))
        (spec, _, _), = items
        self.assertEqual(spec.fr_church_era, 'gothic')
        self.assertIn(spec.fr_landmark[0], landmarks.SPIRED_CATHEDRALS)

    def test_dijon_footprints_use_centred_spires_and_their_own_west_towers(self):
        frame = geodesy.EnuFrame(47.321414, 5.034913)
        ring = footprint(34., 11.)
        lat, lon, _ = frame.enu_to_geodetic(*np.vstack((ring, ring[0])).T, 0.)
        shape = (mapgeom.POLYGON, [[np.column_stack((lon, lat))]])
        flat = lambda lat, _: np.zeros_like(lat)
        sites = (
            ('cathedral', 'w41495874', 'dijon_saint_benigne', 30.4, 93., 2),
            ('church', 'w41514630', 'dijon_notre_dame', 18.5, 18.5/.41, 1),
        )
        for label, way, variant, eave, tip, caps in sites:
            with self.subTest(variant=variant):
                layer = mapgeom.build('buildings', np.array([way]), [shape])
                layer.attrs.update({'class': np.array([label]), 'src_record': np.array([way+'@15']),
                                    'height': np.array([eave]), 'height_src': np.array(['ign_bdtopo_eave'])})
                (item,) = buildings.tile_buildings(frame, -50., -25., 50., 25., [layer], flat, structures=({}, []))
                spec = item[0]
                self.assertEqual(spec.fr_landmark, (variant, tip))
                self.assertEqual(spec.height, eave)
                centre, axis, length, half = buildings.oriented_box(spec.ring)
                across = np.array((-axis[1], axis[0]))
                design = landmarks.DESIGNS[variant]
                towers = landmarks._crossing_towers(spec.ring, centre, axis, across, length, half,
                                                   design.towers, landmarks._west(axis, spec.seed))
                self.assertEqual([form for _, form, _, _ in towers], ['gothic_crossing']+['belfry_cap']*caps)
                self.assertTrue(all(p[0] < centre[0] for _, _, p, _ in towers[1:]))
                near, = buildings.build_parts([item], with_lod=True)
                ground = buildings.base_z(*item)
                for mesh in (near, near[6], buildings.collision_mesh([item])):
                    xyz = mesh[0]
                    self.assertAlmostEqual(float(xyz[:, 2].max()), ground+tip, places=4)
                    np.testing.assert_allclose(xyz[xyz[:, 2].argmax(), :2], centre, atol=.8)

    def test_other_dated_cathedrals_choose_round_arch_designs(self):
        for year, name in ((1080, 'romanesque'), (1570, 'classical_cathedral'), (1710, 'classical_cathedral')):
            with self.subTest(year=year):
                spec = self.plan('cathedral', 'historic', _osm_year=year, height=36.)
                self.assertEqual(spec.fr_landmark[0], name)
                self.assertFalse(landmarks.DESIGNS[name].pointed)
                near = buildings.build([(spec, 0., 0.)])
                lite = buildings.build([(spec, 0., 0.)], lite=True)
                self.assertEqual(float(near[0][:, 2].max()), 36.)
                self.assertEqual(float(lite[0][:, 2].max()), 36.)

    def test_mapped_parts_keep_their_shapes_and_get_near_detail(self):
        frame = geodesy.EnuFrame(*self.site)

        def layer(name, ids, rings, **attrs):
            shapes = []
            for ring in rings:
                closed = np.vstack((ring, ring[0]))
                lat, lon, _ = frame.enu_to_geodetic(*closed.T, np.zeros(len(closed)))
                shapes.append((mapgeom.POLYGON, [[np.column_stack((lon, lat))]]))
            result = mapgeom.build(name, np.array(ids), shapes)
            result.attrs.update({k: np.array(v) for k, v in attrs.items()})
            return result

        outlines = layer('buildings', ['cathedral'], [footprint(32., 10.)],
                         **{'class': ['cathedral'], 'has_parts': [True]})
        rings = [footprint(10., 9.) + (x, 0.) for x in (-18., 4.)]
        parts = layer('building_parts', ['tower', 'nave'], rings, building_id=['cathedral']*2,
                      height=[51., 37.], min_height=[0., 0.], roof_shape=['flat', 'gabled'], roof_height=[0., 12.])
        flat = lambda lat, lon: np.zeros_like(lat)
        items = buildings.tile_buildings(frame, -50., -30., 50., 30., [outlines], flat, part_layers=[parts])
        self.assertEqual(len(items), 2)
        self.assertEqual({spec.fr_landmark_part for spec, _, _ in items}, {'front', 'body'})
        self.assertEqual({spec.roof for spec, _, _ in items}, {'flat', 'gabled'})
        self.assertTrue(all(spec.fr_landmark is None for spec, _, _ in items))
        near = buildings.build(items)
        lite = buildings.build(items, lite=True)
        self.assertIn('bne_fr_house_glass', {near[4][int(i)] for i in near[3]})
        self.assertAlmostEqual(float(near[0][:, 2].max()), float(lite[0][:, 2].max()), places=3)


if __name__ == '__main__':
    unittest.main()
