"""Specialized structures claim only their matching building outlines."""
import json
from unittest import TestCase
from unittest.mock import patch
import numpy as np

import buildings
import frtollsites
import geodesy
import mapgeom as mg
import worldprops
from test_worldprops import FakeMD, box, feats


class SpecializedOwnershipTest(TestCase):
    def setUp(self):
        lookup = patch('countrybounds.bundled')
        lookup.start().return_value.at.return_value = 'FR'
        self.addCleanup(lookup.stop)
        self.frame = geodesy.EnuFrame(48.6, 7.7)
        self.tile = (0., 0., 256., 256.)

    def test_generic_wallless_canopy_only_at_the_toll(self):
        layer = feats('buildings', [
            ('canopy', box(100., 100., 20., 20.), {'class': 'yes', 'tags': json.dumps({'wall': 'no'})}),
            ('office', box(100., 100., 25., 25.), {'class': 'yes'}),
            ('shelter', box(130., 100., 20., 20.), {'class': 'yes', 'tags': json.dumps({'wall': 'no'})}),
        ], mg.POLYGON, self.frame)
        with patch.object(buildings, '_stock_toll_points', return_value=((((100., 100.), True),), None)):
            self.assertEqual(buildings.stock_toll_roof_ids(self.frame, self.tile, [layer]), {'canopy'})
        roofs = list(frtollsites._source_roofs(FakeMD({'buildings': layer}), [None], self.frame,
                                               np.array([[100., 100.]])))
        self.assertEqual([r.id for r in roofs if r.replaceable], ['canopy'])

    def test_water_tower_shared_registry_reference_and_containment(self):
        ref = json.dumps({'ref:FR:ANFR': 'registry-1'})
        tower = feats('infrastructure', [
            ('point-id', (100., 100.), {'class': 'water_tower', 'tags': ref, 'src_record': 'n1@2'}),
        ], mg.POINT, self.frame)
        outlines = feats('building_parts', [
            ('part-id', box(100., 100., 20., 20.), {'tags': ref, 'src_record': 'w2@1'}),
            ('other-site', box(130., 100., 20., 20.), {'tags': ref}),
            ('neighbor', box(100., 100., 22., 22.), {'tags': '{}'}),
        ], mg.POLYGON, self.frame)
        with patch('franceroads.ON', True):
            self.assertEqual(worldprops.water_building_ids(self.frame, self.tile, [outlines], [tower]), {'part-id'})

    def test_converted_toll_canopy_keeps_the_verified_lane_as_evidence(self):
        layer = feats('buildings', [
            ('canopy', box(100., 100., 30., 12.), {'class': '', 'src_record': 'w701@2', 'height': 4.4}),
            ('office', box(100., 100., 30., 12.), {'class': '', 'src_record': 'w702@2', 'height': 6., 'num_floors': 2.}),
            ('nearby', box(100., 125., 30., 12.), {'class': '', 'src_record': 'w703@2'}),
        ], mg.POLYGON, self.frame)
        p = (100., 100.)
        points = ((p, True), ((100., 125.), False))
        with patch.object(buildings, '_stock_toll_points', return_value=(points, None)):
            self.assertEqual(buildings.stock_toll_roof_ids(self.frame, self.tile, [layer]), {'canopy'})
        roofs = frtollsites._source_roofs(FakeMD({'buildings': layer}), [None], self.frame,
                                        np.array([p, (100., 125.)]), [p])
        self.assertEqual([r.id for r in roofs if r.replaceable], ['canopy'])

    def test_converted_water_tower_needs_matching_height_and_compact_centered_shell(self):
        tower = feats('infrastructure', [
            ('tower-point', (100., 100.), {'class': 'water_tower', 'height': 42.}),
        ], mg.POINT, self.frame)
        typed = {'class': '', 'height': 42., 'height_src': 'OpenStreetMap'}
        layer = feats('buildings', [
            ('tower-shell', box(100., 100., 10., 10.), typed),
            ('offset', box(104., 100., 10., 10.), typed),
            ('large', box(100., 100., 39., 42.), typed),
            ('office', box(100., 100., 10., 10.), dict(typed, num_floors=12.)),
            ('different', box(100., 100., 10., 10.), dict(typed, height=35.)),
        ], mg.POLYGON, self.frame)
        with patch('franceroads.ON', True):
            self.assertEqual(worldprops.water_building_ids(self.frame, self.tile, [layer], [tower]), {'tower-shell'})

    def test_round_tower_geometry_survives_missing_height_and_new_survey(self):
        tower = feats('infrastructure', [
            ('node', (102., 100.), {'class': 'water_tower'}),
            ('node2', (150., 100.), {'class': 'water_tower', 'height': 40.}),
        ], mg.POINT, self.frame)
        def circular(x):
            return [(x + u, 100. + v) for u, v in
                    [(5, 0), (3.5, 3.5), (0, 5), (-3.5, 3.5), (-5, 0), (-3.5, -3.5), (0, -5), (3.5, -3.5), (5, 0)]]
        outlines = feats('buildings', [
            ('no-height', circular(102.), {}),
            ('survey', circular(150.), {'height_src': 'ign_bdtopo', 'height': 33., 'num_floors': 8.}),
            ('pump', circular(102.), {'class': 'pumping_station'}),
            ('office', box(150., 100., 12., 12.), {'height': 33., 'num_floors': 8.}),
        ], mg.POLYGON, self.frame)
        with patch('franceroads.ON', True):
            self.assertEqual(worldprops.water_building_ids(self.frame, self.tile, [outlines], [tower]),
                             {'no-height', 'survey'})

    def test_elevated_shell_over_two_booths_and_its_parts_do_not_escape(self):
        roof = feats('buildings', [
            ('canopy', box(100., 100., 54., 16.), {'class': 'roof'}),
            ('gallery', box(95., 100., 95., 6.), {'level': 2., 'class': ''}),
            ('offices', box(95., 100., 95., 6.), {'level': 2., 'class': 'office'}),
            ('annex', box(130., 106., 20., 20.), {'level': 2.}),
        ], mg.POLYGON, self.frame)
        parts = feats('building_parts', [
            ('high', box(100., 100., 54., 16.), {'min_height': 6.}),
            ('linked', box(135., 100., 4., 4.), {'building_id': 'gallery'}),
        ], mg.POLYGON, self.frame)
        points = (((91., 100.), True), ((109., 100.), True))
        with patch.object(buildings, '_stock_toll_points', return_value=(points, None)):
            self.assertEqual(buildings.stock_toll_roof_ids(self.frame, self.tile, [roof, parts]),
                             {'canopy', 'high', 'gallery', 'linked'})

    def test_only_twin_tall_legs_at_mapped_pylon_station_are_owned(self):
        from types import SimpleNamespace
        support = feats('infrastructure', [
            ('station', (100., 100.), {'class': 'bridge_support', 'tags': '{"bridge:support":"pylon"}'}),
        ], mg.POINT, self.frame)
        cable = feats('infrastructure', [
            ('stayed', [(100., 0.), (100., 100.), (100., 240.)],
             {'class': 'bridge', 'tags': '{"bridge:structure":"cable-stayed"}'}),
        ], mg.LINE, self.frame)
        shells = feats('buildings', [
            ('west', box(78., 100., 12., 11.), {'class': 'service', 'height': 145.}),
            ('east', box(122., 100., 12., 11.), {'height': 144.}),
            ('low', box(104., 100., 5., 8.), {'height': 12.}),
            ('unrelated', box(110., 120., 9., 9.), {'height': 144.}),
        ], mg.POLYGON, self.frame)
        cells = [SimpleNamespace(layers=dict(buildings=shells, infrastructure=support)),
                 SimpleNamespace(layers=dict(infrastructure=cable))]
        with patch('franceroads.ON', True):
            decisions = buildings._specialized_building_ids(self.frame, self.tile, cells)
            self.assertEqual(frozenset.union(*decisions), {'east', 'west'})
            self.assertFalse(frozenset.union(*buildings._specialized_building_ids(self.frame, self.tile, cells[:1])))

    def test_foundation_samples_the_actual_support_and_preserves_height(self):
        layer = feats('infrastructure', [('t', (100., 100.), {'height': 36., 'class': 'water_tower'})],
                      mg.POINT, self.frame)
        terrain = lambda x, y: 5. + (x - 100.) * .25
        with patch('franceroads.ON', True):
            rows, _ = worldprops.tile_props(self.frame, 0, 0, FakeMD({'infrastructure': layer}),
                                            lambda x, y: x * 0., ground=terrain)
        self.assertLessEqual(rows[0][3] - 2., 5. - .25 * 2.73)
        self.assertGreaterEqual(rows[0][3] + .18, 5. + .25 * 2.73)
        self.assertEqual(rows[0][6], 36.)

    def test_survey_inferred_business_does_not_override_positive_toll_evidence(self):
        survey = {'class': 'commercial', 'num_floors': 1., 'height': 7., 'level': 1.,
                  '_bdtopo_floors': True, '_bdtopo_business': True, 'src_record': 'w600@2'}
        roof = feats('buildings', [
            ('toll', box(50., 40., 30., 12.), survey),
            ('office', box(50., 40., 30., 12.), dict(survey, _bdtopo_business=False)),
            ('elsewhere', box(80., 40., 30., 12.), survey),
        ], mg.POLYGON, self.frame)
        with patch.object(buildings, '_stock_toll_points', return_value=((((50., 40.), True),), None)):
            self.assertEqual(buildings.stock_toll_roof_ids(self.frame, self.tile, [roof]), {'toll'})

    def test_attached_mast_does_not_get_a_second_ground_structure(self):
        tower = feats('infrastructure', [
            ('tower', (102., 100.), {'class': 'water_tower', 'height': 42.}),
            ('antenna', (102., 100.), {'class': 'communication_tower', 'height': 59.,
                                       'tags': '{"min_height":"49","man_made":"mast"}'}),
        ], mg.POINT, self.frame)
        with patch('franceroads.ON', True):
            props, _ = worldprops.tile_props(self.frame, 0, 0, FakeMD({'infrastructure': tower}),
                                             lambda x, y: x * 0., ground=lambda x, y: x * 0. + 10.)
        mast, water = props
        self.assertEqual(mast[6], 17.)
        self.assertAlmostEqual(mast[3], water[3] + water[6], delta=.02)
        self.assertEqual(water[6], 42.)

    def test_matched_shell_does_not_reach_visual_or_physics_mesh(self):
        tower = feats('infrastructure', [
            ('infra', (52., 52.), {'class': 'water_tower', 'src_record': 'w999@1'}),
        ], mg.POINT, self.frame)
        layer = feats('buildings', [
            ('shell', box(52., 52., 10., 10.), {'src_record': 'w999@2', 'height': 30.}),
            ('shed', box(85., 85., 8., 8.), {'class': 'shed', 'height': 4.}),
        ], mg.POLYGON, self.frame)
        with patch('franceroads.ON', True):
            skip = worldprops.water_building_ids(self.frame, self.tile, [layer], [tower])
            items = buildings.tile_buildings(self.frame, *self.tile, [layer], lambda x, y: x * 0., skip=skip)
        self.assertEqual(len(items), 1)
        for mesh in (buildings.build(items), buildings.build(items, lite=True), buildings.collision_mesh(items)):
            self.assertGreater(np.asarray(mesh[0])[:, 0].min(), 70.)

    def test_typed_tank_copy_consumed_once(self):
        t = np.linspace(0, 2*np.pi, 25)
        ring = 12.*np.column_stack((np.cos(t), np.sin(t))) + [100., 100.]
        at = {'class': 'storage_tank', 'height': 14.}
        layer = feats('buildings', [('tank', ring, at)], mg.POLYGON, self.frame)
        with patch('franceroads.ON', True):
            items = buildings.tile_buildings(self.frame, *self.tile, [layer], lambda x, y: x * 0.,
                                             tanks=[(ring, at), (ring + [30., 0.], at)])
        self.assertEqual([s.cls for s, _, _ in items], ['tank', 'tank'])
        import frstructureowners
        from types import SimpleNamespace
        cell = SimpleNamespace(layers={'buildings': layer})
        claims = list(frstructureowners.emitted_claims(self.frame, self.tile, [cell], items))
        self.assertEqual([c.kind for c in claims], ['industrial_tank', 'industrial_tank'])
        self.assertEqual(claims[0].aliases, ('tank',))
