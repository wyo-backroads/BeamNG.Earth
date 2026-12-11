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
