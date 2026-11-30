"""Mapped French service amenities use a directed source and preserve live exit data."""
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

import frservices
import signshards
from test_sign_layout import FRAME, fixture, flat, ll

_builder_spec = importlib.util.spec_from_file_location(
    'build_fr_service_areas', Path(__file__).resolve().parents[2] / 'tools/build_fr_service_areas.py')
_builder = importlib.util.module_from_spec(_builder_spec)
_builder_spec.loader.exec_module(_builder)


class FrenchServiceAreasTest(unittest.TestCase):
    def setUp(self):
        objects, _, self.context = fixture()
        self.exit = objects[0]
        self.exit['exit']['label'] = {'ref': '15', 'names': ['Test town'], 'routes': []}
        extra = self.exit['exit']
        self.row = {
            'ramp_id': extra['ramp_id'], 'junction': extra['approach'][-1], 'travel': [1., 0.],
            'main_ids': extra['main_ids'], 'name': 'Aire de Test', 'icons': ['fuel', 'toilets'],
        }

    def test_enrich_requires_exact_directed_geometry(self):
        extra = self.exit['exit']
        original = extra['label']
        other_way = dict(self.exit, exit=dict(extra, main_ids=[911]))
        reverse = dict(self.exit, exit=dict(extra, approach=[ll(100., 0.), ll(0., 0.)]))
        new_junction = dict(self.exit, exit=dict(extra, approach=[ll(-500., 0.), ll(-120., 0.)]))
        with patch.object(frservices, '_catalogue', return_value=({}, {self.row['ramp_id']: self.row})):
            applied, *unrelated = frservices.enrich(
                [self.exit, other_way, reverse, new_junction], FRAME, (-500., -500., 500., 500.))
        self.assertEqual(unrelated, [other_way, reverse, new_junction])
        self.assertEqual(set(original), {'ref', 'names', 'routes'})
        self.assertEqual(applied['exit']['approach'], extra['approach'])
        self.assertEqual(applied['exit']['label']['names'], ['Test town'])
        self.assertEqual(frservices.names(applied['exit']['label']), ['Aire de Test'])
        self.assertEqual(frservices.icons_for(applied['exit']['label']), ('fuel', 'toilets'))

    def test_verified_fallback_draws_once_and_keeps_existing_directed_source(self):
        row = dict(self.row, fallback=dict(self.exit['exit'], main_tags={'highway': 'motorway'}))
        tile = signshards.tile(*reversed(row['junction']))
        box = (-1000., -150., -725., 150.)
        index = ({tile: [row]}, {row['ramp_id']: row})
        with patch.object(frservices, '_catalogue', return_value=index), patch(
                'euguardrails.country_at', return_value='FR'):
            result = frservices.placements(FRAME, [], self.context, box, flat, (), False, [])
            self.assertEqual(len(result), 1)
            self.assertEqual(result[0]['icons'], ('fuel', 'toilets'))
            self.assertEqual(result[0]['distance'], '800 m')
            self.assertEqual(frservices.placements(FRAME, [], self.context, (-725., -150., 0., 150.),
                                                   flat, (), False, []), [])
            self.assertEqual(list(frservices._fallbacks([self.exit], FRAME, box)), [])
        self.assertIsNotNone(frservices.mesh(result, (0., 0., 0.)))

    def test_empty_or_unknown_amenities_use_parking_only(self):
        self.assertEqual(frservices.icons_for({}), ('parking',))
        self.assertEqual(frservices.icons_for({'fr_service_icons': ['made up']}), ('parking',))

    def test_blocked_advance_moves_to_one_neighbouring_tile(self):
        self.exit['exit']['label']['fr_services'] = ['Aire de Test']
        bridge = {'deck': True, 'n': [[-800., -60., 7.], [-800., 60., 7.]], 'w': 12.}
        boxes = [(-1000., -150., -775., 150.), (-775., -150., -600., 150.)]
        with patch('euguardrails.country_at', return_value='FR'):
            a, b = [frservices.placements(FRAME, [self.exit], self.context, box, flat, (bridge,), False, [])
                    for box in boxes]
        self.assertEqual(a, [])
        self.assertEqual([sign['distance'] for sign in b], ['750 m'])

    def test_all_known_amenities_fit_the_three_icon_rows(self):
        known = tuple(frservices.ICONS)
        self.assertEqual(frservices.icons_for({'fr_service_icons': known}), known)
        self.assertLess(frservices.size('Aire de Test', known)[1], 4.3)

    def test_multi_link_access_requires_one_directed_connection_into_area(self):
        coords = {1: (0., 0.), 2: (.001, 0.), 3: (.0015, .0004), 4: (.002, .0008), 5: (.002, .0003)}
        point = coords[4]
        ring = [(.0019, .0007), (.0021, .0007), (.0021, .0009), (.0019, .0009), (.0019, .0007)]
        index = {_builder.block(point): [('w40', point, ring, 'Aire de Test', 'rest_area', {'toilets'})]}
        main = [(10, (1, 2), {'highway': 'motorway'})]
        tags = {'highway': 'motorway_link', 'oneway': 'yes'}
        ramp = (20, (2, 3), tags)
        reverse_geometry = (30, (4, 3), dict(tags, oneway='-1'))
        result = _builder.connected_sites(index, main, [ramp, reverse_geometry], coords)
        hit, path = result[20]
        self.assertEqual((hit[2], path), ('w40', [2, 3, 4]))
        for links in ([reverse_geometry, (31, (3, 5), tags)], [(30, (4, 3), tags)],
                      [(30, (3, 2, 4), tags)]):
            self.assertEqual(_builder.connected_sites(index, main, [ramp, *links], coords), {})
