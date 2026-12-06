"""French substitution numbers retain exact directed sign evidence."""

from unittest.mock import patch
import unittest

import numpy as np

import frsubstitution as routes
from tools import build_fr_substitution_refs as builder
from tools import build_sign_tags as shards


class SubstitutionRoutesTests(unittest.TestCase):
    def test_complete_tokens_only(self):
        self.assertEqual(routes.tokens('  [S 11] '), ('S11',))
        self.assertEqual(routes.tokens('s 3 – s13; S 10'), ('S3', 'S13', 'S10'))
        self.assertEqual(routes.tokens('S5 S 7'), ('S5', 'S7'))
        for raw in ('S 4 PL', 'SORTIE S4', 'Nantes S9', 'S-30', 'D 15', 'S4X', 'S 1234'):
            self.assertEqual(routes.tokens(raw), (), raw)

    def test_direction_and_unanimous_lane_only_evidence(self):
        tags = {'ref': 'S 17', 'junction:ref': 'S 16', 'destination:ref': 'S 1',
                'destination:ref:backward': 'N 12;S 2', 'destination:ref:to:backward': 'S 9',
                'destination:lanes:backward': 'Angers;[S 5]|Angers;S 5;S 8',
                'destination:forward': 'Paris;[S 15]'}
        self.assertEqual(routes.source_refs(tags, -1), ('S2', 'S9', 'S5'))
        self.assertEqual(routes.source_refs(tags, 1), ('S1', 'S15'))
        self.assertEqual(routes.source_refs(tags, 0), ())
        self.assertEqual(routes.source_refs({'ref': 'S 7', 'junction:ref': 'S 4'}, 1), ())
        label = {'ref': '', 'names': ['Nantes'], 'routes': ['S5']}
        new = routes.with_source(label, {'destination:ref:lanes': 'S5|N 12'}, 1)
        self.assertEqual(new['fr_itineraries'], [])

    def test_compact_supplement_retains_existing_routes_and_requires_same_sign(self):
        leg = {'ref': '', 'names': ['Abbeville', 'Amiens', 'Paris'], 'routes': ['N 416']}
        packed = {'id': -41, 'k': 'exit', 'lon': 1.6, 'lat': 50.7,
                  'd': {'label': leg, 'main_ids': [4, 5], 'ramp_id': 41}}
        ramps = [(41, [3, 4], {'oneway': 'yes', 'destination': 'Abbeville;Amiens;Paris;Pendé;[S2]'})]
        rows = list(builder.supplement([packed], [], ramps))
        self.assertEqual([r['refs'] for r in rows], [['S2']])
        row = dict(rows[0], legend=list(rows[0]['legend']))
        actual = {**packed, 'exit': packed['d']}
        with patch.object(routes, '_load', return_value=('test', {-41: [row]})):
            changed, = routes.enrich([actual])
            self.assertEqual(changed['exit']['label'], dict(leg, fr_itineraries=['S2']))
            self.assertNotIn('fr_itineraries', actual['exit']['label'])
            for override in (
                dict(actual, lon=1.65), dict(actual, id=-42),
                dict(actual, exit=dict(actual['exit'], ramp_id=42)),
                dict(actual, exit=dict(actual['exit'], fr_reference='photo')),
                dict(actual, exit=dict(actual['exit'], label=dict(leg, names=['New mapped label']))),
                dict(actual, exit=dict(actual['exit'], label=dict(leg, fr_itineraries=[]))),
                dict(actual, exit=dict(actual['exit'], label=dict(leg, fr_itineraries=['S4']))),
            ):
                self.assertIs(routes.enrich([override])[0], override)

    def test_new_french_compact_exit_keeps_refs_past_the_ordinary_legend_cap(self):
        label = {'ref': '11', 'routes': ['N 19'], 'names': ['A', 'B', 'C']}
        extra = {'label': label, 'approach': [[6.85, 47.595], [6.856, 47.595]],
                 'ramp': [[6.856, 47.595], [6.857, 47.596]], 'main_ids': [1],
                 'ramp_id': 2, 'side': 1, 'main_id': 1, 'main_tags': {'highway': 'motorway', 'ref': 'A 36'},
                 'ramp_tags': {'highway': 'motorway_link', 'destination': 'A;B;C;D;E;F;S 9'}}
        obj = {'id': -2, 'lon': 6.856, 'lat': 47.595, 'ways': [extra]}
        standard, = shards.exit_records([obj])
        french, = shards.exit_records([obj], overlay=True)
        self.assertEqual(french['id'], standard['id'])
        self.assertEqual(french['d']['label']['routes'], ['N 19'])
        self.assertEqual(french['d']['label']['fr_full_names'], ['A', 'B', 'C', 'D', 'E', 'F'])
        self.assertNotIn('fr_itineraries', standard['d']['label'])
        self.assertEqual(french['d']['label']['fr_itineraries'], ['S9'])

    def test_french_through_labels_add_metadata_without_renumbering_global_records(self):
        places = shards.Places(np.array([1, 2], np.int64), np.array([1.6, 1.61]), np.array([50.7, 50.7]))
        t = {'highway': 'motorway', 'ref': 'A 16', 'destination': 'Blois;Tours;Angers;[S 4]'}
        ways = [(31, np.array([1, 2], np.int64), t)]
        ordinary, = shards.through(ways, [], {}, places)
        scoped, = shards.through(ways, [], {}, places, overlay=True)
        self.assertEqual(ordinary['id'], scoped['id'])
        self.assertEqual(scoped['d']['label']['routes'], ['A 16'])
        self.assertEqual(scoped['d']['label']['fr_itineraries'], ['S4'])
        self.assertNotIn('fr_itineraries', ordinary['d']['label'])


if __name__ == '__main__':
    unittest.main()
