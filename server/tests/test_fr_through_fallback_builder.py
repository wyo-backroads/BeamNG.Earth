"""Offline mainline inference needs a measured, unambiguous directed path."""
import gzip
import json
import math
from pathlib import Path
import sys
import unittest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
import build_fr_through_fallbacks as build


BASE_LON = 2.
LAT = 48.
SCALE = 111320.*math.cos(math.radians(LAT))


def coord(x, y=0.):
    return BASE_LON+x/SCALE, LAT+y/111320.


def main(wid, nodes, **tags):
    return wid, nodes, dict({'highway': 'motorway', 'oneway': 'yes', 'ref': 'A 26'}, **tags)


def ramp(wid, nodes, **tags):
    return wid, nodes, dict({'highway': 'motorway_link', 'oneway': 'yes'}, **tags)


class ThroughFallbackBuilderTest(unittest.TestCase):
    def setUp(self):
        self.coords = {i: coord(x) for i, x in enumerate((-130., 0., 100., 600., 1000., 1300.), 1)}
        self.coords[10] = coord(100., 450.)
        self.agree = [main(11, [1, 2], destination='Calais;Arras', **{'destination:distance': '87 km;12 km'}),
                      main(12, [2, 3, 4, 5]), main(13, [5, 6], destination='CALAIS;Arras', direction='NORTH')]

    def test_matching_explicit_ends_sign_only_the_blank_way(self):
        row, = build.records(self.agree, [], self.coords)
        extra = row['through']
        self.assertAlmostEqual(row['lon'], coord(500.)[0])
        self.assertEqual(extra['main_ids'], [12])
        self.assertEqual(extra['fr_source_ways'], [11, 13])
        self.assertEqual(extra['fr_inference'], 'agreeing_anchors')
        self.assertEqual(extra['label'], {'ref': '', 'names': ['Calais', 'Arras'], 'routes': ['A 26'], 'direction': ''})
        self.assertEqual(self.agree[0][2]['destination:distance'], '87 km;12 km')
        self.assertEqual(build.records(self.agree[::-1], [], self.coords), [row])

    def test_conflicting_or_ambiguous_mapped_labels_do_not_get_replaced(self):
        for change in ({'destination': 'Calais;Lille'}, {'destination:lanes': 'Calais|Arras'},
                       {'destination': 'Calais;Arras', 'ref': 'A 1'}):
            with self.subTest(change=change):
                roads = [*self.agree[:2], main(13, [5, 6], **change)]
                self.assertEqual(build.records(roads, [], self.coords), [])
        tagged_gap = [self.agree[0], main(12, [2, 3, 4, 5], **{'destination:lanes': 'Calais|Arras'}), self.agree[2]]
        self.assertEqual(build.records(tagged_gap, [], self.coords), [])

    def test_a_join_needs_exact_osm_nodes_and_a_forward_mainline(self):
        match_only_on_map = dict(self.coords)
        match_only_on_map[19] = self.coords[5]
        split = [*self.agree[:2], main(13, [19, 6], destination='Calais;Arras')]
        self.assertEqual(build.records(split, [], match_only_on_map), [])
        self.assertEqual(build.records([*self.agree, main(14, [3, 10], ref='A 1')], [], self.coords), [])
        reverse = [*self.agree[:2], main(13, [6, 5], oneway='-1', **{'destination:backward': 'Calais;Arras'})]
        self.assertEqual(len(build.records(reverse, [], self.coords)), 1)
        direction = dict(self.coords)
        direction[6] = coord(1000., -260.)
        self.assertEqual(build.records(self.agree, [], direction), [])

    def test_only_distant_separate_ramps_can_share_the_route(self):
        self.assertEqual(len(build.records(self.agree, [ramp(14, [2, 10])], self.coords)), 1)
        self.assertEqual(build.records(self.agree, [ramp(14, [4, 10])], self.coords), [])
        self.assertEqual(build.records(self.agree, [ramp(14, [2, 10], ref='A26')], self.coords), [])

    def test_numbered_corsican_routes_use_the_same_exact_evidence(self):
        roads = [(wid, nodes, dict(tags, highway='trunk', ref='T 20')) for wid, nodes, tags in self.agree]
        row, = build.records(roads, [], self.coords)
        self.assertEqual(row['through']['label']['routes'], ['T 20'])

    def test_connected_bridge_can_support_a_gap_and_keeps_the_current_european_route_refs(self):
        roads = [self.agree[0], main(12, [2, 3, 4, 5], bridge='viaduct', int_ref='E 15;E 17'), self.agree[2]]
        row, = build.records(roads, [], self.coords)
        self.assertEqual(row['through']['main_ids'], [12])
        self.assertEqual(row['through']['label']['routes'], ['A 26', 'E 15', 'E 17'])
        for key in ('tunnel', 'covered'):
            roads[1] = main(12, [2, 3, 4, 5], bridge='viaduct', **{key: 'yes'})
            self.assertEqual(build.records(roads, [], self.coords), [])

    def test_explicit_bridge_labels_keep_their_exact_way_and_paired_exits_take_precedence(self):
        bridge = main(12, [2, 3, 4, 5], bridge='viaduct', destination='Calais;Arras', int_ref='E 15')
        row, = build.mapped_bridges([bridge], self.coords)
        extra = row['through']
        self.assertEqual(extra['fr_inference'], 'mapped_bridge')
        self.assertEqual(extra['main_ids'], [12])
        self.assertEqual(extra['label']['names'], ['Calais', 'Arras'])
        self.assertEqual(extra['label']['routes'], ['A 26', 'E 15'])
        self.assertGreater(extra['approach'][-1][0], extra['approach'][0][0])
        tagged = [main(12, [2, 3, 4, 5], bridge='viaduct', destination='Calais', covered='yes')]
        self.assertEqual(list(build.mapped_bridges(tagged, self.coords)), [])
        end = coord(980.)
        paired = {'lon': end[0], 'lat': end[1], 'ways': [{'approach': [coord(0.), end],
                   'main_ids': [12], 'through_label': extra['label'],
                   'label': {'ref': '9', 'names': ['Rocade'], 'routes': []}}]}
        self.assertEqual(list(build.mapped_bridges([bridge], self.coords, exits=[paired])), [])

    def test_one_sided_short_advance_requires_blank_proof_behind_it(self):
        coords = {i: coord(x) for i, x in enumerate((-200., 0., 350., 620., 1500., 1680.), 1)}
        blank = [main(11, [2, 3, 4]), main(12, [4, 5]), main(13, [5, 6], destination='Calais')]
        row, = build.records(blank, [], coords)
        self.assertAlmostEqual(row['lon'], coord(850.)[0], places=7)
        self.assertEqual(row['through']['fr_inference'], 'direct_continuation')
        self.assertEqual(row['through']['fr_source_ways'], [13])
        self.assertEqual(build.records(blank[1:], [], coords), [])
        incompatible = [main(11, [2, 3, 4], destination='Lille'), *blank[1:]]
        self.assertEqual(build.records(incompatible, [], coords), [])
        conflicting_farther_back = [main(9, [1, 2], destination='Lille'), *blank]
        self.assertEqual(build.records(conflicting_farther_back, [], coords), [])
        compatible = [main(9, [1, 2], destination='Calais'), *blank]
        proven, = build.records(compatible, [], coords)
        self.assertEqual(proven['through']['fr_inference'], 'agreeing_anchors')

    def test_dataset_retains_both_classes_and_same_source_as_the_overlay(self):
        directory = ROOT/'server'/'data'
        with gzip.open(directory/'fr_through_fallbacks.json.gz', 'rt', encoding='utf-8') as stream:
            data = json.load(stream)
        manifest = json.loads((directory/'fr_signs'/'manifest.json').read_text(encoding='utf-8'))
        self.assertEqual(data['source'], manifest['source'])
        self.assertEqual(data['format'], 1)
        self.assertEqual(set(data['counts']), {'agreeing_anchors', 'direct_continuation', 'mapped_bridge'})
        self.assertEqual(sum(data['counts'].values()), len({obj['id'] for obj in data['through']}))


if __name__ == '__main__':
    unittest.main()
