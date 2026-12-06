"""Live route metadata and bounded context for French roundabouts."""

import gzip
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

import frrouteinfo
import geodesy
import mapgeom
import poleprofiles
import roads

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
import build_fr_roundabout_link_routes


def _mock_ref_layer(ids, refs):
    return SimpleNamespace(ids=ids, attrs={'routes_txt': refs})


class FrenchRouteInfoTest(unittest.TestCase):
    def test_roundabout_fallback_keeps_only_direct_unrestricted_street_names(self):
        fields = SimpleNamespace(attrs={'name': ['Place de la Gare', 'Rue du Verger', 'Rue Fermée', 'Bretelle'],
                                        'osm_access': ['', 'private', 'yes', ''],
                                        'osm_motorcar': ['', 'yes', 'no', '']})
        cases = [('main', 'primary', False), ('residential', 'residential', False),
                 ('closed', 'tertiary', False), ('link', 'primary', True)]
        sources = {fid: (fields, i, SimpleNamespace(cls=cls, link=link))
                   for i, (fid, cls, link) in enumerate(cases)}
        self.assertEqual(frrouteinfo.collect(sources, sources, {}), {})
        rows = frrouteinfo.collect(sources, sources, {}, roundabout_names=True)
        self.assertEqual({fid: row['roundabout_exit_name'] for fid, row in rows.items() if 'roundabout_exit_name' in row},
                         {'main': 'Place de la Gare', 'residential': 'Rue du Verger'})
        self.assertTrue(rows['closed']['roundabout_restricted'])
        self.assertNotIn('link', rows)

    def test_refs_match_exact_segments_and_local_lane_section_ranges(self):
        features = SimpleNamespace(attrs={'name': ['Rue à côté', 'D 86', '', 'Voie rapide nommée', '', '']})
        sources = {fid: (features, i, SimpleNamespace(cls=cls, link=False))
                   for i, (fid, cls) in enumerate((
                       ('a', 'primary'), ('b', 'secondary'), ('a~lanes500000000-1000000000', 'primary'),
                       ('c', 'secondary'), ('m', 'motorway'), ('x', 'trunk')))}
        routes = _mock_ref_layer(['a', 'b'], ['fr:62|D 301|0.0|0.5;fr:62|D 57|0.5|1.0', 'fr:62|D 86|0.0|1.0'])
        with patch.object(frrouteinfo, 'expressways', return_value={46: ('N 118', 'Route nationale')}):
            out = frrouteinfo.collect(sources, sources, {'x': 46}, [routes])
        self.assertNotIn('a', out)
        self.assertEqual(out['a~lanes500000000-1000000000']['ref'], 'D 57')
        self.assertEqual(out['b']['ref'], 'D 86')
        self.assertEqual(out['c']['name'], 'Voie rapide nommée')
        self.assertEqual(out['m']['ref'], '')
        self.assertEqual(out['x'], {'ref': 'N 118', 'expressway': True, 'name': 'Route nationale'})

    def test_explicit_live_flags_take_precedence_over_supplement(self):
        features = SimpleNamespace(attrs={'osm_motorroad': ['no', 'yes'], 'osm_ref': ['D 7', 'N 3']})
        spec = SimpleNamespace(cls='primary', link=False)
        sources = {'a': (features, 0, spec), 'b': (features, 1, spec)}
        with patch.object(frrouteinfo, 'expressways', return_value={1: ('D 7', '')}):
            out = frrouteinfo.collect(sources, sources, {'a': 1})
        self.assertFalse(out['a']['expressway'])
        self.assertTrue(out['b']['expressway'])

    def test_default_overture_provider_recovers_verified_d86_refs_by_osm_way(self):
        f = SimpleNamespace(attrs={})
        spec = SimpleNamespace(cls='tertiary', link=False)
        sources = {'a': (f, 0, spec), 'b': (f, 0, spec)}
        actual = frrouteinfo.collect(sources, sources, {'a': 90928454, 'b': 90928400})
        self.assertEqual(actual, {'a': {'ref': 'D 86', 'expressway': False, 'name': ''}})
        live = _mock_ref_layer(['a'], ['fr:62|D 95|0.0|1.0'])
        self.assertEqual(frrouteinfo.collect(sources, sources, {'a': 90928454}, [live])['a']['ref'], 'D 95')

    def test_exact_oneway_link_supplement_retains_live_ref(self):
        f = SimpleNamespace(attrs={'osm_destination_ref': ['A 26']})
        s = SimpleNamespace(cls='motorway', link=True, oneway=True)
        ids = {'a': 40, 'b': 41, 'c': 40, 'd': 40}
        sources = {'a': (f, 0, s), 'b': (f, 0, s),
                   'c': (f, 0, SimpleNamespace(cls='motorway', link=True, oneway=False)),
                   'd': (f, 0, SimpleNamespace(cls='motorway', link=False, oneway=True))}
        layer = _mock_ref_layer(['a'], ['fr:a|A 16|0.0|1.0'])
        with patch.object(frrouteinfo, 'link_routes', return_value={40: ('motorway', 'A 26', '', 90, 'A 26;A 1')}):
            rows = frrouteinfo.collect(sources, sources, ids, [layer])
        self.assertEqual(rows['a']['ref'], 'A 16')
        self.assertEqual(rows['a']['destination_ref'], 'A 26')
        self.assertEqual(rows['a']['linked_route'], {'kind': 'motorway', 'ref': 'A 26', 'name': '', 'way': 90})
        for way in ('b', 'c', 'd'):
            self.assertNotIn('linked_route', rows[way])
            self.assertEqual(rows[way]['destination_refs_by_dir'], {1: ('A26',), -1: ('A26',)})

    def test_directed_destination_references_keep_only_whole_approach_lane_numbers(self):
        tags = {'destination:ref': 'D 31', 'destination:ref:forward': 'M 6202 BIS',
                'destination:ref:to:backward': 'T 20; S 5',
                'destination:ref:lanes:forward': 'E 05; N 7; S 4|E 05; C 32; S 4'}
        self.assertEqual(frrouteinfo.destination_refs(tags, 1), ('M6202BIS', 'E05', 'S4'))
        self.assertEqual(frrouteinfo.destination_refs(tags, -1), ('D31', 'T20', 'S5'))
        attrs = {'osm_'+key.replace(':', '_'): [value] for key, value in tags.items()}
        spec = SimpleNamespace(cls='secondary', link=False, oneway=False)
        source = {'arm': (SimpleNamespace(attrs=attrs), 0, spec)}
        rows = frrouteinfo.collect(source, source, {'arm': 46})
        self.assertEqual(rows['arm']['destination_refs_by_dir'],
                         {1: ('M6202BIS', 'E05', 'S4'), -1: ('D31', 'T20', 'S5')})

    def test_an_exact_directed_detour_supplements_a_way_without_live_detour_tags(self):
        spec = SimpleNamespace(cls='motorway', link=False, oneway=True, dir=1)
        for ref, expected in (('N 7', ('N7', 'S1')), ('N 7;S 9', ('N7', 'S9'))):
            attrs = {'osm_destination_ref_forward': [ref]}
            source = {'arm': (SimpleNamespace(attrs=attrs), 0, spec)}
            rows = frrouteinfo.collect(source, source, {'arm': 4043014})
            self.assertEqual(rows['arm']['destination_refs_by_dir'], {1: expected})

    def test_motorway_destinations_require_direction_on_two_way_streets(self):
        tags = {'destination:ref:to': 'A 63', 'destination:ref:to:backward': 'A 64;D 810',
                'destination:ref:forward': 'A 65'}
        self.assertEqual(frrouteinfo.motorway_destinations(tags, False, 0), {-1: ('A64',)})
        self.assertEqual(frrouteinfo.motorway_destinations(tags, True, 1), {1: ('A63',)})
        self.assertEqual(frrouteinfo.motorway_destinations(tags, True, -1), {-1: ('A64',)})

    def test_link_builder_requires_one_way_and_unambiguous_shared_nodes(self):
        france = SimpleNamespace(at=lambda *_: 'FR')
        coords = {n: (2. + n*.00010, 47.) for n in range(1, 6)}
        coords.update({10: (2.0003, 47.00005), 20: coords[4]})
        main = [(90, [4, 5], {'highway': 'motorway', 'oneway': 'yes', 'ref': 'A26', 'name': 'Autoroute'})]
        entry = [(40, [1, 2], {'highway': 'motorway_link', 'oneway': 'yes', 'destination:ref': 'A 26;E15'}),
                 (41, [4, 3, 2], {'highway': 'motorway_link', 'oneway': '-1', 'destination:ref:forward': 'A 11',
                                  'destination:ref:backward': 'A 26'})]

        def build(main, links):
            raw = build_fr_roundabout_link_routes.build(main, links, coords, france, {})
            return json.loads(gzip.decompress(raw))['links']

        self.assertEqual(build(main, entry),
                         [[40, 'motorway', 'A 26', 'Autoroute', 90, 'A 26'],
                          [41, 'motorway', 'A 26', 'Autoroute', 90, 'A 26']])
        fork = (42, [2, 10], {'highway': 'motorway_link', 'oneway': 'yes'})
        self.assertEqual([row[0] for row in build(main, [*entry, fork])], [41])
        opposing = [(90, [4, 5], {'highway': 'motorway', 'oneway': '-1', 'ref': 'A 26'})]
        self.assertEqual(build(opposing, entry), [])
        separated = [(90, [20, 5], {'highway': 'motorway', 'oneway': 'yes', 'ref': 'A 26'})]
        self.assertEqual(build(separated, entry), [])

    def test_link_builder_can_use_a_longer_mapped_ramp_but_bounds_the_total_path(self):
        france = SimpleNamespace(at=lambda *_: 'FR')
        main = [(90, [3, 4], {'highway': 'trunk', 'ref': 'N 118'})]
        links = [(40, [1, 2], {'highway': 'trunk_link', 'oneway': 'yes'}),
                 (41, [2, 3], {'highway': 'trunk_link', 'oneway': 'yes'})]
        coords = {1: (2., 47.), 2: (2.006, 47.), 3: (2.009, 47.), 4: (2.010, 47.)}
        result = build_fr_roundabout_link_routes.build(main, links, coords, france, {})
        rows = json.loads(gzip.decompress(result))['links']
        self.assertEqual(rows, [[41, 'expressway', 'N 118', '', 90, '']])
        coords[1] = (2.001, 47.)
        result = build_fr_roundabout_link_routes.build(main, links, coords, france, {})
        rows = json.loads(gzip.decompress(result))['links']
        self.assertEqual([row[0] for row in rows], [40, 41])

    def test_only_near_french_roundabout_opens_the_route_callbacks(self):
        frame = geodesy.EnuFrame(50.4548, 2.54)
        a = np.linspace(0., 2.*np.pi, 33)
        ring = np.column_stack((70.+14.*np.cos(a), 70.+14.*np.sin(a)))

        def feature(fid, cls, xy, ring_tag=''):
            lat, lon, _ = frame.enu_to_geodetic(*np.asarray(xy).T, 0.)
            f = mapgeom.build('roads', np.asarray([fid]), [(mapgeom.LINE, [[np.column_stack((lon, lat))]])])
            f.attrs.update({'class': np.asarray([cls]), 'subtype': np.asarray(['road']),
                            'osm_junction': np.asarray([ring_tag])})
            return f

        main = feature('network', 'motorway', [[-120., 300.], [80., 300.]])
        route_layers = Mock(return_value=[_mock_ref_layer(['network'], ['fr:a|A 26|0.0|1.0'])])
        route_roads = Mock(return_value=[main])
        local = feature('ring', 'secondary', ring, 'roundabout')
        road = feature('through', 'secondary', [[6., 70.], [56., 70.]])
        with (patch('euguardrails.enabled', return_value=True), patch('frlocaldirections.nearby', return_value=[]),
              patch('frlocaldirections.add', return_value=[]) as place,
              patch('townsigns.place', return_value=(None, [], []))):
            def run(source):
                own = []
                roads.build_tile(frame, 0, 0, source, lambda lat, lon: np.zeros_like(lat),
                                 props=[], signs=[], roads_out=own, pole_profile=poleprofiles.FR_KIT,
                                 route_layers=route_layers, route_roads=route_roads)
                return own

            run([road])
            route_layers.assert_not_called()
            route_roads.assert_not_called()
            own = run([road, local])
        route_layers.assert_called_once()
        route_roads.assert_called_once()
        self.assertNotIn('network', [fid for fid, *_ in own])
        ctx = place.call_args.kwargs
        self.assertIn('network', [fid for fid, *_ in ctx['context_roads']])
        self.assertEqual(ctx['route_tags']['network']['ref'], 'A 26')


if __name__ == '__main__':
    unittest.main()
