"""Live route metadata and bounded context for French roundabouts."""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

import frrouteinfo
import geodesy
import mapgeom
import poleprofiles
import roads


def _mock_ref_layer(ids, refs):
    return SimpleNamespace(ids=ids, attrs={'routes_txt': refs})


class FrenchRouteInfoTest(unittest.TestCase):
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
