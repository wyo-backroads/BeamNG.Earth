"""Route metadata survives authoring a local French direction panel."""

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
import build_fr_detour_ways as detours
import build_fr_local_directions as local
import frdetourways


class LocalCatalogueRoutes(unittest.TestCase):
    def test_directed_labels_keep_all_routes_and_align_distances(self):
        tags = {
            'destination:forward': 'S 4;Nantua;Les Neyrolles', 'destination:backward': 'Oyonnax',
            'destination:ref:forward': 'D 1084;E62', 'destination:ref:backward': 'D 39',
            'destination:ref:to:forward': 'A40;M 3', 'destination:ref:lanes:forward': 'S5;C7|S 5;T2',
            'destination:distance:forward': '1;4;7',
        }
        names, routes, colour, distances, tourism, colours = local._destination(tags, True, False)
        self.assertEqual(names, ['Nantua', 'Les Neyrolles'])
        self.assertEqual(routes, ('D 1084', 'E 62', 'S 5', 'A 40', 'M 3', 'S 4'))
        self.assertEqual(distances, [4000, 7000])
        self.assertEqual(local._destination(tags, False, False)[:2], (['Oyonnax'], ('D 39',)))
        graph = SimpleNamespace(src=[0], leave=np.array([[17, -10]]), way=lambda edge: 12)
        panel = local._panel(graph, 0, names, routes, colour, 'road', tourism=tourism, colours=colours)
        self.assertEqual(panel['ref'], 'D 1084')
        self.assertEqual(panel['routes'], ['D 1084', 'E 62', 'A 40', 'M 3'])
        self.assertEqual(panel['fr_itineraries'], ['S5', 'S4'])

    def test_mapped_mixed_registers_keep_names_and_colours_in_the_correct_direction(self):
        tags = {'destination:forward': 'Riom;Clermont-Ferrand;Vichy;Bègues;Ébreuil',
                'destination:colour:forward': 'green;green;green;;',
                'destination:backward': 'A 719;Moulins',
                'destination:colour:backward': 'blue;green'}
        graph = SimpleNamespace(src=[0], leave=np.array([[17, -10]]), way=lambda edge: 12)
        names, routes, colour, _, tourism, colours = local._destination(tags, True, False)
        row = local._panel(graph, 0, names, routes, colour, 'road', tourism=tourism, colours=colours)
        self.assertEqual(names, ['Riom', 'Clermont-Ferrand', 'Vichy', 'Bègues', 'Ébreuil'])
        self.assertEqual(list(row['colours_by_name'].values()), ['green', 'green', 'green', 'white', 'white'])
        names, routes, _, _, _, colours = local._destination(tags, False, False)
        self.assertEqual((names, routes, colours), (['A 719', 'Moulins'], (), {'A 719': 'blue', 'Moulins': 'green'}))

    def test_route_only_exact_and_blank_lane(self):
        tags = {'destination:ref:to:lanes:backward': 'N 7;S12|N7;S 12',
                'destination:lanes:backward': 'Bourg|'}
        self.assertEqual(local._destination(tags, False, False)[:2], (['N 7', 'S 12'], ('N 7', 'S 12')))
        self.assertIsNone(local._destination(tags, True, False))
        self.assertIsNone(local._destination({'destination:ref': 'S4|'}, True, True))
        self.assertIsNone(local._destination({'destination:ref': 'S4'}, True, False))
        self.assertEqual(local._destination({'destination': 'Toulouse;[S 4]'}, True, True)[:2],
                         (['Toulouse'], ('S 4',)))

    def test_catalogue_inference_never_promotes_the_ways_own_detour_reference(self):
        graph = SimpleNamespace(src=[0], leave=np.array([[3, 4]]), way=lambda edge: 20)
        panel = local._panel(graph, 0, ['Saint-Germain-de-Joux'], ('D 1084', 'S 4'), 'white', 'route')
        self.assertEqual(panel['routes'], ['D 1084'])
        self.assertNotIn('fr_itineraries', panel)

    def test_bundled_supplement_exact_way_and_direction(self):
        self.assertEqual(frdetourways.refs(4043014, 1), ('S1',))
        self.assertEqual(frdetourways.refs(4043014, -1), ())
        self.assertEqual(frdetourways.refs(-1, 1), ())
        places = SimpleNamespace(point=lambda node: (2., 47.) if node < 10 else (8., 50.))
        borders = SimpleNamespace(at=lambda lat, lon: 'FR' if lon == 2. else 'DE')
        ways = [(1, [3, 4], {'oneway': '-1', 'destination:ref': 'S4'}),
                (2, [5, 6], {'destination:ref': 'S2', 'destination:ref:backward': 'S3'}),
                (3, [18, 19], {'oneway': 'yes', 'destination:ref': 'S2'}),
                (4, [5, 6], {'oneway': 'yes', 'ref': 'S3'})]
        self.assertEqual(list(detours.records(ways, places, borders)), [(1, -1, ('S4',)), (2, -1, ('S3',))])
