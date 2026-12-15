"""Directed outlet sharing, travel-time stations and routed confirmation exports."""
from pathlib import Path
import gzip
import json
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import fast
import frdistanceboards
import frlocaldirections
import frrestrictionevents
import signmesh
import frringdata
import regionaldata
import test_fr_local_directions as local
from tools import build_fr_distanceboards as builder


class DiagramTest(unittest.TestCase):
    def test_transfer_only_verified_outlets_and_respect_turn_bans(self):
        fixture = local.LocalDirectionsTest()
        fixture.setUp()
        plan, rows = fixture.roundabout_case(exit_direction=0)
        rows[4] = local.road('n', [(190., 143.), (190., 298.)])
        fixture.ways.update(ring=4, s=5)
        for leg, panel in zip(('n', 'e', 's'), plan['panels']):
            panel.update(checked_route=True, way=fixture.ways[leg], route_distances=[3200])
        with patch.object(frrestrictionevents, '_bundle', return_value=({2: [('B2a', 133, 3, [4])]}, None)):
            records = frlocaldirections.add(local.FRAME, rows, (0., 0., 300., 350.), local.fr,
                                            signmesh.Mesh(), way_ids=fixture.ways, data=[plan],
                                            roundabouts={'ring'})
        north, = [r for r in records if r['id'].startswith('junction/n/') and r['kind'] == 'roundabout-advance']
        self.assertNotIn('Éloyes', north['name'])
        self.assertNotIn('Épinal', north['name'])
        self.assertTrue(any(p['outlet'] == 's' and p['evidence'] == 'connected_exit' for p in north['panels']))

    def test_only_unavailable_priority_cell_invokes_offline_recovery(self):
        row = dict(id='direction', at=local.coordinate(20., 60.), panels=[dict(source='road')])
        with (patch.object(regionaldata, 'dataset', return_value={'cell': frringdata.CELL}),
              patch.object(regionaldata, 'cell', return_value=[]) as live,
              patch.object(frringdata, 'cell', return_value=[row]) as backup):
            self.assertFalse(frlocaldirections.nearby(local.FRAME, local.BOX))
            backup.assert_not_called()
            live.return_value = None
            self.assertEqual(frlocaldirections.nearby(local.FRAME, local.BOX), [row])
            backup.assert_called_once()

    def test_clock_respects_lead_and_never_shifts_past_decision(self):
        self.assertEqual(fast._ef.diagram_stations(50., 145.)[0], 85.)
        self.assertEqual(fast._ef.diagram_stations(80., 145.)[0], 135.)
        self.assertFalse(fast._ef.diagram_stations(90., 75.))
        self.assertTrue(all(s <= 115. for s in fast._ef.diagram_stations(90., 115.)))


class ConfirmationTest(unittest.TestCase):
    def test_name_aliases_with_cross_border_and_homonym_controls(self):
        cities = [dict(place='city', name='Torino', id=1, lon=7.7, lat=45., **{'name:fr': 'Turin'})]
        self.assertEqual([name for name, *_ in builder.locality_names(cities, {'TURIN'})], ['TURIN'])
        cities.append(dict(cities[0], id=2, lat=42.))
        self.assertFalse(list(builder.locality_names(cities, {'TURIN'})))

    def test_headed_to_frontier_without_exit_is_not_a_foreign_destination(self):
        main = [(2, np.arange(2), dict(highway='motorway', ref='A 1', oneway='yes'))]
        points = np.array([[3.05, 50.62], [3.08, 50.63]])
        _, _, _, (terminals, _) = builder.network(main, [], (np.arange(2), *points.T))
        self.assertFalse(len(terminals))

    def test_order_moves_distances_and_poles_together(self):
        station = dict(label=dict(names=['Limoges', 'Paris'], routes=['A20'], distances=['90', '475']),
                       point=[0., 0.], main_ids=[1], **{'class': 'motorway'})
        package = builder.enrich(dict(stations=[station]))
        row, = package['stations']
        self.assertEqual(row['label']['names'], ['Paris', 'Limoges'])
        self.assertEqual(row['label']['distances'], ['475', '90'])
        self.assertIn('corridor', row['evidence'][0])

    def test_absent_incompatible_or_misaligned_inputs_never_produce_stations(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'stations.gz'
            with patch.object(frdistanceboards, 'DATA', path):
                for package in (None, {'format': 1}, dict(format=2, spacing_m=20000, stations=[{}],
                                                         policy_revision='fixture')):
                    if package:
                        path.write_bytes(gzip.compress(json.dumps(package).encode()))
                    version, index = frdistanceboards._load.__wrapped__()
                    self.assertIsNone(version)
                    self.assertFalse(index.cells)
