"""Directed-topology proofs for the offline French exit guide supplement."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
from build_fr_exit_fallbacks import Places, catalogue  # noqa: E402


FRANCE = SimpleNamespace(codes_at=lambda points: ['FR'] * len(points))
ELSEWHERE = SimpleNamespace(codes_at=lambda points: ['BE'] * len(points))


def way(oid, nodes, highway, **tags):
    return oid, np.asarray(nodes, np.int64), dict(highway=highway, oneway='yes', **tags)


class FrenchExitFallbackTest(unittest.TestCase):
    def setUp(self):
        self.coords = {
            1: (5.98, 47.), 2: (6., 47.), 3: (6.005, 47.),
            8: (6.0006, 46.99995), 9: (6.0012, 46.99982),
            12: (6.003, 46.998), 14: (6.002, 46.9997),
            20: (6.0025, 46.9996), 21: (6.0035, 46.9995),
            30: (6.003, 47.002), 31: (6.002, 47.002),
            32: (5.998, 47.002), 33: (6.0017, 47.0018), 34: (6.0014, 47.0016),
            42: (6.0025, 46.9996),
        }
        self.main = way(1, [1, 2, 3], 'trunk', ref='N 7', lanes='2')
        self.ramp = way(10, [2, 8, 9], 'trunk_link')
        self.node_tags = {2: {'ref': '12', 'highway': 'motorway_junction'}}

    def build(self, main, links, countries=FRANCE, nodes=None):
        ids = sorted(self.coords)
        places = Places(np.asarray(ids), *(np.asarray([self.coords[n] for n in ids]).T))
        return catalogue(main, links, self.node_tags if nodes is None else nodes, {}, places, countries)

    def test_whole_connector_legend_in_its_true_reverse_direction(self):
        target = (11, np.asarray([20, 14, 9]), {
            'highway': 'trunk_link', 'oneway': '-1', 'destination:forward': 'Lyon',
            'destination:backward': 'Saint-Omer;Arras', 'destination:ref': 'D 42'
        })
        self.assertEqual(self.build([self.main], [self.ramp, target], ELSEWHERE), [])
        row, = self.build([self.main], [self.ramp, target])
        self.assertEqual(row['id'], -10)
        source = row['exit']
        self.assertEqual(source['main_id'], 1)
        self.assertEqual(source['main_ids'], [1])
        self.assertEqual(source['main_tags']['lanes'], '2')
        self.assertEqual(source['side'], 1)
        self.assertEqual(source['approach'][-1], [6., 47.])
        self.assertEqual(source['ramp'][0], [6., 47.])
        self.assertEqual(source['label'], {'ref': '12', 'names': ['Saint-Omer', 'Arras'], 'routes': ['D 42']})
        self.assertEqual(source['fr_inferred_destination'], 'onward_destination')
        self.assertEqual(source['fr_destination_source'], [11])
        self.assertTrue(source['fr_mapped_fallback'])

    def test_lane_text_and_post_fork_candidates_are_excluded(self):
        lane_specific = way(11, [9, 14, 20], 'trunk_link', **{'destination:lanes': 'Arras|Lille'})
        self.assertEqual(self.build([self.main], [self.ramp, lane_specific]), [])
        onward = way(11, [9, 14, 20], 'trunk_link', destination='Arras')
        branch = way(12, [9, 12], 'trunk_link', destination='Lille')
        late_branches = [way(12, [20, 12], 'trunk_link'), way(13, [20, 21], 'trunk_link')]
        two_way = (12, np.asarray([20, 12]), {'highway': 'trunk_link', 'oneway': 'no'})
        self.assertEqual(self.build([self.main], [self.ramp, onward, branch]), [])
        self.assertEqual(self.build([self.main], [self.ramp, onward, *late_branches]), [])
        self.assertEqual(self.build([self.main], [self.ramp, onward, two_way]), [])

    def test_only_referenced_road_reached_through_exact_public_nodes(self):
        onward = way(11, [9, 14, 20], 'trunk_link')
        target = way(2, [20, 21], 'trunk', ref='T 42')
        adjacent = way(2, [42, 21], 'trunk', ref='D 42')
        same_route = way(2, [20, 21], 'trunk', ref='N 7')
        private = way(2, [20, 21], 'trunk', ref='D 42', motorcar='no')
        competing = way(3, [20, 12], 'trunk', ref='A 1')
        for main in ([adjacent], [private], [same_route], [target, competing]):
            with self.subTest(main=main):
                self.assertEqual(self.build([self.main, *main], [self.ramp, onward]), [])
        row, = self.build([self.main, target], [self.ramp, onward])
        self.assertEqual(row['exit']['label'], {'ref': '12', 'names': [], 'routes': ['T42']})
        self.assertEqual(row['exit']['fr_inferred_destination'], 'connected_route')

    def test_continuation_uses_the_confirmed_downstream_way(self):
        primary = way(1, [1, 2], 'trunk', ref='N 7', destination='Stale')
        continuation = way(3, [2, 3], 'trunk', ref='N 7', destination='Mainline')
        onward = way(11, [9, 14, 20], 'trunk_link', destination='Branch')
        row, = self.build([primary, continuation], [self.ramp, onward])
        self.assertEqual(row['exit']['fr_continuation_id'], 3)
        self.assertEqual(row['exit']['fr_through_label']['names'], ['Mainline'])
        self.assertEqual(row['exit']['label']['names'], ['Branch'])

    def test_shared_connector_can_fill_missing_name_without_borrowing_number(self):
        opposite = way(2, [30, 31, 32], 'trunk', ref='N 7')
        donor = way(11, [31, 33, 34, 9], 'trunk_link', destination='Épernay', **{'junction:ref': '99'})
        shared = way(13, [9, 14, 20], 'trunk_link')
        row, = self.build([self.main, opposite], [self.ramp, donor, shared])
        self.assertEqual(row['exit']['label'], {'ref': '12', 'names': ['Épernay'], 'routes': []})
        self.assertEqual(row['exit']['fr_inferred_destination'], 'shared_connector')
        self.assertEqual(row['exit']['fr_destination_source'], [11, 13])
        # A coincident terminal node alone is insufficient. The two ramps
        # must continue along an actual common segment in its allowed direction.
        self.assertEqual(self.build([self.main, opposite], [self.ramp, donor]), [])
        mapped = way(10, [2, 8, 9], 'trunk_link', destination='Mapped text')
        self.assertEqual(self.build([self.main, opposite], [mapped, donor, shared]), [])


if __name__ == '__main__':
    unittest.main()
