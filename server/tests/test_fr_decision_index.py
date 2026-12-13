"""French sign-builder graph, branch evidence and spatial index regression cases."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

import numpy as np

import frdecisiondata

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
from build_fr_decisions import Places, catalogue, write  # noqa: E402


def way(ident, *nodes, kind='motorway', **tags):
    return ident, np.asarray(nodes), dict({'highway': kind, 'oneway': 'yes', 'lanes': '1'}, **tags)


def link(ident, *nodes, **tags):
    return way(ident, *nodes, kind='motorway_link', **tags)


class DirectedForkTest(unittest.TestCase):
    def setUp(self):
        # West to east with a choice at node 3 and two disjoint branches.
        points = {1: (4.98, 45.), 2: (4.999, 45.), 3: (5., 45.),
                  4: (5.001, 45.0002), 5: (5.002, 45.0005), 6: (5.004, 45.0006),
                  7: (5.001, 44.9998), 8: (5.002, 44.9995), 9: (5.004, 44.9994),
                  10: (5.001, 44.999), 11: (5.002, 44.999), 12: (5.005, 45.)}
        self.places = Places(np.array(list(points)), *np.asarray(list(points.values())).T)
        self.approach = way(100, 1, 2, 3, lanes='2', ref='A 20')

    def build(self, main, links=(), country='FR', **kwargs):
        borders = SimpleNamespace(codes_at=lambda locations: [country] * len(locations))
        return catalogue(main, links, self.places, borders, **kwargs)

    def test_left_right_by_geometry_not_input_order_and_route_only_evidence(self):
        arms = [self.approach, way(105, 3, 7, 8, ref='A 89'), way(106, 3, 4, 5, ref='A 20')]
        row, = self.build(arms)
        self.assertEqual(row, self.build(arms[::-1])[0])
        self.assertTrue(row['eligible'])
        self.assertEqual((row['kind'], row['ref'], row['way']), ('fork', 'A20', 100))
        self.assertEqual([(b['route'], b['names'], b['source']) for b in row['branches']],
                         [('A20', [], 'inferred'), ('A89', [], 'inferred')])
        self.assertEqual(self.build(arms, country='BE'), [])
        self.assertGreater(row['approach'][0][0], 4.99)  # clipped at 700 m

    def test_chain_respects_direction_and_branch_tags(self):
        incoming = link(20, 3, 2, oneway='-1', lanes='2', bridge='yes', **{
            'destination:lanes:forward': 'wrong|order', 'destination:lanes:backward': 'Agen|Toulouse',
            'maxspeed:backward': '70'})
        branches = [link(11, 3, 4), link(12, 4, 5), link(13, 3, 7, 8)]
        row, = self.build([way(21, 1, 2), way(31, 5, 6, ref='A 62'), way(32, 8, 9, ref='A 62')],
                          [incoming, *branches])
        self.assertEqual([(s['way'], s['start'], s['end'], s['bridge'], s['kmh']) for s in row['spans']],
                         [(21, 0, 1, False, None), (20, 1, 2, True, 70)])
        self.assertEqual(row['kind'], 'connector')
        a, b = row['branches']
        self.assertEqual((a['path'], a['route'], a['names'], a['source']),
                         ([11, 12, 31], 'A62', ['Agen'], 'mapped'))
        self.assertEqual((b['names'], b['evidence'], b['route_source']),
                         (['Toulouse'], 'destination:lanes', 'connected_route'))
        self.assertTrue(row['eligible'])

    def test_lane_drop_inside_mainline_and_expressway_exit(self):
        for kind, lanes, expected in (('motorway', '2', 'lane_drop'), ('primary', '1', 'exit')):
            if expected == 'lane_drop':
                roads = [way(1, 1, 2, 3, lanes=lanes, ref='N 7'), way(2, 3, 4, 5, lanes='1', ref='N 7')]
            else:
                roads = [way(1, 1, 2, 3, 4, 5, kind=kind, motorroad='yes', lanes=lanes, ref='N 7')]
            row, = self.build(roads, [link(22, 3, 7, destination='Orange')])
            self.assertEqual((row['kind'], row['straight'], row['approach'][-1]), (expected, 0, [5., 45.]))
            self.assertEqual(row['branches'][1]['names'], ['Orange'])

    def test_entrance_merge_way_change_parallel_road_and_rejoining_island_are_not_choices(self):
        self.assertFalse(self.build([way(11, 1, 2), way(12, 2, 3, 4)], [link(13, 7, 3)]))
        self.assertFalse(self.build([self.approach, way(12, 3, 4), way(13, 10, 11)]))
        self.assertFalse(self.build([way(22, 1, 2, kind='primary', motorroad='yes'), way(23, 2, 3)]))
        self.assertFalse(self.build([self.approach], [link(10, 3, 7, 12), link(20, 3, 4, 12)]))
        self.assertFalse(self.build([self.approach], [link(10, 3, 7, access='private'), link(20, 3, 4)]))

    def test_lane_and_branch_tags_explicitly_reversed(self):
        approach = way(100, 1, 2, 3, lanes='2', **{'destination:lanes': 'Marseille|Lyon'})
        row, = self.build([approach, way(105, 3, 7, 8, destination='Marseille'),
                           way(106, 3, 4, 5, destination='Lyon')])
        self.assertFalse(row['eligible'])
        self.assertEqual(row['reason'], 'conflicting_lanes')

    def test_ambiguous_destination_visible_to_audit_but_unusable(self):
        for ref, reason in (('', 'missing_destination'), ('A 20', 'ambiguous_destination')):
            row, = self.build([self.approach, way(105, 3, 7, 8, ref=ref), way(106, 3, 4, 5, ref=ref)])
            self.assertFalse(row['eligible'])
            self.assertEqual(row['reason'], reason)

    def test_unresolved_branch_never_borrows_a_label_across_another_choice(self):
        rows = self.build([self.approach, way(51, 3, 7, 8, ref='N 7')],
                          [link(52, 3, 4), link(53, 4, 5, destination='A'), link(54, 4, 12, destination='B')])
        row, = [r for r in rows if r['id'] == 3]
        self.assertFalse(row['eligible'])
        self.assertEqual(row['branches'][0]['path'], [52])

    def test_inventory_requires_way_and_physical_station(self):
        arms = [self.approach, way(105, 3, 7, 8, ref='A 20'), way(106, 3, 4, 5, ref='A 20')]
        entry = dict(way=100, straight=1, approach=[[5., 45.]],
                     branches=[dict(names=['Paris'], toll=True), dict(names=['Orléans'])])
        row, = self.build(arms, inventory=[entry])
        self.assertTrue(row['verified'] and row['eligible'] and row['branches'][0]['toll'])
        self.assertEqual(row['branches'][0]['source'], 'verified')
        for changed in (dict(way=200), dict(approach=[[5.1, 45.]])):
            self.assertFalse(self.build(arms, inventory=[dict(entry, **changed)])[0]['verified'])


class DecisionIndexTest(unittest.TestCase):
    def test_cell_seams_reproducible_bytes_bounded_cache_and_digest(self):
        rows = [dict(id=i, approach=[[x, 45.]]) for i, x in enumerate((-.1, 0., .5, 1., 1.5, 2.))]
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'test.zip'
            again = Path(tmp) / 'again.zip'
            write(path, rows, 'fixture', {})
            write(again, rows, 'fixture', {})
            self.assertEqual(path.read_bytes(), again.read_bytes())
            with patch.object(frdecisiondata, 'DATA', path):
                v = frdecisiondata.version()
                self.assertEqual(list(frdecisiondata.query((0., 44., .5, 46.))), rows[1:3])
                self.assertEqual(list(frdecisiondata.query((-1., 44., 3., 46.))), rows)
                self.assertLessEqual(frdecisiondata._cell.cache_info().currsize, 4)
            write(again, rows[:2], 'fixture', {})
            with patch.object(frdecisiondata, 'DATA', again):
                self.assertNotEqual(frdecisiondata.version(), v)
                self.assertEqual(list(frdecisiondata.query((-1., 44., 3., 46.))), rows[:2])

    def test_snapshot_routes_approach_chains_and_merge_exclusion(self):
        with zipfile.ZipFile(frdecisiondata.DATA) as archive:
            meta = json.loads(archive.comment)
            self.assertIn('ODbL', meta['license'])
        chan = list(frdecisiondata.query((1.486, 45.184, 1.494, 45.191)))
        self.assertNotIn(28195786, [r['id'] for r in chan])  # opposite merge
        row, = [r for r in chan if r['id'] == 28195798]
        self.assertEqual(row['way'], 364818030)
        self.assertEqual([(s['lanes'], s['bridge']) for s in row['spans'][-2:]], [(1, False), (2, True)])
        self.assertEqual([(b['way'], b['route'], b['names'][0]) for b in row['branches']],
                         [(4536778, 'A20', 'Paris'), (4536779, 'A20', 'Toulouse')])
        self.assertEqual([b['path'][-1] for b in row['branches']], [164551410, 660529503])
        a75, = [r for r in frdecisiondata.query((3.02, 44.13, 3.03, 44.14)) if r['way'] == 476392354]
        self.assertTrue(a75['verified'])
        self.assertTrue(a75['branches'][0]['toll'])
        self.assertEqual(a75['branches'][0]['names'], ['Montpellier'])
        self.assertIn('Cahors', a75['branches'][1]['names'])


if __name__ == '__main__':
    unittest.main()
