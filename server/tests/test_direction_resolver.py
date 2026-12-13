"""Public-road evidence belongs to the directed movement and its original source."""
from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
from build_fr_decisions import Graph, Places
from direction_resolver import Evidence, reconcile
from fr_corridor_resolver import Regional, name_key, resolve


def road(ident, start, end, ref='A 13', link=False, **extra):
    highway = 'motorway_link' if link else 'motorway'
    return ident, np.array([start, end]), dict(highway=highway, ref=ref, oneway='yes', **extra)


def graph(*roads):
    # Two ramps can initially point in the same direction, whatever the
    # headings of the motorways they eventually join.
    ids = np.arange(1, 40)
    return Graph(list(roads), [], Places(ids, 1. + ids * .001, ids * 0. + 49.))


def arm(way, name='', ref='A13'):
    return dict(way=way, route=ref, names=[name] if name else [], source='mapped' if name else 'inferred',
                evidence='destination' if name else '', path=[way])


def choice(*branches, node=2, before=1):
    return dict(id=node, way=before, verified=False, branches=list(branches), lane_confidence='unknown',
                reason='ambiguous_destination', eligible=False)


class Controls(unittest.TestCase):
    def setUp(self):
        self.main = [road(1, 1, 2, link=True), road(2, 2, 3, link=True), road(3, 2, 4, link=True)]
        self.fork = choice(arm(2), arm(3))

    def test_same_ref_opposite_directions_and_observed_projection(self):
        network = graph(*self.main, road(4, 3, 5), road(5, 4, 6),
                        road(6, 5, 7, destination='Bordeaux;Paris'), road(7, 6, 8, destination='Caen'),
                        road(8, 7, 9, destination='Paris'))
        result = resolve(network, [self.fork], snapshot='original', schemes=True)
        a, b = self.fork['branches']
        self.assertEqual((a['names'], b['names']), (['Paris'], ['Caen']))
        self.assertEqual(a['provenance']['path'], [2, 4, 6])
        self.assertEqual(a['provenance']['wording'], ['Bordeaux', 'Paris'])
        self.assertEqual(a['provenance']['scheme']['origin'], 'CAEN')
        self.assertEqual(a['provenance']['opposite_record'], 'w7')
        self.assertEqual(a['confidence'], 'inferred')
        self.assertEqual(self.fork['lane_confidence'], 'unknown')
        self.assertEqual(result['newly_eligible'], 1)

    def test_ambiguous_onward_choice_stop_and_no_ramp_or_reversal_shortcuts(self):
        for suffix in ((road(4, 3, 5, destination='Paris'), road(5, 3, 6, destination='Rouen')),
                       (road(4, 3, 2, destination='Paris'),),
                       (road(4, 3, 5), road(5, 5, 2, destination='Paris')),
                       (road(4, 3, 5, destination='Paris', **{'motorcar:conditional': 'no @ (Su)'}),),
                       (road(4, 3, 5, destination='Paris', motorcar='no'),),
                       (road(4, 3, 5, **{'destination:lanes': 'Paris|Rouen'}),)):
            row = deepcopy(self.fork)
            resolve(graph(*self.main, *suffix), [row], snapshot='test')
            self.assertFalse(row['eligible'])
            self.assertEqual(row['branches'][0]['names'], [])

    def test_two_branches_do_not_inherit_same_control(self):
        row = self.fork
        resolve(graph(*self.main, road(4, 3, 5, destination='Paris'), road(5, 4, 6, destination='Paris')),
                [row], snapshot='test')
        self.assertFalse(row['eligible'])
        self.assertTrue(all(not a['names'] for a in row['branches']))

    def test_proven_continuation_through_fork_both_build_orders(self):
        network = graph(*self.main, road(4, 3, 5), road(5, 4, 6, destination='Caen'),
                        road(6, 5, 7), road(7, 5, 8, ref='', link=True, destination='Sortie'),
                        road(8, 7, 9, destination='Paris'))
        next_fork = choice(arm(6), arm(7, 'Sortie', ''), node=5, before=4)
        rows = [self.fork, next_fork]
        again = deepcopy(rows)
        stats = resolve(network, rows, snapshot='test')
        resolve(network, again[::-1], snapshot='test')
        self.assertEqual(rows, again)
        self.assertEqual(stats['continuous_choices'], 1)
        for row in rows:
            self.assertEqual(row['branches'][0]['names'], ['Paris'])
            self.assertEqual(row['branches'][0]['provenance']['record'], 'w8')
        self.assertEqual(self.fork['branches'][0]['provenance']['via'], [[5, 4, 6]])

    def test_forbidden_transfer_and_exact_destination_relation(self):
        rules = SimpleNamespace(blocked=set(), ways={}, barriers=set(), source='r1',
                                allows=lambda before, via, after, path: (before, via, after) != (2, 3, 4),
                                signs=[[88, {'destination': 'Mairie'},
                                        [('w', 1, 'from'), ('n', 2, 'intersection'), ('w', 3, 'to')]]])
        network = graph(*self.main, road(4, 3, 5, destination='Paris'), road(5, 4, 6))
        network.rules = rules
        resolve(network, [self.fork], snapshot='test', restrictions=rules)
        a, b = self.fork['branches']
        self.assertFalse(a['names'])
        self.assertEqual((b['names'], b['provenance']['record']), (['Mairie'], 'r88'))

    def test_distinct_records_and_freshness_without_majority_voting(self):
        def datum(kind, ident, rev, name):
            return Evidence(kind, ident, rev, (name,), 'fixture', {})
        observation = datum('reviewed', 'inventory5', '2025', 'Évreux')
        old = datum('mapped', 'w22', '2024', 'Evreux')
        current = datum('mapped', 'w22', '2026', 'Rouen')
        winner, issues = reconcile([old, current, current, observation], name_key)
        self.assertEqual(winner, observation)
        self.assertEqual(len(issues), 1)
        self.assertEqual(issues[0]['names'], ['Rouen'])

    def test_intervening_destination_on_exit_excludes_mainline_propagation(self):
        network = graph(*self.main, road(4, 3, 5), road(5, 4, 6, destination='Caen'),
                        road(6, 5, 7), road(7, 5, 8, ref='', link=True, destination='Paris'),
                        road(8, 7, 9, destination='Paris'))
        other = choice(arm(6), arm(7, 'Paris', ''), node=5, before=4)
        resolve(network, [other, self.fork], snapshot='test')
        self.assertFalse(self.fork['eligible'])
        self.assertEqual(self.fork['branches'][0]['resolution_stop'], 'no_control')

    def test_unresolved_directional_relations_and_superseded_tags(self):
        members = [('w', 1, 'from'), ('n', 2, 'via'), ('w', 2, 'to')]
        rules = SimpleNamespace(source='r2', ways={2: {}}, allows=lambda *a: True,
                                changes={2: {'destination': ['Rouen', None]}},
                                signs=[[88, {'destination': 'Paris'}, members],
                                       [89, {'destination': 'Caen'}, members]])
        resolve(graph(*self.main), [self.fork], snapshot='r1', restrictions=rules)
        self.assertEqual(self.fork['reason'], 'conflicting_evidence')
        branch = self.fork['branches'][0]
        self.assertEqual([c['record'] for c in branch['conflicts']], ['r88', 'r89'])
        self.assertEqual(branch['superseded'], [
            dict(record='w2', revisions=['r1', 'r2'], tags=rules.changes[2])])
        self.assertFalse(branch['names'])

    def test_preserve_equipment_exit_and_follow_actual_signed_destination_later(self):
        network = graph(road(1, 1, 2), road(2, 2, 3, destination='Paris'), road(3, 2, 4, link=True),
                        road(4, 3, 5), road(5, 3, 6, link=True, destination='Aéroport'),
                        road(6, 5, 7), road(7, 5, 8, link=True, destination='Paris'))
        start = choice(arm(2, 'Paris'), arm(3, 'Caen', ''))
        interim = choice(arm(4), arm(5, 'Aéroport', ''), node=3, before=2)
        final = choice(arm(6), arm(7, 'Paris', ''), node=5, before=4)
        rows = [start, interim, final]
        again = deepcopy(rows)
        stats = resolve(network, rows, snapshot='test')
        resolve(network, again[::-1], snapshot='test')
        self.assertEqual(rows, again)
        self.assertEqual(stats['continuation'], 1)
        self.assertEqual(stats['continuous_choices'], 1)
        through, airport = interim['branches']
        self.assertEqual(airport['names'], ['Aéroport'])
        self.assertEqual(through['names'], ['Paris'])
        self.assertEqual(through['confidence'], 'inferred')
        self.assertEqual(through['provenance']['upstream_record'], 'w2')
        self.assertEqual(through['provenance']['record'], 'w7')
        self.assertEqual(through['provenance']['path'], [4, 7])
        self.assertEqual(through['provenance']['via'], [[5, 4, 7]])

    def test_distinct_onward_name_and_route_sources(self):
        network = graph(*self.main, road(4, 3, 5, link=True, destination='Paris'),
                        road(5, 4, 6, link=True), road(6, 5, 7), road(7, 6, 8))
        a, b = self.fork['branches']
        a.update(path=[2, 4, 6], onward_way=4, evidence='onward_destination', names=['Paris'], source='mapped')
        b.update(path=[3, 5, 7], route_source='destination:ref', route_way=5)
        resolve(network, [self.fork], snapshot='s')
        self.assertEqual(a['provenance']['record'], 'w4')
        self.assertEqual(a['confidence'], 'inferred')
        self.assertEqual(b['provenance']['record'], 'w5')
        self.assertEqual(b['confidence'], 'reference')


class Access(unittest.TestCase):
    def setUp(self):
        # Entry 0, fork 1, candidate arms 2 and 3, public road access to
        # the same destination at node 4. Arm 3 can loop back via 1.
        outgoing = {0: (0,), 1: (1, 2), 2: (3,), 3: (4, 5)}
        self.block = set()
        g = SimpleNamespace(
            node=lambda ident: 1 if ident == 71 else None, ids=np.arange(70, 75),
            src=[0, 1, 1, 2, 3, 3], dst=[1, 2, 3, 4, 4, 1], barriers=set(),
            incoming=lambda node: (0,), outgoing=lambda node: outgoing.get(node, ()),
            way=lambda edge: edge + 1, edgeway=list(range(6)), xy=np.zeros((5, 2)),
            turn_allowed=lambda before, after: (before, after) not in self.block,
            kind=[0, 0, 0, 2, 2, 2], flag=[0, 2, 2, 0, 0, 0], cost=[10, 200, 200, 500, 510, 10],
            length=[10, 200, 200, 500, 510, 10], goals=[SimpleNamespace(
                node=4, name='Vernon', kind='town', ident=122, xy=np.array([100000, 0]))])
        self.local = Regional(g, dict(timestamp='r1'))
        self.args = (71, SimpleNamespace(way=1), [SimpleNamespace(way=2), SimpleNamespace(way=3)])

    def test_nearly_equal_movements_neither_wins(self):
        self.assertEqual(self.local.resolve(*self.args), [[], []])

    def test_restricted_second_arm_cannot_steal_first_via_loop(self):
        self.block.add((2, 4))
        a, b = self.local.resolve(*self.args)
        self.assertEqual(b, [])
        self.assertEqual((a[0].kind, a[0].names), ('routed', ('Vernon',)))
        self.assertEqual(a[0].details['path'], [2, 4])
        self.assertEqual(a[0].details['access_node'], 74)
        self.local.graph.barriers.add(2)
        self.assertEqual(self.local.resolve(*self.args), [[], []])


if __name__ == '__main__':
    unittest.main()
