"""Directed approaches, including a two-way stem, a prohibited return and a real merge."""
import unittest
from types import SimpleNamespace

from test_fr_decision_index import link
from build_fr_decisions import Graph, _decision
import audit_fr_decisions as audit


class ApproachTests(unittest.TestCase):
    pts = {1: (1., 48.), 2: (1.005, 48.), 3: (1.0052, 48.), 4: (1.006, 48.0002),
           5: (1.006, 47.9998), 6: (1.008, 48.0001), 7: (1.003, 47.999),
           8: (1.004, 48.), 9: (1.004, 47.999)}

    def make(self, roads, rules=None):
        roads += [link(2, 2, 3), link(3, 3, 4, destination='Nord'), link(4, 3, 5, destination='Sud')]
        g = Graph([], roads, SimpleNamespace(point=self.pts.get), rules=rules)
        return _decision(g, 3, g.prev[3][0], g.next[3], {}, {})

    def test_two_way_stem_excludes_reverse_ramp_and_preserves_bridge(self):
        row = self.make([link(12, 8, 1, oneway='no'), link(10, 8, 2, oneway='no', bridge='yes'),
                         link(11, 6, 2)])
        self.assertEqual([s['way'] for s in row['spans']], [12, 10, 2])
        self.assertEqual(row['approach'][0], list(self.pts[1]))
        self.assertTrue(row['spans'][1]['bidirectional'] and row['spans'][1]['bridge'])
        self.assertEqual(row['spans'][1]['lanes'], 0)
        self.assertEqual(row['lane_confidence'], 'unknown')
        self.assertFalse(row.get('feeders'))

    def test_short_stem_selects_each_feeder_once_and_stops_at_previous_split(self):
        row = self.make([link(10, 8, 2), link(11, 7, 2), link(13, 1, 8), link(14, 8, 9)])
        self.assertEqual([[s['way'] for s in f['spans']] for f in row['feeders']], [[10, 2], [11, 2]])
        self.assertTrue(all(f['approach'][-1] == row['approach'][-1] for f in row['feeders']))

    def test_forbidden_approach_and_branch_are_not_choices(self):
        rules = SimpleNamespace(supplement=lambda wid, tags: tags, barriers=set(), blocked=set(),
                                allows=lambda via, node, dest, traversed=(): (via, dest) not in {(11, 2), (2, 3)})
        row = self.make([link(10, 8, 2), link(11, 7, 2)], rules)
        self.assertEqual(row['reason'], 'restricted_movement')
        self.assertIn(dict(way=3, reason='turn_restriction'), [b.get('withheld') for b in row['branches']])
        self.assertFalse(row['eligible'])
        self.assertEqual([s['way'] for s in row['spans']], [10, 2])

    def test_duplicate_or_missing_feeder_does_not_count_for_both(self):
        one = dict(stage='advance', feeder=1, delivered=True, lead_m=170., issues=[], covers=[0, 1])
        two = dict(one, feeder=2)
        final = dict(one, stage='final', feeder=0, lead_m=25.)
        self.assertIn('missing_feeder_advance', audit.classify([one, final], True, 95., [], feeders=2)[1])
        self.assertEqual(audit.classify([one, two, final], True, 95., [], feeders=2), ('signed', []))
        self.assertIn('late', audit.classify([one, dict(two, lead_m=85.), final], True, 95., [], feeders=2)[1])

    def test_a_valid_diagram_cannot_hide_a_missing_or_partial_final(self):
        first = dict(stage='advance', delivered=True, issues=[], covers=[0, 1])
        final = dict(first, stage='final', covers=[0])
        self.assertEqual(list(audit.stage_issues([first])), ['missing_final'])
        self.assertEqual(list(audit.stage_issues([first, final])), ['partial_final'])
        self.assertEqual(list(audit.stage_issues([first, dict(final, issues=['wrong_pavement'])])),
                         ['missing_final'])
        self.assertFalse(list(audit.stage_issues([first, final, dict(final, covers=[1])])))


class NormandyPlans(unittest.TestCase):
    """The four shortcomings in the 7f26fd3 packed replay, keyed by incoming way and fork."""

    def test_compiled_movements_and_stages(self):
        import frdecisiondata
        import frdecisions
        import geodesy
        expected = {
            (1298890397, 198593912): [(682384837, 'Paris'), (156197212, 'Aire de Beuzeville-Sud')],
            (1299228233, 114770159): [(114770151, 'Paris'), (114770159, 'Caen')],
            (2606025975, 1310598961): [(1310598961, 'Le Havre'), (1310598955, 'Caen')],
            (11936763109, 1547245587): [(198593912, 'Paris'), (156197210, 'Le Havre')],
        }
        rows = [r for r in frdecisiondata.query((.30, 49.31, .38, 49.35)) if (r['id'], r['way']) in expected]
        self.assertCountEqual([(r['id'], r['way']) for r in rows], list(expected))
        for row in rows:
            with self.subTest(way=row['way']):
                self.assertTrue(row['eligible'])
                self.assertEqual(row['lane_confidence'], 'unknown')
                for branch, (way, name) in zip(row['branches'], expected[row['id'], row['way']]):
                    self.assertEqual(branch['way'], way)
                    self.assertIn(name, branch['names'])
                    self.assertTrue(branch['provenance']['record'])
                frame = geodesy.EnuFrame(*row['approach'][-1][::-1])
                plans = [(stage, feeder, lanes) for _, _, _, feeder, stage, _, lanes
                         in frdecisions._plans(frame, row)]
                feeds = [0]
                if row['way'] == 1547245587:
                    feeds = [1, 2]
                    self.assertCountEqual([f['spans'][-2]['way'] for f in row['feeders']], [156197214, 114730627])
                self.assertCountEqual(plans, [('final', 0, False)] + [('advance', n, False) for n in feeds])
                if row['way'] == 114770159:
                    self.assertNotIn(114770155, [s['way'] for s in row['spans']])
                    self.assertTrue(any(s['bridge'] for s in row['spans']))
                    for branch in row['branches']:
                        proof = branch['provenance']
                        self.assertEqual(branch['confidence'], 'inferred')
                        self.assertEqual(proof['path'][0], branch['way'])
                        self.assertEqual(proof['record'], 'w' + str(proof['path'][-1]))
                        self.assertTrue(proof['via'])
                        self.assertFalse(proof.get('continuity_gaps'))

    def test_inventory_counts_arms_only_against_same_movement(self):
        import csv
        import io
        from compare_fr_decisions import summarize
        output = io.StringIO()
        left = dict(way=7, names=[], route='A13', evidence='')
        right = dict(left, way=8)
        row = dict(id=10, way=3, verified=False, approach=[[.4, 49.]], branches=[left, right],
                   eligible=False, reason='ambiguous_destination')
        old = {(10, 3): row}
        new = {(10, 3): dict(row, eligible=True, reason='', branches=[
            dict(left, names=['Paris'], evidence='downstream'),
            dict(right, way=9, names=['Caen'], evidence='mapped')])}
        totals = summarize(old, new, [dict(id=18, way=4, point=[.6, 49.], arms=[6, 8, 9], reason='multi_exit')],
                           csv.writer(output))
        self.assertEqual(totals['became_eligible'], {'ambiguous_destination': 1})
        self.assertEqual(totals['previously_unnamed_now_eligible_arms'], {'downstream': 1})
        self.assertIn('multi_exit', output.getvalue())
