"""Offline Overture evidence must be matched to a directed movement."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
import overture_destinations as od


def source(record, between=None):
    return dict(dataset='OpenStreetMap', record_id=record, property='', between=between)


def records():
    rule = dict(from_connector_id='junction', to_connector_id='junction', to_segment_id='out',
                when=dict(heading='forward'), final_heading='backward', symbols=['motorway'],
                labels=[dict(type=t, value=v) for t, v in (
                    ('unknown', 'Évreux'), ('route_ref', 'N 13'), ('unknown', 'Paris'), ('toward_route_ref', 'A 13'))])
    return dict(
        incoming=dict(id='in', ll=[[0., 0.], [.001, 0.], [.002, 0.]],
                      sources=[source('w1@2', [0., .5]), source('w9@3', [.5, 1.])],
                      connectors=[dict(connector_id='junction', at=.5)], destinations=[rule]),
        outgoing=dict(id='out', ll=[[.001, .001], [.001, 0.]], sources=[source('w2@4')],
                      connectors=[dict(connector_id='junction', at=1.)]),
        connector=dict(id='junction', ll=[[.001, 0.]], sources=[source('n42@8')]))


def lookup(incoming, outgoing, connector):
    d = od.collect({incoming['id']: incoming, outgoing['id']: outgoing},
                   {connector['id']: connector}, '2026-11-18.0')
    return od.index(d)


class OvertureTest(unittest.TestCase):
    def test_direction_and_interior_connector(self):
        data = records()
        ix = lookup(**data)
        before, at, after = [0., 0.], [.001, 0.], [.001, .001]
        rule, = od.match(ix, 1, 42, 2, before, at, after)
        self.assertEqual(['Évreux', 'Paris'], rule['names'])
        self.assertEqual(['N 13'], rule['refs'])
        self.assertEqual(['A 13'], rule['toward_refs'])
        self.assertEqual(['motorway'], rule['symbols'])
        self.assertEqual('2026-11-18.0', rule['release'])
        self.assertEqual(data['incoming']['destinations'][0]['labels'], rule['labels'])
        self.assertEqual('backward', rule['final_heading'])
        self.assertEqual('n42@8', rule['sources']['connector'][0]['record_id'])
        self.assertFalse(od.match(ix, 1, 43, 2, before, at, after))  # coincident overpass
        self.assertFalse(od.match(ix, 9, 42, 2, before, at, after))  # adjacent merged source
        self.assertFalse(od.match(ix, 1, 42, 2, [.002, 0.], at, after))
        self.assertFalse(od.match(ix, 1, 42, 2, before, at, [.001, -.001]))
        self.assertFalse(od.match(ix, 2, 42, 1, after, at, before))

    def test_unusable_evidence(self):
        for field, val in [('to_connector_id', 'other'), ('to_segment_id', 'missing'),
                           ('final_heading', 'forward'), ('final_heading', None)]:
            data = records()
            data['incoming']['destinations'][0][field] = val
            self.assertFalse(lookup(**data))
        data = records()
        data['incoming'].pop('destinations')
        self.assertFalse(lookup(**data))
        self.assertFalse(od.match(None, 1, 42, 2))

    def test_incoming_and_transition_restrictions(self):
        data = records()
        data['incoming']['access_restrictions'] = [dict(access_type='denied', when=dict(heading='forward'))]
        self.assertFalse(lookup(**data))
        data['incoming']['access_restrictions'][0]['when']['heading'] = 'backward'
        self.assertTrue(lookup(**data))
        data['incoming']['prohibited_transitions'] = [
            dict(sequence=[dict(connector_id='junction', segment_id='out')],
                 final_heading='backward', when=dict(heading='forward', mode=['car']))]
        self.assertFalse(lookup(**data))
        data['incoming']['prohibited_transitions'][0]['when']['mode'] = ['foot']
        self.assertTrue(lookup(**data))

    def test_deduplicated_areas_and_optional_column(self):
        """Read a GeoParquet release through the game's range reader and then from its cache."""
        import tempfile
        from unittest.mock import patch
        import mapfixtures as mf
        import netfetch
        import overture

        seg, con = ('transportation', 'segment'), ('transportation', 'connector')
        extra = """, destinations STRUCT(labels STRUCT("value" VARCHAR, "type" VARCHAR)[],
            symbols VARCHAR[], from_connector_id VARCHAR, to_segment_id VARCHAR, to_connector_id VARCHAR,
            "when" STRUCT(heading VARCHAR), final_heading VARCHAR)[]"""
        src = records()
        before, at, after = mf._cell_xy(.25, .5), mf._cell_xy(.5, .5), mf._cell_xy(.5, .25)
        point = dict(id='junction', sources=[dict(mf.OSM, record_id='n42@8')], version=1,
                     wkt=f'POINT({at[0]} {at[1]})')
        roads = [dict(src[name], version=1, subtype='road', wkt=mf._wkt_line(line)) for name, line in
                 [('incoming', [before, at, mf._cell_xy(.75, .5)]), ('outgoing', [after, at])]]
        for schema in (mf.SEG_SCHEMA + extra, mf.SEG_SCHEMA):
            with tempfile.TemporaryDirectory() as d, patch.dict(mf.SCHEMAS, {seg: schema}), patch.object(
                    mf, 'features', return_value={seg: roads, con: [point]}):
                files, _ = mf.release(d, extra_far_file=False)
                boxes = [mf.CELL.bounds(), mf.CELL.bounds(), (*before, *mf._cell_xy(.9, .2))]
                with patch.object(netfetch, 'Fetcher', return_value=mf.fetcher(mf.Transport(files))):
                    fresh = od.read_areas(Path(d), mf.RELEASE, boxes, True)
                warm = od.read_areas(Path(d), mf.RELEASE, reversed(boxes), False)
                self.assertEqual(fresh, warm)
                self.assertEqual(2, warm['segments'])
                self.assertEqual(int(schema.endswith(extra)), len(warm['records']))
                self.assertNotIn('overture_destinations', overture.LAYERS)
                self.assertNotIn('destinations', overture.LAYERS['roads']['extra'])

    def test_missing_scope_and_connector_aliases(self):
        data = records()
        data['incoming']['destinations'][0]['when'] = None
        ix = lookup(**data)
        self.assertTrue(od.match(ix, 9, 42, 2, [.002, 0.], [.001, 0.], [.001, .001]))
        self.assertFalse(od.match(ix, 9, 42, 2))  # interior needs headings
        data['connector']['sources'].append(source('n43@1'))
        self.assertFalse(lookup(**data))

    def test_unscoped_rule_with_a_single_prohibited_heading(self):
        data = records()
        data['incoming']['destinations'][0]['when'] = None
        data['incoming']['prohibited_transitions'] = [
            dict(sequence=[dict(connector_id='junction', segment_id='out')],
                 final_heading='backward', when=dict(heading='forward'))]
        ix = lookup(**data)
        self.assertFalse(od.match(ix, 1, 42, 2, [0., 0.], [.001, 0.], [.001, .001]))
        self.assertTrue(od.match(ix, 9, 42, 2, [.002, 0.], [.001, 0.], [.001, .001]))

    def test_comparison_counts_only_legal_unambiguous_movements(self):
        from types import SimpleNamespace
        from audit_overture_destinations import compare
        data = records()
        src = od.collect({'in': data['incoming'], 'out': data['outgoing']},
                         {'junction': data['connector']}, '2026-11-18.0')
        src['boxes'] = [[-.01, -.01, .01, .01]]
        road = SimpleNamespace(way=1, nodes=[40, 42])
        exit_road = SimpleNamespace(way=2, nodes=[42, 44])
        graph = SimpleNamespace(prev={42: [road]}, next={42: [exit_road]},
                                allowed=lambda a, b: True, rules=SimpleNamespace(source='fixture'),
                                point={40: [0., 0.], 42: [.001, 0.], 44: [.001, .001]}.get)
        branch = dict(way=2, names=[])
        inv = dict(decisions=[dict(way=1, id=42, branches=[branch], approach=[[0., 0.], [.001, 0.]])])
        self.assertEqual({'candidate_for_unnamed_arm': 1}, compare(graph, inv, src)['counts'])
        branch['names'] = ['Paris']
        self.assertEqual({'already_named': 1}, compare(graph, inv, src)['counts'])
        graph.allowed = lambda a, b: False
        self.assertEqual({'movement_unverified': 1}, compare(graph, inv, src)['counts'])
