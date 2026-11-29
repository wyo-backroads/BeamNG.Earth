"""Directed source records for French expressway exits and legacy motorway labels."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import countrybounds
import exitsigns
from railtags import SignTags
from tools import build_sign_tags


COUNTRY_BANDS = Path(__file__).resolve().parent / 'fixtures' / 'regional' / 'country_bands.bin'


class ExpresswaySourceTest(unittest.TestCase):
    coords = {
        1: (2.545, 50.45), 2: (2.548, 50.45), 3: (2.55, 50.45),
        4: (2.553, 50.45), 5: (2.556, 50.45),
        6: (2.5505, 50.4496), 7: (2.551, 50.449),
    }
    junctions = {3: {'highway': 'motorway_junction', 'ref': '7'}}

    def expressway(self, highway, restriction):
        tags = {'highway': highway, restriction: 'yes', 'oneway': 'yes'}
        approach = (10, [1, 2, 3], tags)
        # Its digitized geometry points straight ahead of the split, but traffic travels toward it.
        opposite = (11, [3, 4], {**tags, 'oneway': '-1', 'destination:backward': 'Lens'})
        # Traffic on the continuation travels away from the split, against the digitized order.
        continuation = (12, [5, 3], {**tags, 'oneway': '-1', 'destination:backward': 'Béthune'})
        ramp = (20, [7, 6, 3], {'highway': highway + '_link', 'oneway': '-1',
                               'destination:backward': 'Houdain;Divion', 'destination:forward': 'Barlin'})
        return approach, opposite, continuation, ramp

    def test_restricted_primary_and_secondary_use_the_same_directed_split(self):
        for highway, restriction in (('primary', 'motorroad'), ('secondary', 'expressway')):
            with self.subTest(highway=highway):
                approach, opposite, continuation, ramp = self.expressway(highway, restriction)
                main = [approach, opposite, continuation]
                record, = exitsigns.index_records(main, [ramp], self.coords, self.junctions, french=True)
                row, = record['ways']
                self.assertEqual(row['label'], {'ref': '7', 'names': ['Houdain', 'Divion'], 'routes': []})
                self.assertEqual(row['approach'], [self.coords[n] for n in (1, 2, 3)])
                self.assertEqual(row['ramp'], [self.coords[n] for n in (3, 6, 7)])
                self.assertEqual((row['side'], row['main_id'], row['ramp_id']), (1, 10, 20))
                self.assertTrue(row['fr_only'])
                self.assertEqual(row['fr_continuation_id'], 12)
                self.assertEqual(row['fr_continuation_tags'], continuation[2])
                shard, = build_sign_tags.exit_records([record])
                self.assertEqual(shard['d']['main_id'], 10)
                self.assertEqual(shard['d']['fr_through_label']['names'], ['Béthune'])
                self.assertEqual(exitsigns.index_records(main, [ramp], self.coords, self.junctions), [])

    def test_missing_continuation_never_uses_the_opposite_direction(self):
        approach, opposite, _, ramp = self.expressway('primary', 'motorroad')
        record, = exitsigns.index_records([approach, opposite], [ramp], self.coords, self.junctions, french=True)
        self.assertNotIn('fr_continuation_id', record['ways'][0])
        self.assertNotIn('fr_continuation_tags', record['ways'][0])

    def test_different_route_cannot_donate_through_labels(self):
        approach, _, continuation, ramp = self.expressway('primary', 'motorroad')
        main = [(approach[0], approach[1], dict(approach[2], ref='D 301')),
                (continuation[0], continuation[1], dict(continuation[2], ref='D 941'))]
        record, = exitsigns.index_records(main, [ramp], self.coords, self.junctions, french=True)
        self.assertNotIn('fr_continuation_tags', record['ways'][0])

    def test_lower_class_exit_requires_a_restricted_mainline_and_directed_ramp(self):
        approach, _, _, ramp = self.expressway('primary', 'motorroad')
        for main_tags, ramp_refs, ramp_tags in (
            ({'highway': 'primary', 'oneway': 'yes'}, ramp[1], ramp[2]),
            ({**approach[2], 'oneway': 'no'}, ramp[1], ramp[2]),
            (approach[2], ramp[1][::-1], {**ramp[2], 'oneway': 'no', 'destination': 'Houdain'}),
        ):
            with self.subTest(main=main_tags, ramp=ramp_tags):
                main = [(approach[0], approach[1], main_tags)]
                link = [(ramp[0], ramp_refs, ramp_tags)]
                self.assertEqual(exitsigns.index_records(main, link, self.coords, self.junctions, french=True), [])

    def test_default_us_motorway_record_keeps_its_existing_payload(self):
        coords = {1: (-85.007, 41.7), 2: (-85.003, 41.7), 3: (-85., 41.7),
                  4: (-84.9995, 41.6997), 5: (-84.999, 41.6994), 6: (-84.993, 41.7)}
        highway = {'highway': 'motorway', 'oneway': 'yes', 'ref': 'I 69'}
        ramp = {'highway': 'motorway_link', 'oneway': 'yes', 'destination': 'Auburn;Angola'}
        junction = {'highway': 'motorway_junction', 'ref': '36'}
        main = [(10, [1, 2, 3], highway), (11, [3, 6], {**highway, 'destination': 'Fort Wayne'})]
        record, = exitsigns.index_records(main, [(20, [3, 4, 5], ramp)], coords, {3: junction})
        self.assertEqual(record, {'id': -20, 'lon': coords[3][0], 'lat': coords[3][1],
                                  'tags': junction, 'kind': 'exit', 'ways': [{
                                      'label': {'ref': '36', 'names': ['Auburn', 'Angola'], 'routes': []},
                                      'approach': [coords[n] for n in (1, 2, 3)],
                                      'ramp': [coords[n] for n in (3, 4, 5)], 'side': 1,
                                      'main_ids': [10], 'main_id': 10, 'ramp_id': 20,
                                      'main_tags': highway, 'ramp_tags': ramp,
                                  }]})

    def test_france_overlay_keeps_corsican_sources_and_filters_across_the_border(self):
        countries = countrybounds.BandIndex(COUNTRY_BANDS)
        lon, lat = 9.437, 42.6685
        points = {node: (round(x - 2.55 + lon, 6), round(y - 50.45 + lat, 6))
                  for node, (x, y) in self.coords.items()}
        ids = np.array(sorted(points), np.int64)
        xs, ys = np.array([points[node] for node in ids]).T
        places = build_sign_tags.Places(ids, xs, ys)
        approach, opposite, continuation, ramp = self.expressway('secondary', 'expressway')
        main = [(way, np.array(nodes, np.int64), tags) for way, nodes, tags in (approach, opposite, continuation)]
        links = [(ramp[0], np.array(ramp[1], np.int64), ramp[2])]
        french, = build_sign_tags.exits(main, links, self.junctions, {}, places, include_german=False)
        italy = dict(french, lon=9.389, lat=41.185)
        row, = french['ways']
        two_way = {**french, 'ways': [{**row, 'ramp_tags': {**row['ramp_tags'], 'oneway': 'no'}}]}
        found = build_sign_tags.france_exits([french, italy, two_way], countries)
        self.assertEqual(found, [french])
        standard = build_sign_tags.through(main, found, {}, places)
        through = build_sign_tags.through(main, found, {}, places, overlay=True)
        self.assertEqual(standard, [])
        self.assertIn(['Béthune'], [source['d']['label']['names'] for source in through])
        through = build_sign_tags.inside_france(through, countries)
        records = build_sign_tags.exit_records(found, overlay=True) + through
        stats = {'exits': len(found), 'through': len(through), 'miles': 0}
        with TemporaryDirectory() as temp:
            output, repeat = [Path(temp) / part for part in ('first', 'repeat')]
            build_sign_tags.write(output, records, stats, overlay=True)
            build_sign_tags.write(repeat, records[::-1], stats, overlay=True)
            manifest = json.loads((output / 'manifest.json').read_text())
            self.assertEqual(manifest, json.loads((repeat / 'manifest.json').read_text()))
            self.assertEqual((manifest['overlay'], manifest['format'], manifest['zoom']), ('france', 1, 7))
            self.assertRegex(manifest['built'], r'^sha256:[0-9a-f]{64}$')
            tags = SignTags(None, None, local=output)
            exit_, = tags.query(lon-.01, lat-.01, lon+.01, lat+.01, kinds={'exit'})
            self.assertEqual(tags.query(9.38, 41.17, 9.40, 41.20), [])
        payload = exit_['exit']
        self.assertEqual((payload['main_id'], payload['fr_continuation_id'], payload['ramp_id']), (10, 12, 20))
        self.assertEqual(payload['fr_through_label']['names'], ['Béthune'])
        self.assertTrue(payload['fr_only'])
        np.testing.assert_allclose(payload['approach'], [points[n] for n in (1, 3)], atol=1e-6)
        np.testing.assert_allclose(payload['ramp'], [points[n] for n in (3, 6, 7)], atol=1e-6)


if __name__ == '__main__':
    unittest.main()
