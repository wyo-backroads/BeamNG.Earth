"""The packaged France guide-sign overlay uses the weekly shard format and source identities."""
import gzip
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import countrybounds
import euguardrails
import frdestinationfallbacks
import frhighway_refs
import geodesy
import highwaysigns
import railtags
import roads
import signshards


LAT, LON = 50.45, 2.55


class FrenchBoundary:
    """A straight fixture boundary so neighbouring sign rows can be on different sides."""

    def at(self, lat, lon):
        return 'FR' if lat < LAT + .005 else 'BE'

    def codes_at(self, points):
        return [self.at(*point) for point in points]


def guide(obj_id, source_id, name, *, kind='exit', lon=LON, lat=LAT, reverse=False, **fields):
    label = {'ref': '7', 'names': [name], 'routes': []}
    step = -.003 if reverse else .003
    data = dict(label=label, approach=[[round(lon-step, 6), lat], [lon, lat]], main_ids=[source_id], **fields)
    if kind == 'exit':
        data['ramp_id'] = data.get('ramp_id', -obj_id)
    else:
        data['point'] = [lon, lat]
    return {'id': obj_id, 'lon': lon, 'lat': lat, 'tags': {}, 'ways': [], kind: data}


def write(folder, rows, *, built='sha256:test', overlay=True):
    cells = {}
    for obj in rows:
        key = next(k for k in signshards.KINDS.values() if k in obj)
        kind = next(k for k, value in signshards.KINDS.items() if value == key)
        lon, lat = obj['lon'], obj['lat']
        data = dict(obj[key])
        for p in signshards.PATHS:
            if p in data:
                data[p] = signshards.encode_path(data[p], lon, lat)
        x, y = signshards.tile(lat, lon)
        cells.setdefault((x, y), []).append(dict(id=obj['id'], k=kind, lon=lon, lat=lat, d=data))
    for (x, y), records in cells.items():
        dest = folder / str(x) / f'{y}.json.gz'
        dest.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(dest, 'wt', encoding='utf-8') as gz:
            json.dump({'objects': records}, gz)
    folder.mkdir(parents=True, exist_ok=True)
    manifest = dict(format=signshards.FORMAT, zoom=signshards.ZOOM, built=built)
    if overlay:
        manifest['overlay'] = 'france'
    (folder / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')


class FrenchOverlayTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.frame = geodesy.EnuFrame(LAT, LON)
        self.country = FrenchBoundary()

    def source(self):
        return highwaysigns.Source(SimpleNamespace(cache_dir=None, fetcher=None), french_dir=self.folder / 'fr')

    def test_national_fallback_only_fills_the_same_directed_ramp(self):
        missing = guide(-22, 10, 'Reached village', fr_inferred_destination='shared_connector')
        inferred = guide(-20, 10, 'Inferred', fr_inferred_destination='onward_destination')
        inferred['exit']['label']['routes'] = ['D99']
        authored = guide(-19, 10, 'Posted', fr_reference='checked')
        wrong = guide(-21, 11, 'Wrong approach', reverse=True, fr_inferred_destination='onward_destination')
        live = guide(-20, 10, '')
        live['exit']['label'].update(names=[], routes=['D6'])
        other = guide(-21, 11, '')
        other['exit']['label']['names'] = []
        with mock.patch.object(frdestinationfallbacks, 'query', return_value=[inferred, wrong, missing]):
            rows = highwaysigns._destination_fallbacks([authored, live, other], (4., 48., 4.5, 48.5))
        self.assertIs(rows[0], authored)
        self.assertEqual(rows[1]['exit']['label'], dict(ref='7', routes=['D6'], names=['Inferred']))
        self.assertEqual(live['exit']['label']['names'], [])
        self.assertIs(rows[2], other)
        self.assertTrue(rows[3]['exit']['fr_bundled'])
        self.assertTrue(rows[3]['exit']['fr_only'])

    def test_national_through_fallback_skips_a_posted_station_on_the_same_approach(self):
        posted = guide(1, 10, 'Posted', kind='through')
        duplicate = guide(2, 10, 'Inferred', kind='through', lon=LON+.0001, fr_inferred_destination=True)
        opposite = guide(3, 11, 'Opposite', kind='through', reverse=True, fr_inferred_destination=True)
        with mock.patch.object(frdestinationfallbacks, 'query', return_value=[duplicate, opposite]):
            rows = highwaysigns._destination_fallbacks([posted], (4., 48., 4.5, 48.5))
        self.assertEqual([r['id'] for r in rows], [1, 3])
        self.assertIs(rows[0], posted)
        self.assertTrue(rows[1]['through']['fr_bundled'])

    def test_national_data_is_lazy_and_optional(self):
        obj = guide(-20, 10, 'Indexed', fr_inferred_destination='shared_connector')
        data = {'format': 1, 'exits': [obj]}
        with gzip.open(self.folder / frdestinationfallbacks.FILES['exit'], 'wt', encoding='utf-8') as fh:
            json.dump(data, fh)
        self.addCleanup(frdestinationfallbacks._load.cache_clear)
        frdestinationfallbacks._load.cache_clear()
        with mock.patch.object(frdestinationfallbacks, 'DATA', self.folder):
            self.assertEqual(list(frdestinationfallbacks.query((LON-.01, LAT-.01, LON+.01, LAT+.01))), [obj])
            self.assertEqual(list(frdestinationfallbacks.query((0., 40., .05, 40.05))), [])
            stamp, missing = frdestinationfallbacks.version()
            self.assertIsNotNone(stamp)
            self.assertIsNone(missing)

    def test_national_fallback_can_add_a_proven_route_to_a_numbered_exit(self):
        current = guide(-20, 10, '')
        current['exit']['label']['names'] = []
        fallback = guide(-20, 10, '', fr_inferred_destination='connected_route')
        fallback['exit']['label'].update(ref='8', names=[], routes=['A88'])
        with mock.patch.object(frdestinationfallbacks, 'query', return_value=[fallback]):
            got, = highwaysigns._destination_fallbacks([current], (4., 48., 4.5, 48.5))
        self.assertEqual(got['exit']['label'], dict(ref='7', names=[], routes=['A88']))

    def test_regional_runtime_preserves_the_global_local_override_and_adds_only_french_guides(self):
        current = guide(-20, 10, 'Current', main_tags={'ref': 'A26', 'lanes': ''})
        older = guide(-20, 10, 'Older', main_tags={'ref': 'A1', 'lanes': '2', 'highway': 'motorway'}, main_id=10,
                      fr_through_label={'routes': [], 'names': ['Vers Lens']}, fr_continuation_id=11)
        recovered = guide(-21, 30, 'Recovered')
        foreign = guide(-22, 30, 'Belgium', lat=LAT + .009)
        write(self.folder / 'weekly', [current], built='weekly', overlay=False)
        write(self.folder / 'fr', [older, recovered, foreign])
        with mock.patch.object(railtags, 'SIGNS_DIR', str(self.folder / 'weekly')):
            source = self.source()
        with mock.patch.object(countrybounds, 'bundled', return_value=self.country), \
                mock.patch.object(frhighway_refs, 'supplement', side_effect=lambda live, *args: live):
            weekly = {r['id']: r for r in highwaysigns.tile_objects(source, self.frame, 0, 0) if 'exit' in r}
            french = {r['id']: r for r in highwaysigns.tile_objects(source, self.frame, 0, 0, french=True) if 'exit' in r}
        self.assertEqual(weekly, {-20: current})
        self.assertEqual(set(french), {-20, -21})
        self.assertEqual(french[-21], recovered)
        self.assertEqual(french[-20]['exit'], dict(current['exit'], main_id=10, fr_continuation_id=11,
                                                   main_tags={'ref': 'A26', 'lanes': '2', 'highway': 'motorway'},
                                                   fr_through_label=older['exit']['fr_through_label']))
        with mock.patch.object(euguardrails, 'enabled', return_value=False):
            self.assertEqual(source.version(), 'local:weekly')

    def test_metadata_uses_directed_source_identity_and_respects_current_continuation(self):
        continuing = {'routes': ['A26'], 'names': ['Current']}
        current = guide(-20, 10, 'Current exit', through_label=continuing, main_tags={'ref': 'A26'})
        topup = {'fr_through_label': {'routes': [], 'names': ['Stale']}, 'main_tags': {'highway': 'motorway'}}
        wrong_way = guide(-20, 11, 'Older', main_id=11, **topup)
        wrong_heading = guide(-20, 10, 'Older', reverse=True, **topup)
        distant = guide(-20, 10, 'Older', lon=LON+.01, **topup)
        current_in_belgium = guide(-20, 10, 'Current exit', lat=LAT+.0051)
        local_in_france = guide(-20, 10, 'Older', lat=LAT+.0049, **topup)
        for old, local in ((current, wrong_way), (current, wrong_heading), (current, distant),
                           (current_in_belgium, local_in_france)):
            self.assertEqual(highwaysigns._merge_french([old], [local], self.country), [old])

        compatible = guide(-20, 10, 'Older', main_id=11, **topup)
        new, = highwaysigns._merge_french([current], [compatible], self.country)
        self.assertEqual(new['exit'], dict(current['exit'], main_tags={'ref': 'A26', 'highway': 'motorway'}))

    def test_same_mapped_way_preserves_other_through_stations_and_foreign_guide_ids(self):
        current = guide(1, 10, 'Current', kind='through')
        same_place = guide(2, 10, 'Older', kind='through', lon=LON+.0001)
        opposite = guide(3, 10, 'Opposite', kind='through', reverse=True)
        distinct_station = guide(4, 10, 'Another station', kind='through', lon=LON+.006)
        distinct_way = guide(5, 11, 'Another way', kind='through')
        milestone = dict(id=-20, mile_marker={'mile': 34})
        collision = guide(-20, 10, 'Exit ID collision')
        result = highwaysigns._merge_french([current, milestone],
                                          [same_place, opposite, distinct_station, distinct_way, collision], self.country)
        self.assertEqual(result, [current, milestone, opposite, distinct_station, distinct_way])

    def test_mapped_itineraries_fill_matching_directed_exit_and_through_labels(self):
        for kind in ('exit', 'through'):
            with self.subTest(kind=kind):
                current = guide(10, 100, 'Signed city', kind=kind)
                current[kind]['label']['routes'] = ['A20']
                local = guide(10, 100, 'S 4', kind=kind)
                opposite = guide(10, 100, 'S 5', kind=kind, reverse=True)
                wrong_way = guide(10, 200, 'S 5', kind=kind)
                result, = highwaysigns._merge_french([current], [opposite, wrong_way, local], self.country)
                self.assertEqual(result[kind]['label'], dict(ref='7', names=['Signed city'], routes=['A20'],
                                                            fr_itineraries=['S4']))
                self.assertNotIn('fr_itineraries', current[kind]['label'])

                current[kind]['label']['fr_itineraries'] = ['S8']
                result, = highwaysigns._merge_french([current], [local], self.country)
                self.assertIs(result, current)

                current[kind]['label']['fr_itineraries'] = []
                result, = highwaysigns._merge_french([current], [local], self.country)
                self.assertIs(result, current)

    def test_reviewed_itinerary_registers_are_not_changed_by_the_overlay(self):
        reviewed = guide(10, 100, 'Signed city', fr_reference='checked')
        reviewed['exit']['label']['fr_blocks'] = [{'colour': 'yellow', 'names': ['S10']}]
        local = guide(10, 100, 'S 4')
        result, = highwaysigns._merge_french([reviewed], [local], self.country)
        self.assertIs(result, reviewed)

    def test_reviewed_site_is_retained_with_local_copy_of_the_exact_ramp(self):
        site = next(s for s in frhighway_refs.addon_catalogue()['exits'] if s['review'].get('fallback_only'))
        lo, la = site['review']['junction']
        ramp = site['review']['ramp_id']
        frame = geodesy.EnuFrame(la, lo)
        source_data = dict(site['source'], label={'ref': '9', 'names': ['Different'], 'routes': []})
        source_data['fr_through_label'] = source_data['label']
        local = dict(id=-ramp, lon=lo, lat=la, exit=source_data)
        write(self.folder / 'fr', [local])
        with mock.patch.object(countrybounds, 'bundled', return_value=SimpleNamespace(
                codes_at=lambda pts: ['FR'] * len(pts), at=lambda *pt: 'FR')):
            found = highwaysigns.tile_objects(self.source(), frame, 0, 0, french=True)
        actual, = [row for row in found if row.get('exit', {}).get('ramp_id') == ramp]
        self.assertEqual(actual['exit'], dict(site['source'], fr_bundled=True))

    def test_revisit_stamp_requires_coverage_and_exact_french_membership(self):
        write(self.folder / 'fr', [guide(-20, 10, 'Nearby')])
        source = self.source()
        box = roads.tile_bbox(0, 0)
        with mock.patch.object(euguardrails, 'enabled', return_value=True), \
                mock.patch.object(countrybounds, 'bundled', return_value=self.country) as borders, \
                mock.patch.object(countrybounds, 'signature', return_value='borders'):
            self.assertEqual(source.french_overlay_version(geodesy.EnuFrame(40., -77.), box), ())
            borders.assert_not_called()
            self.assertEqual(source.french_overlay_version(geodesy.EnuFrame(LAT+.025, LON), box), ())
            borders.assert_called_once()
            self.assertEqual(source.french_overlay_version(self.frame, box),
                             ('fr-sign-overlay', 'local:sha256:test', 'borders'))

    def test_missing_or_invalid_overlay_does_not_fetch_country_or_change_the_stamp(self):
        box = roads.tile_bbox(0, 0)
        with mock.patch.object(countrybounds, 'bundled') as borders:
            self.assertEqual(self.source().french_overlay_version(self.frame, box), ())
            write(self.folder / 'fr', [guide(-20, 10, 'Ignored')])
            (self.folder / 'fr' / 'manifest.json').write_text('{"format":999}', encoding='utf-8')
            self.assertIsNone(self.source().french_overlay)
            self.assertEqual(self.source().french_overlay_version(self.frame, box), ())
            borders.assert_not_called()

    def test_revisit_stamp_covers_the_guide_search_across_a_shard_seam(self):
        seam = signshards.tile_bounds(*signshards.tile(LAT, LON))[2]
        frame = geodesy.EnuFrame(LAT, seam-.005)
        write(self.folder / 'fr', [guide(-20, 10, 'Next shard', lon=seam+.005)])
        source = self.source()
        box = roads.tile_bbox(0, 0)
        with mock.patch.object(euguardrails, 'enabled', return_value=True), \
                mock.patch.object(countrybounds, 'bundled', return_value=self.country), \
                mock.patch.object(countrybounds, 'signature', return_value='borders'):
            self.assertEqual(source.french_overlay_version(frame, box),
                             ('fr-sign-overlay', 'local:sha256:test', 'borders'))


if __name__ == '__main__':
    unittest.main()
