"""The official crossing supplement only uses documented public road protection."""
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys
import unittest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
import build_fr_sncf_crossings as build


def catalogue(count):
    return dict(dataset_id=build.DATASET, metas={'default': {
        'publisher': 'SNCF Réseau', 'license': 'Open Database License (ODbL)', 'records_count': count,
        'modified': '2022-03-24T10:18:05+00:00', 'data_processed': '2026-11-24T15:30:37+00:00'}})


def labelled_export(rows):
    buffer = io.StringIO(newline='')
    writer = csv.writer(buffer, delimiter=';')
    writer.writerow(build.FIELDS)
    writer.writerows(rows)
    return buffer.getvalue().encode('utf-8-sig')


class SncfCrossingBuilderTest(unittest.TestCase):
    def test_supported_classes_only_and_source_provenance(self):
        classes = (0, 10, 11, 17, 18, 19, 20, 21, 31, 41, 42, 99)
        rows = [(1000+kind, f'CLASSE {kind:02d}', 2+kind/1000., 46.1243218) for kind in classes]
        raw = labelled_export(rows)
        snapshot = build.compile_snapshot(raw, catalogue(len(rows)))
        self.assertEqual(snapshot['crossings'], [[1017, 2.017, 46.124322, 'sal2'],
                                                 [1018, 2.018, 46.124322, 'sal2'],
                                                 [1019, 2.019, 46.124322, 'sal4'],
                                                 [1020, 2.020, 46.124322, 'ungated'],
                                                 [1021, 2.021, 46.124322, 'flash']])
        self.assertEqual(snapshot['counts']['unsupported_class'], 7)
        self.assertEqual(snapshot['source']['csv_sha256'], hashlib.sha256(raw).hexdigest())
        self.assertEqual(snapshot['source']['license'], 'ODbL-1.0')
        self.assertEqual(json.loads(gzip.decompress(build.pack(snapshot))), snapshot)
        self.assertEqual(build.pack(snapshot), build.pack(build.compile_snapshot(raw, catalogue(len(rows)))))

    def test_duplicate_owners_and_conflicting_locations(self):
        rows = [(1, 'CLASSE 17', 1.0, 48.0), (1, 'CLASSE 17', 1.0, 48.0),
                (2, 'CLASSE 18', 1.0, 48.0), (3, 'CLASSE 19', 1.1, 48.0),
                (3, 'CLASSE 19', 1.5, 48.0), (5, 'CLASSE 19', 1.3, 48.0),
                (6, 'CLASSE 20', 1.3, 48.0), (7, 'CLASSE 20', 1.4, 48.0),
                (8, 'CLASSE 00', 1.4, 48.0), (9, 'CLASSE 20', 1.400010, 48.0)]
        a = build.compile_snapshot(labelled_export(rows), catalogue(len(rows)))
        b = build.compile_snapshot(labelled_export(reversed(rows)), catalogue(len(rows)))
        self.assertEqual(a['crossings'], [[1, 1.0, 48.0, 'sal2'], [7, 1.4, 48.0, 'ungated'],
                                         [9, 1.400010, 48.0, 'ungated']])
        self.assertEqual(a['crossings'], b['crossings'])
        self.assertEqual(a['counts'], b['counts'])
        self.assertEqual(a['counts']['duplicates'], 2)
        self.assertEqual(a['counts']['ambiguous_ids'], 1)
        self.assertEqual(a['counts']['conflicting_points'], 1)

    def test_rejects_bad_coordinates_ids_and_incomplete_metadata(self):
        rows = [(1, 'CLASSE 17', 2., 48.), ('invalid', 'CLASSE 17', 2., 48.1),
                (2, 'CLASSE 17', 'nan', 'inf'), (3, 'CLASSE 17', 700000, 6600000),
                (4, 'CLASSE 17', '', 48.)]
        raw = labelled_export(rows)
        snapshot = build.compile_snapshot(raw, catalogue(len(rows)))
        self.assertEqual(snapshot['counts']['invalid'], 4)
        self.assertEqual(snapshot['crossings'], [[1, 2., 48., 'sal2']])
        with self.assertRaisesRegex(ValueError, 'catalogue describes'):
            build.compile_snapshot(raw, catalogue(len(rows)+1))
        with self.assertRaisesRegex(ValueError, 'CSV'):
            build.compile_snapshot(b'not the export', catalogue(len(rows)))
        with self.assertRaisesRegex(ValueError, 'catalogue metadata'):
            build.compile_snapshot(raw, {'metas': None})
        for field, value in (('license', 'another licence'), ('modified', '2022-03-24')):
            with self.subTest(field=field):
                changed = catalogue(len(rows))
                changed['metas']['default'][field] = value
                with self.assertRaises(ValueError):
                    build.compile_snapshot(raw, changed)

    def test_bundle_has_documented_controls_at_reference_crossings(self):
        bundle = json.loads(gzip.decompress(build.DESTINATION.read_bytes()))
        self.assertEqual(bundle['source']['publisher'], 'SNCF Réseau')
        self.assertEqual(bundle['counts']['by_protection'].keys(), {'sal2', 'sal4', 'ungated', 'flash'})
        by_id = {row[0]: row[3] for row in bundle['crossings']}
        self.assertEqual(len(by_id), len(bundle['crossings']))
        self.assertEqual(by_id.get(30000027139), 'sal4')
        self.assertEqual(by_id.get(30000027140), 'sal2')


if __name__ == '__main__':
    unittest.main()
