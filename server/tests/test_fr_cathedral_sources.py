"""Regression cases for the offline French cathedral snapshot adapter."""

import gzip
import json
from pathlib import Path
import sys
import tempfile
import unittest


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
from fr_cathedral_sources import read_candidates


def _geometry(points):
    return [{'lon': x, 'lat': y} for x, y in points]


def _rectangle(x, y, width, height):
    return [(x, y), (x + width, y), (x + width, y + height), (x, y + height), (x, y)]


def _way(ident, tags, points):
    return {'type': 'way', 'id': ident, 'tags': tags, 'geometry': _geometry(points)}


class FrenchCathedralSourcesTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.raw = self.directory / 'test.json.gz'
        self.catalogue = self.directory / 'test.csv'
        self.catalogue.write_text(
            'Reference|Denomination_de_l_edifice\nPA00000011|cathédrale\nPA00000012|palais\n',
            encoding='utf-8',
        )

    def _read(self, elements):
        self.raw.write_bytes(gzip.compress(json.dumps({'elements': elements}).encode()))
        return read_candidates(self.raw, self.catalogue)

    def test_keeps_real_building_identity_and_only_its_measured_parts(self):
        footprint = _rectangle(1.0, 48.0, 0.001, 0.001)
        rows = [
            _way(1, {'building': 'church', 'name': 'Cathédrale Exemple',
                     'architecture': 'gothique', 'height': '25,5 m', 'ref:mhs': 'PA00000011',
                     'wikidata': 'Q123'}, footprint),
            _way(2, {'building': 'cathedral', 'name': 'Archevêché',
                     'ref:mhs': 'PA00000011', 'wikidata': 'Q124'}, _rectangle(1.001, 48.0, 0.001, 0.001)),
            _way(3, {'building:part': 'tower', 'height': '198 ft'}, _rectangle(1.0001, 48.0001, 0.0001, 0.0001)),
            _way(4, {'building:part': 'tower', 'height': '155 m'}, _rectangle(1.0011, 48.0001, 0.0001, 0.0001)),
            _way(5, {'building': 'cathedral', 'building:part': 'no'},
                 _rectangle(1.1, 48.0, 0.001, 0.001)),
        ]
        actual = self._read(rows)
        self.assertEqual([record['id'] for record in actual], ['w1', 'w5'])
        cathedral = actual[0]
        self.assertEqual(cathedral['style'], 'gothic')
        self.assertEqual(cathedral['wikidata'], 'Q123')
        self.assertEqual(cathedral['heritage_ref'], 'PA00000011')
        self.assertEqual(cathedral['height_m'], 25.5)
        self.assertEqual(cathedral['part_heights_m'], [60.35])

    def test_relation_preserves_courtyard_and_equivalent_outline_alias(self):
        outer = _rectangle(1.0, 48.0, 0.002, 0.002)
        inner = _rectangle(1.0005, 48.0005, 0.001, 0.001)
        tags = {'building': 'cathedral', 'name': 'Cathédrale Exemple'}
        rows = [
            _way(10, tags, outer),
            {'type': 'relation', 'id': 20, 'tags': {**tags, 'type': 'multipolygon'}, 'members': [
                {'type': 'way', 'ref': 10, 'role': 'outer', 'geometry': _geometry(outer)},
                {'type': 'way', 'ref': 11, 'role': 'inner', 'geometry': _geometry(inner[:3])},
                {'type': 'way', 'ref': 12, 'role': 'inner', 'geometry': _geometry(inner[2:])},
            ]},
        ]
        actual = self._read(rows)
        self.assertEqual(len(actual), 1)
        self.assertEqual(actual[0]['osm_ids'], ['r20', 'w10'])
        self.assertEqual(actual[0]['polygons'], [[tuple(outer), tuple(inner)]])

    def test_partial_server_response_cannot_be_built(self):
        self.raw.write_bytes(gzip.compress(b'{"elements":[],"remark":"query timed out"}'))
        with self.assertRaisesRegex(ValueError, 'Incomplete Overpass response'):
            read_candidates(self.raw)


if __name__ == '__main__':
    unittest.main()
