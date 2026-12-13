"""Offline French corridor data and directed applicability checks."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
import build_fr_liaisons as build
import fr_liaisons as links


class LiaisonTest(unittest.TestCase):
    def test_traced_reference_order_and_distinct_directions(self):
        forward = links.support('Le Havre', ['A 13', 'A13', 'A29', 'N1029', 'A29'], origin='Caen')
        self.assertEqual(forward['matched_refs'], ['A13', 'A29', 'N1029', 'A29'])
        self.assertEqual(forward['origin'], 'CAEN')
        self.assertEqual(forward['record'], 'p019-14')
        self.assertEqual(forward['revision'], '2025-07-25')
        self.assertEqual(links.support('Caen', ['A29', 'A13'], origin='Le Havre')['record'], 'p049-11')
        self.assertIsNone(links.support('Le Havre', ['A29', 'A13'], origin='Caen'))
        self.assertIsNone(links.support('Le Havre', ['A13', 'A131'], origin='Caen'))
        self.assertIsNone(links.support('Le Havre', ['A13', '', 'A29'], origin='Caen'))

    def test_a_route_does_not_establish_a_legend_or_lane(self):
        self.assertEqual(links.support('Paris', 'A13', origin='Caen')['record'], 'p019-17')
        # The printed reverse row is truncated. Do not assume reciprocation.
        self.assertIsNone(links.support('Caen', 'A13', origin='Paris'))
        for candidate in ('Caen', 'Paris'):
            info = links.support(candidate, ['A13'])
            self.assertEqual(info['source'], 'SDNSD')
            self.assertTrue({'lanes', 'toll', 'turn', 'observed'}.isdisjoint(info))
        self.assertIsNone(links.support('Beuzeville', ['A13']))
        self.assertIsNone(links.support('Paris', []))

    def test_no_shortcuts_through_annotation_or_generic_department_number(self):
        self.assertEqual(list(links.runs('p N338() N138 A13 la rue D60 A29(>.3)')), [['N138', 'A13'], ['D60']])
        self.assertIsNone(links.support('Amiens', ['D1001', 'N1']))
        self.assertEqual(links.support('Amiens', ['D1001', 'N1'], 'Abbeville')['origin'], 'ABBEVILLE')
        self.assertIsNone(links.support('Amiens', ['D1001', 'N1'], 'Paris'))

    def test_local_amendment_is_direction_and_exit_specific(self):
        move = links.scheme_support('Brionne', 'A 13', 26, 'Paris', 'Caen')
        self.assertEqual(move['record'], 'NC 2020-18 p1')
        self.assertEqual(move['source'], 'SDSDI')
        self.assertIsNone(links.scheme_support('Brionne', 'A13', 26, 'Caen', 'Paris'))
        self.assertIsNone(links.scheme_support('Brionne', 'A13', 28, 'Paris', 'Caen'))
        self.assertIsNone(links.scheme_support('Brionne', 'A29', 26, 'Paris', 'Caen'))
        self.assertIsNone(links.scheme_support('Pont-Audemer Est', 'A13', 26, 'Paris', 'Caen'))

    def test_provenance_and_source_gaps(self):
        doc = links.catalogue()
        rows = doc['links']
        self.assertEqual(doc['sha256'], build.SHA256)
        self.assertEqual(len({row['record'] for row in rows}), 4982)
        self.assertEqual(sum(1 for row in rows if links.usable(row)), 3258)
        self.assertEqual(sum(not row['itinerary'] for row in rows), 3)
        for row in rows:
            self.assertEqual(row['runs'], list(links.runs(row['itinerary'])))
            if not row['destination'] or not row['itinerary']:
                self.assertFalse(links.usable(row))

    def test_unreviewed_replacement_is_rejected_before_parsing(self):
        with TemporaryDirectory() as d:
            path = Path(d) / 'source.pdf'
            path.write_bytes(b'new layout')
            with self.assertRaisesRegex(ValueError, 'revision'):
                build.build(path)
