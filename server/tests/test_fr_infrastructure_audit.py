"""The infrastructure audit must preserve missing coverage, geometry ownership and source provenance."""
from contextlib import redirect_stderr
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
import audit_fr_infrastructure as audit


def interval(status, length, roadside='none', category='A'):
    return dict(start=[1.5, 45.1], end=[1.5, 45.2], length_m=length, category=category, status=status,
                issues=['gap'] if status == 'unresolved' else [], roadside=roadside)


class InfrastructureAuditTest(unittest.TestCase):
    def test_accounted_unresolved_lengths_are_not_protected(self):
        rows = [interval('mapped', 15), interval('inferred', 10), interval('structure', 5),
                interval('exception', 30), interval('unresolved', 20, 'inferred')]
        totals = audit.totals(rows)
        self.assertEqual(totals['protected_m'], 30)
        self.assertEqual(totals['required_m'], 50)
        self.assertEqual(totals['unresolved_m'], 20)
        self.assertEqual(totals['protected_pct'], 60.)
        self.assertEqual(totals['roadside_m']['inferred'], 20)
        self.assertIsNone(audit.totals([])['protected_pct'])
        self.assertIsNone(audit.totals([interval('exception', 2)])['protected_pct'])
        features = list(audit.overlay(rows))
        self.assertEqual(len({f['properties']['stroke'] for f in features}), 5)
        self.assertEqual(features[-1]['geometry']['coordinates'][0], rows[-1]['start'])
        self.assertEqual(features[-1]['properties']['issues'], 'gap')

    def test_packed_barrier_payload_references_the_materialized_groups(self):
        import guardrails
        row = [guardrails.G_JERSEY, 21., 0., 2., 1., 1., 1., -1., 1., 0., 0., 0., 1., 0., 0., 0., 1.]
        self.assertEqual(audit.barrier_payload([]), b'')
        data = json.loads(audit.barrier_payload([row]))['guardrails']
        self.assertEqual(data['items'], [row])
        self.assertEqual(data['groups'][data['items'][0][0]], 'jersey')

    def test_join_signs_without_duplicate_decisions_or_unverified_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'decisions.json'
            doc = dict(mode='inventory', release='R', decisions=[dict(id=52, ref='A20')])
            path.write_text(json.dumps(doc))
            with self.assertRaises(ValueError):
                audit.read_signs([path], 'R')
            path.write_text(json.dumps(dict(doc, mode='generated')))
            with self.assertRaises(ValueError):
                audit.read_signs([path], 'S')
            self.assertEqual(audit.read_signs([path, path], 'R'), doc['decisions'])

    def test_overlapping_queries_replay_one_owner_per_tile(self):
        at = (45.09877, 1.51877)
        bbox = (1.518769, 45.098769, 1.518771, 45.098771)
        rows = [interval('structure', 37), interval('unresolved', 5, category='B')]
        with patch.object(audit, 'build_site'), patch.object(audit, 'tile_rows',
                return_value=(rows, dict(counts={'inferred_median': 0}))) as called, redirect_stderr(io.StringIO()):
            report = audit.replay(None, None, [at, at], 0., bbox, [])
        self.assertEqual(called.call_count, 1)
        self.assertEqual(report['tiles'][0]['sites'], [0, 1, 2])
        self.assertEqual(report['summary']['A']['protected_m'], 37)
        self.assertEqual(report['summary']['B']['unresolved_m'], 5)
        self.assertEqual(report['summary']['C']['intervals'], 0)

    def test_failed_tile_is_reported_and_cannot_claim_coverage(self):
        with patch.object(audit, 'build_site', side_effect=OSError('no DEM')), redirect_stderr(io.StringIO()):
            report = audit.replay(None, None, [(44.13632, 3.02470)], 0., None, [])
        self.assertEqual(report['failures'][0]['sites'], [0])
        self.assertEqual(report['failures'][0]['message'], 'no DEM')
        self.assertEqual(report['requested_tiles'], 1)
        self.assertIsNone(report['summary']['A']['protected_pct'])
