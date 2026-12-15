"""The offline paired-geometry audit must distinguish support and exclusion from area."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
import audit_fr_cliff as audit


class AuditTest(unittest.TestCase):
    def test_collision_multiset_ignores_partition_but_checks_every_vertex(self):
        tri = np.arange(36, dtype='f').reshape(-1, 3, 3)
        other = tri[::-1, ::-1].copy()
        np.testing.assert_array_equal(audit.signature(tri), audit.signature(other))
        other[2, 0, 0] += .01
        self.assertFalse(np.array_equal(audit.signature(tri), audit.signature(other)))

    def test_footprints_are_unions_and_ignore_vertical_projection(self):
        tri = np.array([[[0, 0, 0], [1, 0, 0], [0, 1, 1]], [[1, 1, 1], [1, 0, 0], [0, 1, 1]],
                        [[0, 0, 0], [0, 0, 2], [0, 1, 1]]])
        footprint = audit.footprint(np.concatenate((tri, tri)), 16)
        self.assertEqual(footprint.sum()*audit.PITCH**2, 1.)
        self.assertEqual(audit.islands(footprint), 1)
        self.assertEqual(audit.islands(footprint[8:]), 0)

    def test_gap_count_requires_two_ends_and_consistent_orientation(self):
        gx = np.zeros((5, 28))
        gy = np.ones_like(gx)
        support = np.ones_like(gx, bool)
        hit = np.zeros_like(gx, bool)
        hit[:, (1, 12)] = True
        self.assertEqual(audit.gap_metrics(audit.gap_runs(support, hit, gx, gy)),
                         dict(gaps=1, gap_m=20, longest_gap_m=20))
        self.assertEqual(audit.gap_metrics(audit.gap_runs(support.T, hit.T, gy.T, gx.T))['gap_m'], 20)
        # Flat bench through one half, opposite wall through the other.
        support[:3, 5] = False
        gy[3:, 11:] = -1
        self.assertFalse(audit.gap_runs(support, hit, gx, gy).any())

    def test_control_cannot_hide_new_rock_under_a_net_area_reduction(self):
        from collections import defaultdict
        row = defaultdict(int)
        hits = np.zeros((10, 10), bool)
        data = dict(support=hits, planted=hits, hits=hits, gx=hits, gy=hits, cover=hits)
        row['bank_tris'] = 300
        repaired = row.copy()
        repaired['bank_tris'] = 0
        repaired['face_tris'] = 1
        changed = dict(data, hits=~hits)
        self.assertEqual(audit.compare(row, repaired, data, changed, True)['status'], 'regressed')

    def test_unavailable_and_unresolved_sites_never_count_as_correctly_excluded(self):
        rows = [dict(group='cut', region='test', eligible=0, status=status)
                for status in ('unchanged', 'missing', 'failed', 'unresolved')]
        summary, = audit.totals(rows, 'group', 'region')
        self.assertEqual(summary['candidates'], 4)
        self.assertEqual(summary['excluded'], 1)
        self.assertEqual(summary['undetermined'], 3)

    def test_seam_screens_both_sides_of_the_clip(self):
        from types import SimpleNamespace
        face = np.array([[[1., -.5, 0.], [1., .5, 1.], [.5, .5, 1.]]])

        def neighbour(box):
            self.assertEqual(box, (1., -1., 17., 1.))
            return SimpleNamespace(positions=np.array([[0., .5, 0.], [0., 1.5, 1.], [0., 1., 2.]]))
        samples, mismatch = audit.seam(face, (-1., -1., 1., 1.), neighbour)
        self.assertEqual((samples, mismatch), (5, 1))

    def test_joint_control_keeps_failed_shoreline_in_the_denominator(self):
        control = dict(group='control', split='dev', status='unchanged', eligible=0)
        audit.merge_control(control, dict(status='failed', reason='incomplete', failure='missing input'))
        rolled, = audit.totals([control], 'group')
        self.assertEqual(rolled['failed'], 1)
        self.assertEqual(rolled['excluded'], 0)
        self.assertEqual(control['failure'], 'missing input')
        self.assertEqual(list(audit.measurements([control])), [])

    def test_empty_and_overlay_only_sites_count_separately(self):
        grouped, = audit.totals([dict(group='cut', status='improved', eligible=1,
                                      face_tris_before=0, face_tris_after=0, bank_tris_before=42, bank_tris_after=0)],
                                 'group')
        self.assertEqual(grouped['zero_face_before'], 1)
        self.assertEqual(grouped['zero_face_and_bank_before'], 0)
        self.assertEqual(grouped['zero_face_and_bank_after'], 1)


if __name__ == '__main__':
    unittest.main()
