"""A late road layer must reach signs even if the anchor and tile have not changed."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import countrybounds
import dirsigns
import euguardrails
import highwaysigns
import mapcells
import revisit
import roads
import roadsigns
import signroads
from test_roads import FRAME, LAT, LON, features


def road(fid):
    return features([[(-100, 0), (100, 0)]], ['primary'], ids=[fid])


class RecoveryTest(unittest.TestCase):
    def test_missing_provisional_and_short_neighbor_replaced(self):
        for reason in ('missing', 'fallback', 'short', 'expired'):
            with self.subTest(reason=reason), patch.object(mapcells, 'cells_near_points', return_value=[1, 2]):
                layers = {1: road('home'), 2: road('old')}
                if reason == 'missing':
                    layers[2] = None
                if reason == 'fallback':
                    layers[2]._bnge_fallback = 1.
                if reason == 'short':
                    layers[2]._bnge_short = [1.]

                def cell(key):
                    if reason == 'expired' and key == 2 and layers[2].ids[0] == 'old':
                        revisit.expires(1234.)
                    return layers[key]

                ctx = signroads.Context(cell)
                p = [[LON, LAT]]
                for _ in range(2):
                    with revisit.scope() as rd:
                        ctx.around(p)
                        ctx.pavements(FRAME, p)
                    self.assertFalse(rd.inputs_complete)
                    self.assertFalse(ctx.cache)
                    self.assertFalse(ctx._hoods)
                layers[2] = road('new')
                with revisit.scope() as rd:
                    merged = ctx.around(p)
                    rows = ctx.pavements(FRAME, p)
                    self.assertEqual(list(merged.ids), ['home', 'new'])
                    self.assertEqual([r[0] for r in rows], ['home', 'new'])
                    self.assertIs(merged, ctx.around(p))
                    self.assertIs(rows, ctx.pavements(FRAME, p))
                self.assertTrue(rd.inputs_complete)

    def test_incomplete_widths_replay_fault_and_recover(self):
        f = road('test')

        def missing(*_):
            revisit.fault(here=True)
            return [None]

        with patch.object(roads, 'road_specs', side_effect=missing) as reader:
            for _ in range(2):
                with revisit.scope() as rd:
                    self.assertEqual(signroads.cell_specs(f), [None])
                self.assertFalse(rd.inputs_complete)
            self.assertEqual(reader.call_count, 1)
        self.assertIsNotNone(f._bnge_short[0])
        self.assertIsNotNone(signroads.cell_specs(road('test'))[0])

    def test_lidar_rule_reused_only_in_memory(self):
        f = road('test')
        f._lidar_rule = True

        def cell(_):
            revisit.fault(lidar=True)
            return f

        ctx = signroads.Context(cell)
        with patch.object(mapcells, 'cells_near_points', return_value=[1]):
            with revisit.scope():
                merged = ctx.around([[LON, LAT]])
            with revisit.scope() as hit:
                self.assertIs(merged, ctx.around([[LON, LAT]]))
            self.assertEqual((hit.n, hit.lidar), (0, 1))

    def test_late_joins_invalidate_both_neighborhoods(self):
        versions = {'lanes': None}
        source = highwaysigns.Source(SimpleNamespace(versions=lambda: versions), tags=object(), french_dir=None)
        ctx = source.context(None, None)
        for name in ('lanes', 'rails', 'drive'):
            self.assertIs(ctx, source.context(None, None))
            versions[name] = 'updated'
            fresh = source.context(None, None)
            self.assertIsNot(ctx, fresh)
            self.assertEqual(len(source.contexts), 1)
            ctx = fresh
        for _ in range(2 * highwaysigns.MAX_SIGN_CONTEXTS):
            source.context(object(), None)
        self.assertEqual(len(source.contexts), highwaysigns.MAX_SIGN_CONTEXTS)

    def test_foreign_anchor_cannot_duplicate_french_poles(self):
        self.assertIsNone(roadsigns.system('FR'))
        self.assertNotIn('FR', dirsigns.styles()['countries'])
        signs = np.array([[0., 100.], [10., 200.], [20., 300.]])
        bounds = SimpleNamespace(codes_at=lambda points: ['DE', 'FR', None])
        with patch.object(countrybounds, 'bundled', return_value=bounds):
            with patch.object(euguardrails, 'enabled', return_value=True):
                np.testing.assert_array_equal(roadsigns._outside_french_layout(FRAME, signs), signs[[0, 2]])
            with patch.object(euguardrails, 'enabled', return_value=False):
                self.assertIs(roadsigns._outside_french_layout(FRAME, signs), signs)


if __name__ == '__main__':
    unittest.main()
