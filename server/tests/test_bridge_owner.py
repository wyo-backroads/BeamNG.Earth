"""Cross-cell lane sections must not strand a valid span at the canonical-source filter."""
import os
import sys
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import lanesections
import mapcells
import revisit
import roadmesh
import roads
from test_chain_short import _Store, ENDS
from test_lanesections import merged
from test_roads import FRAME, LAT, LON, flat, rules


class SpanSourceTest(unittest.TestCase):
    def _copies(self):
        def original():
            f = merged()
            f.rules["flags"] = rules([(0, "is_bridge", 0., .1)])
            return f

        home = mapcells.cell_of(LAT, LON)
        other = home._replace(x=home.x+1)
        parent = original()
        split = lanesections.split(original(), FRAME)
        parent._bnge_cell, split._bnge_cell = (str(home),), (str(other),)
        return home, parent, split

    def test_whole_copy_holds_the_only_local_deck(self):
        home, parent, split = self._copies()
        def cell(k):
            return parent if k == home else split
        self.assertIn("id000", lanesections.replaced_roads([parent, split]))
        box = (-10., -10., 110., 10.)
        for layers in ([split, parent], [parent, split]):
            for owner in (roads.BridgeProfiles(FRAME, cell, flat),
                          roads.ChainView(roads.ChainStore(roads.BridgeProfiles, cell, flat), FRAME)):
                rows = owner.parts(layers, box)
                self.assertEqual([fid for fid, *_ in rows], ["id000"])
                self.assertEqual(owner.parts([parent], box)[0][3].tobytes(), rows[0][3].tobytes())
                chunks = roads._bridge_chunks(FRAME, {}, flat, box, owner, layers)
                surface = [c for c in chunks if c.get("deck") and not c.get("ctx")]
                self.assertEqual(len(surface), 1)
                self.assertGreater(len(roadmesh.deck(surface, (0., 0., 0.))[1]), 0)

    def test_canonical_lane_sections_still_win(self):
        home, parent, split = self._copies()
        parent._bnge_cell, split._bnge_cell = split._bnge_cell, parent._bnge_cell
        owner = roads.ChainView(roads.ChainStore(roads.BridgeProfiles,
                               lambda k: split if k == home else parent, flat), FRAME)
        rows = owner.parts([parent, split], (-10., -10., 110., 10.))
        self.assertEqual(len(rows), 1)
        self.assertIn("~lanes", rows[0][0])

    def test_nonfinite_chain_not_published_and_retry_succeeds(self):
        store = _Store()
        key = ("f", 0)
        with mock.patch.object(store, "_solve", return_value=[np.array([1., np.nan])]):
            with revisit.scope() as visit:
                self.assertIsNone(store._chain_of(key, ENDS))
            self.assertFalse(visit.complete)
            self.assertNotIn(key, store.done)
        with revisit.scope() as retry:
            self.assertIsNotNone(store._chain_of(key, ENDS))
        self.assertTrue(retry.complete)

    def test_missing_road_cell_is_retryable(self):
        home, parent, _ = self._copies()
        store = roads.BridgeProfiles(FRAME, mock.Mock(side_effect=[None, parent]), flat)
        with revisit.scope() as visit:
            self.assertFalse(store._cell_entries(home)[0])
        self.assertFalse(visit.complete)
        with revisit.scope() as retry:
            self.assertTrue(store._cell_entries(home)[0])
        self.assertTrue(retry.complete)

    def test_short_chain_expires_even_without_joint_profiles(self):
        store = _Store("plain")
        key = ("f", 0)
        with mock.patch.object(roads, "PROFILE_RETRY_S", 1.), mock.patch.object(roads.time, "monotonic", return_value=5.):
            with revisit.scope() as visit:
                store._chain_of(key, ENDS)
            self.assertFalse(visit.complete)
            store.fault = None
            with revisit.scope() as waiting:
                store._chain_of(key, ENDS)
            self.assertFalse(waiting.complete)
        with mock.patch.object(roads.time, "monotonic", return_value=7.), revisit.scope() as retry:
            store._chain_of(key, ENDS)
        self.assertTrue(retry.complete)
        self.assertEqual(store.solves, 2)
