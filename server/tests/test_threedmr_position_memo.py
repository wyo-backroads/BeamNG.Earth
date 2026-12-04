"""Reuse tagged 3DMR coordinates across tiles while preserving placement precedence and retries."""
import os
import unittest
from collections import OrderedDict
from pathlib import Path
from unittest import mock

import threedmr


class ModelPositionMemoTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(mock.patch.object(threedmr, "_position_memo", OrderedDict()))
        self.enterContext(mock.patch.dict(os.environ))
        os.environ.pop(threedmr.NO_REPOSITION_ENV, None)
        self.info = self.enterContext(mock.patch.object(threedmr, "model_info", return_value={
            "lat": 48.85, "lon": 2.35,
        }))
        self.polygon = self.enterContext(mock.patch.object(threedmr, "osm_polygon_position", return_value=(48.86, 2.35)))

    def test_tiles_reuse_one_tagged_resolution_per_cache(self):
        first = threedmr.model_position(99, Path("one"))
        self.assertEqual(first, (48.86, 2.35, True, "osm"))
        for _ in range(25):
            self.assertEqual(threedmr.model_position(99, "one"), first)
        self.assertEqual(threedmr.model_position(99, "one", offline=True), first)
        self.info.assert_called_once()
        self.polygon.assert_called_once()

        self.polygon.return_value = (48.861, 2.35)
        self.assertEqual(threedmr.model_position(99, "two"), (48.861, 2.35, True, "osm"))
        self.assertEqual(self.info.call_count, 2)

    def test_failed_lookup_and_manual_control_keep_their_precedence(self):
        self.polygon.side_effect = [None, (48.86, 2.35)]
        self.assertEqual(threedmr.model_position(99, "one", offline=True), (48.85, 2.35, False, "api"))
        tagged = threedmr.model_position(99, "one")
        self.assertEqual(tagged, (48.86, 2.35, True, "osm"))
        with mock.patch.object(threedmr, "position_override", return_value=(49., 2.5, None)):
            self.assertEqual(threedmr.model_position(99, "one"), (49., 2.5, True, "override"))
        with mock.patch.dict(os.environ, {threedmr.NO_REPOSITION_ENV: "1"}):
            self.polygon.side_effect = None
            self.polygon.return_value = None
            self.assertEqual(threedmr.model_position(99, "one"), (48.85, 2.35, False, "api"))
        self.assertEqual(threedmr.model_position(99, "one"), tagged)

    def test_cache_expires_and_evicts_least_recently_used(self):
        with (mock.patch.object(threedmr.time, "monotonic", return_value=20.) as clock,
              mock.patch.object(threedmr, "POSITION_MEMO_SIZE", 2)):
            threedmr.model_position(99, "one")
            threedmr.model_position(99, "two")
            threedmr.model_position(99, "one")
            threedmr.model_position(99, "three")
            self.assertEqual(self.info.call_count, 3)
            self.assertNotIn(("two", 99), threedmr._position_memo)
            clock.return_value += threedmr.POSITION_MEMO_TTL_S
            threedmr.model_position(99, "one")
            self.assertEqual(self.info.call_count, 4)
