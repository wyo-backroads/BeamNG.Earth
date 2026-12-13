import unittest
from types import SimpleNamespace
from unittest.mock import patch

import highwaysigns
import revisit


class PartialSignStream(unittest.TestCase):
    def test_worker_does_not_keep_empty_signs_after_failure(self):
        md = SimpleNamespace(highway_signs=SimpleNamespace(warned=-1e9))
        with patch.object(highwaysigns, 'tile_objects', side_effect=ValueError('missing input')):
            with revisit.scope() as state, self.assertLogs('earthd', level='WARNING'):
                self.assertEqual(highwaysigns.build_tile(md, None, 0, 0, None, french=True), (None, None))
            self.assertFalse(state.kept_until()[0])

    def test_memory_errors_reach_existing_retry_path(self):
        md = SimpleNamespace(highway_signs=SimpleNamespace(warned=-1e9))
        with patch.object(highwaysigns, 'tile_objects', side_effect=MemoryError):
            with self.assertRaises(MemoryError):
                highwaysigns.build_tile(md, None, 0, 0, None, french=True)
        with self.assertRaises(MemoryError):
            highwaysigns._optional_french('boards', lambda: (_ for _ in ()).throw(MemoryError()), [])
