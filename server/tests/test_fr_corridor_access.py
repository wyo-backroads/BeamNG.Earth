"""A regional boundary cannot drop a restriction, rename a way, or split one route into two."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
import check_fr_corridor_access as access  # noqa: E402


def network(folder, ways, refs, restricted=False, stamp='2026-01-01'):
    folder.mkdir()
    points = {1: (40000000, 470000000), 2: (40002000, 470000000),
              3: (40004000, 470000000), 4: (40002000, 470002000)}
    nodes = [n for _, start, end in ways for n in (start, end)]
    n = len(ways)
    np.savez(folder / 'roads.npz', nodes=np.array(nodes, 'u8'), xy=np.array([points[x] for x in nodes], 'i4'),
             offsets=np.arange(0, len(nodes) + 1, 2, dtype='u4'), wayids=np.array([w for w, *_ in ways], 'u8'),
             kinds=np.full(n, 2, 'u1'), dirs=np.ones(n, 'i1'), flags=np.zeros(n, 'u1'), refs=np.arange(n))
    restriction = [9, {'restriction': 'no_right_turn'}, [['w', 10, 'from'], ['n', 2, 'via'], ['w', 12, 'to']]]
    notes = dict(timestamp=stamp, tags={}, relation_nodes={}, restrictions=[restriction] if restricted else [],
                 relations=[], mapped_nodes=[], targets=[['town', 'Test', *points[3], 99]], barriers=[],
                 junction_points=[], refs=refs)
    (folder / 'notes.json').write_text(json.dumps(notes), encoding='utf-8')
    return folder


class AccessTest(unittest.TestCase):
    def test_join_turn_and_goal_at_seam(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = network(root / 'a', [(10, 1, 2), (11, 2, 3)], ['N1', 'D2'])
            b = network(root / 'b', [(11, 2, 3), (12, 2, 4)], ['D2', 'D3'], restricted=True)
            access.prepare([b, a], root / 'out', (3, 46, 5, 48))
            with np.load(root / 'out/roads.npz') as data:
                notes = json.loads((root / 'out/notes.json').read_text(encoding='utf-8'))
                self.assertEqual([notes['refs'][r] for r in data['refs']], ['N1', 'D2', 'D3'])
                graph = access.Graph(data, notes, include_highways=True)
            row = access.compare(graph, 2, 10, 99)
            self.assertEqual(row['access_node'], 3)
            self.assertEqual([b['status'] for b in row['branches']], ['path', 'restricted'])
            self.assertEqual(row['branches'][0]['ways'], [11])
            with self.assertRaises(ValueError):
                access.compare(graph, 2, 11, 99)

    def test_directed_itinerary_can_follow_a_longer_signed_branch(self):
        with TemporaryDirectory() as tmp:
            folder = network(Path(tmp) / 'a', [(10, 1, 2), (11, 2, 3), (12, 2, 4), (13, 4, 3)],
                             ['N1', 'D2', 'D3', 'D3'])
            with np.load(folder / 'roads.npz') as data:
                notes = json.loads((folder / 'notes.json').read_text(encoding='utf-8'))
                graph = access.Graph(data, notes, include_highways=True)
            # Exactly the selected route. The direct 11 must never replace it.
            route = access.follow(graph, [99, 2, 10, 12, 4, 12, 13])
            self.assertEqual(route['branches'][0]['ways'], [12, 13])
            for steps in ([4, 11, 13], [4, 12, 11], [4, 12, 13, 2, 10, 12]):
                bad = access.follow(graph, [99, 2, 10, 12, *steps])
                self.assertEqual(bad['branches'][0]['status'], 'no_path_in_search')

    def test_reject_conflicting_boundary_records(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = network(root / 'a', [(10, 1, 2)], ['N1'])
            b = network(root / 'b', [(10, 2, 3)], ['N1'])
            with self.assertRaisesRegex(ValueError, 'duplicate way'):
                access.prepare([a, b], root / 'out', (3, 46, 5, 48))

    def test_reject_mixed_replication_hours(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = network(root / 'a', [(10, 1, 2)], ['N1'], stamp='2026-01-01T01:00Z')
            b = network(root / 'b', [(11, 2, 3)], ['N2'], stamp='2026-01-01T02:00Z')
            with self.assertRaisesRegex(ValueError, 'replication'):
                access.prepare([a, b], root / 'out', (3, 46, 5, 48))

    def test_ring_requires_directed_entry_and_exit(self):
        graph = SimpleNamespace(way=lambda e: 123, flag=[access.ROUNDABOUT, access.ROUNDABOUT, 0],
                                src=[0, 1, 2], edgeway=[0, 1, 2], xy=np.array([[0, 0], [1, 0], [2, 0]]),
                                leave=np.array([[1, 0], [2, 0], [3, 0]]))
        panel = dict(way=123, out=[3, 0], ring=[1, 0], exit=[2, 0])
        wrong = [dict(panel, exit=[1, 0]), dict(panel, ring=[2, 0]), dict(way=123, out=[3, 0])]
        plan = dict(junction='roundabout', panels=[panel, *wrong])
        self.assertEqual(access._panel_for(graph, plan, [0, 1, 2], 0), [panel])
        self.assertFalse(access._panel_for(graph, plan, [0, 1], 0))
        self.assertFalse(access._panel_for(graph, plan, [2], 0))
