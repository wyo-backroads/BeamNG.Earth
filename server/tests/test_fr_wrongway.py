"""No-entry faces and guardrail starts on the lower end of a French exit ramp."""

import os
import unittest
from unittest.mock import patch

import numpy as np

import euguardrails
import frwrongway
import furniture
import signmesh
from test_road_detail_corrections import FRAME, FR, road


BOX = (-120., -90., 160., 70.)


def exit_roads():
    return [
        road('through', [(-90., 0.), (0., 0.), (150., 0.)], 'motorway', 7., True),
        road('off-top', [(0., 0.), (55., -45.)], 'motorway', 4., True, True),
        road('off-end', [(55., -45.), (100., -45.)], 'motorway', 4., True, True),
        road('local', [(100., -85.), (100., -45.), (100., -14.)]),
    ]


class WrongWayTest(unittest.TestCase):
    def test_pair_faces_wrong_way_and_exports_each_side_once(self):
        roads = exit_roads()
        signs = frwrongway.plan(roads, BOX, FR)
        self.assertEqual(len(signs), 2)
        flipped = [(fid, sp._replace(dir=-sp.dir), line[::-1], lon) for fid, sp, line, lon in roads]
        old, new = sorted(signs, key=lambda s: s.id), sorted(frwrongway.plan(flipped, BOX, FR), key=lambda s: s.id)
        self.assertEqual([s.centre for s in old], [s.centre for s in new])
        for sign in signs:
            self.assertEqual(sign.station, 8.)
            self.assertEqual(sign.travel, (-1., 0.))
            self.assertEqual(sign.rails[0].low, 45.-8.-frwrongway.SETBACK_M-frwrongway.MODULE_HALF_M)
            self.assertEqual(sign.rails[0].high, 45.)
            self.assertFalse(sign.rails[0].forward)

        records = []
        for box in ((-120., -90., 160., -45.), (-120., -45., 160., 70.)):
            mesh = signmesh.Mesh()
            (record,) = frwrongway.draw(mesh, frwrongway.plan(roads, box, FR), box)
            self.assertEqual(record['kind'], 'fr_no_entry')
            self.assertEqual(record['into'], [-1., 0.])
            self.assertIn(signmesh.RED, mesh.tm)
            self.assertIn(signmesh.print_ink(signmesh.WHITE), mesh.tm)
            records.append(record['id'])
        self.assertEqual(set(records), {'off-end/B1/-1', 'off-end/B1/1'})

    def test_real_ground_connection_to_local_outlet_required(self):
        roads = exit_roads()
        through, top, end, local = roads
        reversed_ramps = [(fid, sp._replace(dir=-sp.dir), xy, lon) for fid, sp, xy, lon in (top, end)]
        for rows in ([through, *reversed_ramps, local], roads[:-1], [*roads[:-1], (*local[:2], local[2]+[0, 0, 4], local[3])],
                     [*roads[:-1], (*local[:1], through[1], local[2], local[3])], [top, end, local]):
            self.assertEqual(frwrongway.prepare(rows, BOX, FR), [])
        self.assertEqual(frwrongway.prepare(roads, BOX, lambda *p: 'BE'), [])
        with patch('furniture.RoadClearance', side_effect=AssertionError('has no verified off-ramp')):
            self.assertEqual(frwrongway.plan(roads[:-1], BOX, FR), [])

    def test_long_ramp_can_use_loaded_topology_without_changing_elevation(self):
        _, *routes = exit_roads()
        outgoing = road('out', [(0., 0.), (150., 0.)], 'motorway', 7., True)
        incoming = road('in', [(-90., 0.), (0., 0.)], 'motorway', 7., True)
        roads = [(fid, sp, line+[0., 0., 5.], lon) for fid, sp, line, lon in (outgoing, *routes)]
        self.assertEqual(frwrongway.prepare(roads, BOX, FR), [])
        prepared = frwrongway.prepare(roads, BOX, FR, lambda _: [incoming])
        self.assertEqual(len(prepared), 1)
        signs = frwrongway.plan(roads, BOX, FR, prepared=prepared)
        self.assertEqual(len(signs), 2)
        self.assertEqual({sign.centre[2] for sign in signs}, {5.})
        high_incoming = (*incoming[:2], incoming[2]+[0., 0., 10.], incoming[3])
        irrelevant = road('away', [(-90., 60.), (0., 60.)], 'motorway', 7., True)
        self.assertEqual(frwrongway.prepare([*roads, high_incoming], BOX, FR, lambda _: [irrelevant]), [])

        def unexpected_source(_):
            self.fail('source topology queried without a confirmed local outlet')

        self.assertEqual(frwrongway.prepare(roads[:-1], BOX, FR, unexpected_source), [])

    def test_only_generated_rail_start_moves_after_the_accepted_face(self):
        roads = exit_roads()
        ramp = roads[2][2]
        sign = next(s for s in frwrongway.plan(roads, BOX, FR) if s.centre[1] < -45.)
        mapped = [[0, 75., -57., 0., 0., 0., .8, 0., 1., 0., 0., 0., 1., 0., 0., 0., 1.]]
        blocked = frwrongway.plan(roads, BOX, FR, candidate_clear=lambda q: q[1] < -45.)
        self.assertEqual(blocked, [sign])
        self.assertEqual(frwrongway.plan(roads, BOX, FR, candidate_clear=lambda _: False), [])
        self.assertEqual(frwrongway.plan(roads, BOX, FR, decks=[(ramp, 7.)]), [])
        flat = lambda la, lo: np.zeros_like(la)
        with patch.dict(os.environ, {'BNE_EU_ROAD_DETAILS': 'on'}):
            baseline = euguardrails.extend(FRAME, roads, BOX, flat, mapped)
            planned = euguardrails.extend(FRAME, roads, BOX, flat, mapped, gore_plans=blocked)
        self.assertEqual([r for r in planned if r[1:3] == mapped[0][1:3]],
                         [r for r in baseline if r[1:3] == mapped[0][1:3]])
        owned = lambda row, side: 61. < row[1] < 97. and abs(row[2]-(-45.+3.*side)) < .01
        baseline_rails = [r for r in baseline if owned(r, -1)]
        rails = [r for r in planned if owned(r, -1)]
        self.assertGreater(len(baseline_rails), len(rails))
        centres = np.array([r[1:3] for r in rails])
        into_ramp = 45.-furniture._project(ramp, centres)
        self.assertGreaterEqual(min(into_ramp)-1.55, sign.station+frwrongway.SETBACK_M)
        self.assertEqual([r for r in baseline if owned(r, 1)], [r for r in planned if owned(r, 1)])
