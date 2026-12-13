"""Directed branch legends and the assemblies that reach the French sign mesh."""
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
import audit_fr_decisions as audit
import exitsigns
import frdecisiondata
import frdecisions
import frhighwaysigns
import frinterchange
import frmotorway_layout
import frroadmesh
import geodesy
import signroads


BOX = (-900., -900., 900., 900.)


def flat(lat, lon):
    return np.zeros_like(lat)


def fixture(way, bbox, cls, lanes, width):
    row = next(r for r in frdecisiondata.query(bbox) if r['way'] == way)
    lon, lat = row['approach'][-1]
    frame = geodesy.EnuFrame(lat, lon)
    link = row['spans'][-1]['link']
    line = exitsigns._xy(frame, row['approach'])
    spec = signroads.Spec(width, cls, True, 1, link, lanes=lanes, drive_width=width-.3,
                          way_ids=frozenset([way]))
    paved = signroads.Pavements([(f'osm:w{way}:test', spec, np.c_[line, np.zeros(len(line))], width)])
    return row, frame, paved


class ForkTest(unittest.TestCase):
    def test_two_arms_one_lane_gantry_and_one_owner(self):
        row, frame, paved = fixture(22958924, (1.85, 47.949, 1.853, 47.951), 'trunk', 2, 9.6)
        objects = {}
        for b, side in zip(row['branches'], (-1, 1)):
            label = dict(routes=[b['route']], names=b['names'][:3], ref='')
            extra = dict(label=label, side=side, ramp_id=b['way'], main_ids=[row['way']],
                         main_tags=dict(highway='trunk', lanes='2'), approach=row['approach'])
            objects[-b['way']] = dict(id=-b['way'], exit=extra)
        contexts = dict.fromkeys(objects, paved)
        replaced = set()
        signs = frmotorway_layout.add_overheads(frame, [], objects, contexts, BOX, flat, (), replaced)
        self.assertEqual(len(signs), 1)
        sign, = signs
        self.assertEqual(sign['fr_decision'], row['id'])
        self.assertEqual(replaced, {(i, 'decision', '') for i in objects})
        self.assertGreaterEqual(sign['bottom']-sign['centre'][2], 6.)
        with patch.object(frhighwaysigns, 'arrow', wraps=frhighwaysigns.arrow) as draw:
            mesh = frroadmesh.build_highways([], signs, (0., 0., 0.))
        self.assertTrue(np.isfinite(mesh[0]).all())
        self.assertEqual(draw.call_count, 2)
        faces = audit.panels(frhighwaysigns.finalize(sign))
        self.assertEqual(audit.check_faces(row, faces, 2, 9.3, True), ([], [0, 1]))
        self.assertLess(faces[0]['down'][0], 0.)
        self.assertGreater(faces[1]['down'][0], 0.)
        self.assertIn('BORDEAUX', faces[0]['names'])
        self.assertIn('PARIS', faces[1]['names'])
        # A different outgoing way at a nearby split cannot inherit these lanes.
        objects[-row['branches'][0]['way']]['exit']['ramp_id'] = 99
        other = frmotorway_layout.add_overheads(frame, [], objects, contexts, BOX, flat, (), set())
        self.assertFalse(any(s.get('fr_decision') for s in other))

    @patch('euguardrails.country_at', return_value='FR')
    def test_shared_stem_without_feeder_evidence_keeps_one_diagram_plus_a_final(self, _):
        row, frame, paved = fixture(1547245587, (.314, 49.319, .315, 49.320), 'motorway', 1, 8.3)
        # Isolate the common stem when no feeder approach is available.
        ctx = SimpleNamespace(pavements=lambda *args: paved)
        with patch.object(frdecisions, 'query', return_value=[dict(row, feeders=[])]):
            signs = [s for box in ((-200., -200., -65., 200.), (-65., -200., 200., 200.))
                     for s in frdecisions.placements(frame, ctx, box, flat)]
        self.assertEqual(len(signs), 2)
        d42, = [s for s in signs if s['fr_stage'] == 'advance']
        final, = [s for s in signs if s['fr_stage'] == 'final']
        self.assertEqual(final['interchange'], 'D31')
        self.assertGreaterEqual(d42['fr_station_m'] - final['fr_station_m'], 36.)
        self.assertEqual(d42['interchange'], 'D42')
        self.assertGreaterEqual(d42['fr_station_m'], 75.)
        self.assertLessEqual(d42['fr_station_m'], 91.)
        with patch.object(frinterchange, '_direction_arrow', wraps=frinterchange._direction_arrow) as draw:
            mesh = frinterchange.mesh([d42], (0., 0., 0.))
        self.assertTrue(np.isfinite(mesh[0]).all())
        self.assertEqual(draw.call_count, 2)
        straight, turn = audit.panels(d42)
        self.assertIn('PARIS', straight['names'])
        self.assertIn('LE HAVRE', turn['names'])
        self.assertEqual((straight['turn'], turn['turn']), (0, 1))

    @patch('euguardrails.country_at', return_value='FR')
    def test_service_notice_cannot_own_route_guidance(self, _):
        row, frame, paved = fixture(254822465, (.307, 49.315, .309, 49.316), 'motorway', 3, 13.)
        ctx = SimpleNamespace(pavements=lambda *args: paved)
        with patch.object(frdecisions, 'query', return_value=[row]):
            planned = frdecisions.placements(frame, ctx, BOX, flat)
            self.assertCountEqual([s['fr_stage'] for s in planned], ['advance', 'final'])
            board, = [s for s in planned if s['fr_stage'] == 'advance']
            service = dict(board, id=-row['branches'][1]['way'], service='Aire',
                           fr_decision=None, interchange=None)
            for key in ('centre', 'road_point'):
                service[key] = np.array(board[key])
                service[key][:2] -= 30.*np.array(board['travel'])
            result = frdecisions.placements(frame, ctx, BOX, flat, existing=[service])
        self.assertCountEqual([s['fr_stage'] for s in result], ['advance', 'final'])
        moved, = [s for s in result if s['fr_stage'] == 'advance']
        self.assertLess(moved['fr_station_m'], board['fr_station_m'])
        self.assertEqual(moved['through'][0], ['A13'])

    def test_individually_signed_stacked_advance_shows_both_turns(self):
        for side in (-1, 1):
            sign = dict(kind='advance', label=dict(names=['Caen'], routes=['A13']), distance='500 m',
                        side=side, french_shoulder=True, fr_advance_partners=[
                            dict(label=dict(names=['Le Havre'], routes=['A29']), distance='500 m', side=-side)])
            faces = audit.panels(sign)
            self.assertEqual([side, -side], [f['turn'] for f in faces])
            import signmesh
            mesh = signmesh.Mesh((0., 0., 0.))
            mesh.materials = frhighwaysigns.MATERIALS
            mesh.transform((0., 0., 0.), (1., 0.))
            with patch.object(frhighwaysigns, 'arrow', wraps=frhighwaysigns.arrow) as draw:
                for plan, height in frhighwaysigns.roadside_stacks(sign):
                    frhighwaysigns.draw(mesh, plan, bottom=height)
            self.assertEqual([side, -side], [call.args[4] for call in draw.call_args_list])
            self.assertTrue(np.isfinite(mesh.p).all())

    def test_no_safe_station_has_an_audit_reason(self):
        row, frame, paved = fixture(1547245587, (.314, 49.319, .315, 49.320), 'motorway', 1, 8.3)
        a, b = np.array(row['approach'])
        short = dict(row, feeders=[], approach=[(.9*b+.1*a).tolist(), b.tolist()])
        trace = []
        ctx = SimpleNamespace(pavements=lambda *args: paved)
        with patch.object(frdecisions, 'query', return_value=[short]):
            self.assertFalse(frdecisions.placements(frame, ctx, BOX, flat, diagnostics=trace))
        self.assertIn('short_approach', [e['reason'] for e in trace])


if __name__ == '__main__':
    unittest.main()
