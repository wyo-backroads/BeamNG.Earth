"""Sign coverage must follow generated, directed assemblies, not nearby sign records."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
import audit_fr_decisions as audit
import exitsigns
import frdecisiondata
import frhighwaysigns
import frroadmesh
import geodesy
import signroads
import signstream
from test_fr_entry_gantries import FRAME, BOX, context, flat, MILLAU
import frentrygantries


def row_a75():
    return next(row for row in frdecisiondata.query((3.02, 44.13, 3.03, 44.14)) if row['way'] == MILLAU)


class AuditTest(unittest.TestCase):
    def test_pavement_requires_live_parent_at_same_station(self):
        from types import SimpleNamespace
        sign = {'fr_pavement': 'road'}
        q = np.array([0., 0.])
        parent = ('road', SimpleNamespace(deck=False), [[-1., 0.], [1., 0.]], 7.)
        piece = ('road~lanes0-250000000', *parent[1:])
        match = (0., piece[0], exitsigns._nearest(q, [piece]))
        self.assertTrue(audit.same_pavement(sign, match, [parent], q))
        self.assertFalse(audit.same_pavement(sign, match, [parent], q + 1.))
        self.assertFalse(audit.same_pavement({'fr_pavement': 'road~lanes3-5'}, match, [parent], q))
        raised = ('road', SimpleNamespace(deck=True), *parent[2:])
        self.assertFalse(audit.same_pavement(sign, match, [raised], q))


    def test_catalogue_reports_both_sites_without_claiming_real_signs(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            out, geo = Path(folder)/'forks.json', Path(folder)/'map.geojson'
            audit.main(['--way', '364818030', '--way', str(MILLAU), '--out', str(out), '--geojson', str(geo)])
            data = json.loads(out.read_text(encoding='utf8'))
            self.assertEqual(data['counts'], {'unchecked': 2})
            self.assertEqual([r['way'] for r in data['decisions']], [364818030, MILLAU])
            layer = json.loads(geo.read_text(encoding='utf8'))
            self.assertEqual(len(layer['features']), 4)
            audit.main(['--bbox', '1.489', '45.188', '1.491', '45.189', '--route', 'A 20', '--out', str(out)])
            selected = json.loads(out.read_text(encoding='utf8'))['decisions']
            self.assertEqual([d['way'] for d in selected], [364818030])

    def test_seam_coverage_includes_both_owners(self):
        cells = audit.approach_tiles(np.array([[252., 0.], [252., 590.]]), 256.)
        self.assertEqual(set(cells), {(x, y) for x in (0, 1) for y in (-1, 0, 1, 2)})

    def test_coverage_flags_distinguish_late_repeat_missing_and_incomplete(self):
        sign = dict(delivered=True, lead_m=27., stage='final', covers=[0, 1], issues=[])
        early = dict(sign, lead_m=250., stage='advance')
        def summary(*signs):
            return audit.classify(signs, True, 90., ())
        self.assertEqual(summary(sign), ('review', ['late']))
        self.assertEqual(summary(sign, early), ('signed', []))
        self.assertIn('duplicate', summary(sign, early, dict(early, lead_m=252.))[1])
        self.assertIn('partial_coverage', summary(dict(early, covers=[1]))[1])
        self.assertEqual(summary(), ('unsigned', []))
        self.assertEqual(audit.classify([], False, 90., ())[0], 'missing_source')
        self.assertEqual(audit.classify([], True, 90., ['missing road cell'])[0], 'incomplete_replay')

    def test_duplicate_owners_and_different_ids_for_the_same_guidance(self):
        # The distant station for a D42 and the nearby deck station both
        # owned the same advance at La Chanourdie despite different tiles.
        diagram = dict(id=-1000056391596, tile=[-2, 0], lead_m=500., stage='advance',
                       delivered=True, covers=[0, 1], issues=[])
        deck = dict(diagram, tile=[-1, 0], lead_m=113.)
        def issues(second):
            return audit.classify([diagram, second], True, 90., ())[1]
        self.assertIn('duplicate', issues(deck))
        self.assertIn('duplicate', issues(dict(deck, id=9, lead_m=490.)))
        self.assertNotIn('duplicate', issues(dict(deck, id=9, stage='final', lead_m=35.)))
        self.assertNotIn('duplicate', issues(dict(deck, id=9, lead_m=200.)))

    def test_actual_arrow_lane_routes_contradictions_and_clearance(self):
        row = row_a75()
        path = exitsigns._xy(FRAME, row['approach'])
        rows = context().pavements()
        raw, = frentrygantries.placements(FRAME, context(), BOX, flat)
        sign = frhighwaysigns.finalize(raw)
        def inspect(**changes):
            return audit.inspect(FRAME, row, path, dict(sign, **changes), rows, ())
        result = inspect()
        self.assertEqual(result['issues'], [])
        self.assertEqual(result['covers'], [0, 1])
        self.assertEqual(result['lead_m'], 27.)
        self.assertEqual(result['faces'][1]['turn'], 1)
        self.assertEqual(result['lanes'], 2)
        self.assertIn('low_sign', inspect(bottom=sign['centre'][2]+3.)['issues'])
        self.assertIn('support_clearance', inspect(poles=(-5., 0.))['issues'])
        self.assertIn('wrong_facing', inspect(travel=-np.array(sign['travel']))['issues'])
        self.assertIsNone(inspect(id=1, fr_pavement='parallel-road'))
        faces = result['faces']
        faces[0].update(routes=['A20'], names=['RODEZ'], down=[2.0, 2.5])
        problems, _ = audit.check_faces(row, faces, 2, 7., True)
        self.assertTrue({'route_mismatch', 'lane_arrow_count', 'contradictory_direction',
                         'arrow_over_wrong_branch'} <= set(problems))

    def test_only_geometry_in_written_tile_counts(self):
        from types import SimpleNamespace
        row = row_a75()
        path = exitsigns._xy(FRAME, row['approach'])
        site = context()
        md = SimpleNamespace(highway_signs=SimpleNamespace(context=lambda *args: site))

        def replay(md, frame, aid, tx, ty, elev, folder, vfs, **kwargs):
            assembly = frentrygantries.placements(frame, site, BOX, elev)
            shape = frroadmesh.build_highways([], assembly, (0., -256., 0.))
            return signstream.write_tile(folder, vfs, aid, tx, ty, (shape if draw else None,))

        with patch.object(signstream, 'build_tile', replay):
            for draw in (True, False):
                with tempfile.TemporaryDirectory() as directory:
                    signs, attempts = audit.tile(md, FRAME, row, path, 0, -1, flat, None, directory)
                    self.assertEqual(attempts[0]['reason'], 'placed')
                    self.assertEqual(signs[0]['delivered'], draw)
                    self.assertEqual('missing_mesh' in signs[0]['issues'], not draw)


if __name__ == '__main__':
    unittest.main()
