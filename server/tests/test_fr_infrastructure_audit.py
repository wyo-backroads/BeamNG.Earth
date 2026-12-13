"""The infrastructure audit must preserve missing coverage, geometry ownership and source provenance."""
from contextlib import redirect_stderr
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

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
        delivery = Mock()
        delivery.check.return_value = rows
        metrics = dict(tile='fixture', counts={'inferred_median': 0}, milliseconds=dict(total=0, audit=0, cpu=0))
        with patch.object(audit, 'build_site'), patch.object(audit, 'tile_rows',
                return_value=(delivery, metrics)) as called, redirect_stderr(io.StringIO()):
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


class InfrastructureReplayTest(unittest.TestCase):
    def test_tester_packages_the_replay_and_inspector_together(self):
        from test_package_stamps import load
        contents = load().collect()
        for path in ('tools/audit_fr_decisions.py', 'tools/audit_fr_infrastructure.py',
                     'tools/fr_corridor_checks.py', 'docs/FRANCE_MOTORWAY_AUDIT.md'):
            self.assertEqual(contents.count(path), 1, path)

    def test_cli_checks_final_barriers_and_paint_on_two_generated_carriageways(self):
        from contextlib import redirect_stdout
        import os
        from types import SimpleNamespace

        import numpy as np

        import franceroads
        import geotiles
        import mapgeom
        import roads
        from test_roads import flat

        tile = geotiles.GeoBox(*geotiles.tile_of(45.09877, 1.51877))
        frame = tile.frame
        layers = []
        for side in (1, -1):
            lat, lon, _ = frame.enu_to_geodetic(np.array([7., 7.])*side, np.array([-150., 150.])*side, 0.)
            layers.append((mapgeom.LINE, [[np.c_[lon, lat]]]))
        data = mapgeom.build('roads', np.array(['north', 'south']), layers)
        data.attrs.update({k: np.array([v, v]) for k, v in {
            'class': 'motorway', 'subtype': 'road', 'osm_width': 12., 'osm_lanes': 2,
            'osm_sidewalk': 'no', 'osm_maxspeed': 130., 'osm_ref': 'A20'}.items()})
        data.rules['oneway'] = mapgeom.rule_table([(i, 1., (0., 1.)) for i in (0, 1)], 'float')
        key = next(iter(roads.cells_of_tile(frame, tile, None)))

        def site(*args):
            def cell(k):
                return data if k == key else None
            return (cell, lambda k: None, flat, .01, roads.ChainStore(roads.BridgeProfiles, cell, flat),
                    roads.ChainStore(roads.TunnelProfiles, cell, flat))

        md = SimpleNamespace(release='test', fetcher=None, close=lambda: None,
                             cell=lambda *a, **kw: SimpleNamespace(layers={}))
        self.enterContext(patch.dict(os.environ))
        border = SimpleNamespace(codes=[None, 'FR'], codes_at=lambda pts: ['FR']*len(pts), at=lambda *args: 'FR')
        self.enterContext(patch('countrybounds.bundled', return_value=border))
        self.enterContext(patch('mapdata.MapData', return_value=md))
        self.enterContext(patch.object(audit, 'build_site', side_effect=site))
        self.enterContext(patch.object(franceroads, 'ON', True))
        self.enterContext(patch('euguardrails.enabled', return_value=True))
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            report, geo = Path(tmp)/'roads.json', Path(tmp)/'roads.geojson'
            args = ['--at', '45.09877', '1.51877', '--radius', '1', '--cache', tmp,
                    '--out', str(report), '--geojson', str(geo)]
            audit.main(args)
            doc = json.loads(report.read_text(encoding='utf8'))
            self.assertFalse(doc['failures'])
            self.assertGreater(doc['counts']['inferred_median'], 30)
            self.assertGreater(doc['counts']['marking_chunks'], 0)
            self.assertGreater(doc['summary']['A']['protected_m'], 300)
            self.assertTrue(any(r['marking'] == 'present' and r['mesh'] for r in doc['intervals']))
            self.assertEqual(len(json.loads(geo.read_text(encoding='utf8'))['features']), len(doc['intervals']))
            # Simulate lost delivery after planning. The audit must report the actual gap.
            with patch('frmedians.localize', return_value=[]):
                audit.main(args)
            missing = json.loads(report.read_text(encoding='utf8'))
            self.assertEqual(missing['summary']['A']['protected_m'], 0.)
            self.assertGreater(missing['summary']['A']['unresolved_m'], 300)

    def test_adjacent_owner_protects_a_carriageway_on_the_other_side_of_a_tile_seam(self):
        import numpy as np

        import franceroads
        import geotiles
        import medians
        from test_medians import pair

        gx, gy = geotiles.tile_of(45.09877, 1.51877)
        west, east = geotiles.GeoBox(gx, gy), geotiles.GeoBox(gx+1, gy)
        self.enterContext(patch.object(franceroads, 'ON', True))

        def delivery(tile, offset):
            roads = [(fid, sp._replace(france=True), line+[offset, 0, 0], lon)
                     for fid, sp, line, lon in pair(2., lanes=2)]
            median = medians.tile_rows(tile.frame, roads, tile.box, lambda lat, lon: np.zeros_like(lat),
                                       country='FR', french_ground=lambda p: np.zeros(len(p)))
            return audit.Delivery(tile, roads, [], ([], [], median), [], [], [], [])

        # Centre the median 2 m east of the seam and one of the paired carriageways west of it.
        left, right = delivery(west, west.box[2]+2.), delivery(east, east.box[0]+2.)
        self.assertFalse(left.barriers[2])
        self.assertTrue(right.barriers[2])
        owned = len(right.barriers[2])
        self.assertEqual(audit.totals(left.check([], []))['protected_m'], 0.)
        covered = audit.totals(left.check([right], []))
        self.assertGreater(covered['protected_m'], 170)
        self.assertNotIn('duplicate', covered['issues'])
        self.assertEqual(len(right.barriers[2]), owned)
        self.assertFalse(left.barriers[2])

    def test_optional_route_membership_must_cover_the_section(self):
        from types import SimpleNamespace
        import geotiles
        tile = geotiles.GeoBox(*geotiles.tile_of(45.09877, 1.51877))
        layer = SimpleNamespace(ids=['a'], attrs={'routes_txt': ['FR|A 20|0|0.5']})
        md = SimpleNamespace(cell=lambda *a, **kw: SimpleNamespace(layers={'road_routes': layer}))
        rows = [dict(fid='a', ref=None), dict(fid='a~lanes0-500000000', ref=None),
                dict(fid='a~lanes0-300000000', ref=['A 89'])]
        audit.enrich_refs(md, tile, rows)
        self.assertIsNone(rows[0]['ref'])
        self.assertEqual(rows[1]['ref'], ['A 20'])
        self.assertEqual(rows[1]['ref_source'], 'road_routes')
        self.assertEqual(rows[2]['ref'], ['A 89'])
