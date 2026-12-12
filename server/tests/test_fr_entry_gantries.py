"""Lane destinations and safe placement for signed motorway entry forks."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cdae
import exitsigns
import frentrygantries
import frhighwaysigns
import frroadmesh
import geodesy
import highwaysigns
import railtags
import revisit
import roads
import signroads
import signstream
from test_roadlanes import highway
from test_roads import rules


FRAME = geodesy.EnuFrame(44.1365, 3.0245)
BOX = (-160., -160., 160., 160.)
MILLAU = 476392354


def flat(lat, lon):
    return np.zeros_like(lat)


def millau():
    return next(r['entry'] for r in frentrygantries.catalogue()[1].query(3.02, 44.13, 3.03, 44.14)
                if r['entry']['way'] == MILLAU)


def context(lanes=2, way=MILLAU, link=True):
    path = exitsigns._xy(FRAME, millau()['approach'])
    spec = signroads.Spec(7.9, 'motorway', True, 1, link, lanes=lanes, drive_width=7.9)
    rows = signroads.Pavements([(f'osm:w{way}:road', spec, np.c_[path, np.zeros(len(path))], 7.9)])
    return SimpleNamespace(pavements=lambda *args: rows)


def merged_link(lanes=None, offset=0., upstream='754390777'):
    start, fork = np.asarray(millau()['approach'])
    f = highway([[(0., 0.), (300., 0.), (345., 0.)]], link=True)
    f.lonlat[:] = [start + 5.*(start-fork), start, fork]
    f.lonlat[:, 0] += offset
    f.attrs['src_record'] = np.array([f'w{upstream}@5'])
    f.attrs['osm_lanes'] = np.array([1])
    f.rules['src_ways'] = rules([(0, f'w{upstream}@5', 0., 5./6.), (0, f'w{MILLAU}@3', 5./6., 1.)])
    if lanes:
        parts = f.attrs[railtags.LANE_PARTS] = np.empty(1, object)
        parts[0] = [(0., 5./6., upstream, {'lanes': '1'}), (5./6., 1., str(MILLAU), {'lanes': lanes})]
    return f


class EntryGantriesTest(unittest.TestCase):
    def test_millau_photo_assigns_one_panel_to_each_signed_lane(self):
        placed = frentrygantries.placements(FRAME, context(), BOX, flat)
        sign, = placed
        self.assertEqual(sign['id'], -MILLAU)
        self.assertEqual(sign['fr_support'], 'cantilever')
        self.assertGreaterEqual(sign['bottom']-sign['centre'][2], 6.)
        left, right = sign['panels']
        self.assertLess(left['offset'], right['offset'])
        self.assertEqual(left['fr_plan']['routes'], ['A75'])
        self.assertEqual(right['fr_plan']['routes'], ['A75'])
        through, = left['fr_plan']['panels']
        arrow, branch = right['fr_plan']['panels']
        self.assertEqual(through['names'], ['MONTPELLIER'])
        self.assertTrue(through['toll'])
        self.assertEqual(through['arrow_lanes'], 1)
        self.assertEqual(arrow['entry_arrow'], 1)
        self.assertEqual(branch['names'], ['CLERMONT-Fᵈ', 'CAHORS', 'MENDE', 'RODEZ'])
        self.assertFalse(branch.get('toll', False))
        self.assertEqual(branch['arrow_lanes'], 0)
        points = frhighwaysigns.build([], placed, (0., 0., 0.))[0]
        self.assertTrue(len(points) and np.isfinite(points).all())

    def test_one_owner_and_existing_guide_takes_precedence(self):
        context_ = context()
        sign, = frentrygantries.placements(FRAME, context_, BOX, flat)
        x, _, _ = sign['centre']
        self.assertEqual(frentrygantries.placements(FRAME, context_, (-160., -160., x, 160.), flat), [])
        self.assertEqual(frentrygantries.placements(FRAME, context_, (x, -160., 160., 160.), flat), [sign])
        self.assertEqual(frentrygantries.placements(FRAME, context_, BOX, flat, existing=[sign]), [])

    def test_missing_way_wrong_lane_count_and_mainline_do_not_spawn(self):
        for candidate in (context(way=1), context(lanes=1), context(link=False)):
            self.assertEqual(frentrygantries.placements(FRAME, candidate, BOX, flat), [])
        self.assertEqual(frentrygantries.placements(FRAME, context(), BOX, flat, left_hand=True), [])

    def test_exact_directed_source_alias_can_identify_an_already_rendered_two_lane_link(self):
        source = context(way=114)
        fid, spec, path, width = source.pavements()[0]
        alias = spec._replace(way_ids=frozenset({MILLAU}))
        source.pavements = lambda *args: signroads.Pavements([(fid, alias, path, width)])
        sign, = frentrygantries.placements(FRAME, source, BOX, flat)
        self.assertEqual(sign['id'], -MILLAU)
        narrow = alias._replace(lanes=1)
        source.pavements = lambda *args: signroads.Pavements([(fid, narrow, path, width)])
        self.assertEqual(frentrygantries.placements(FRAME, source, BOX, flat), [])

    @patch('franceroads.ON', True)
    @patch('franceroads.french_feature', return_value=True)
    @patch('euguardrails.enabled', return_value=True)
    def test_merged_link_has_one_rendered_gantry_only_on_signed_widening(self, *_):
        f = merged_link()
        original = f.lonlat.copy()
        before = roads.road_specs(f)[0]
        ctx = signroads.Context(lambda _: f)
        seen = []
        sign, = frentrygantries.placements(FRAME, ctx, BOX, flat, diagnostics=seen)
        self.assertEqual(seen[-1]['reason'], 'placed')
        self.assertEqual(seen[-1]['lanes'], 2)
        self.assertEqual(seen[-1]['road_lanes'], 1)
        self.assertEqual(seen[-1]['way'], MILLAU)
        self.assertLessEqual(seen[-1]['offset_m'], 4.)
        self.assertEqual(sign['fr_support'], 'cantilever')
        self.assertGreaterEqual(sign['bottom'] - sign['centre'][2], 6.)
        mesh = frroadmesh.build_highways([], [sign], (0., -256., 0.))
        positions, triangles, _, _, _ = mesh
        self.assertGreater(len(triangles), 100)
        self.assertTrue(np.isfinite(positions[triangles]).all())
        with tempfile.TemporaryDirectory() as folder:
            _, n = signstream.write_tile(folder, '/temp', 3, 0, -1, [mesh])
            self.assertEqual(n, 1)
            manifest = json.loads((Path(folder) / 'signs_3_0_-1.json').read_text())
            shape = cdae.read(Path(folder) / Path(manifest['exits']['shape']).name)
            self.assertGreater(shape['meshes'][0]['indices'][0], 300)
        self.assertEqual(roads.road_specs(f)[0], before)
        self.assertNotIn(railtags.LANE_PARTS, f.attrs)
        # The upstream part and unrelated procedures still see one lane.
        pavements = ctx.pavements(FRAME, millau()['approach'])
        upstream = exitsigns._nearest(pavements[0][2][0, :2], pavements)
        self.assertEqual(frentrygantries._lane_count(upstream, MILLAU), 1)
        self.assertIsNone(frentrygantries.signed_approach(f, 0, before, np.array([8.3, 5.6])))
        np.testing.assert_array_equal(f.lonlat, original)
        self.assertEqual([row[3]['lanes'] for row in frentrygantries.entry_lane_parts(f)[0]], ['1', '2'])

    def test_merged_link_needs_matching_geometry_counts_and_upstream(self):
        for f in (merged_link('1'), merged_link('3'), merged_link(offset=.0001), merged_link(upstream='34')):
            self.assertEqual(frentrygantries.entry_lane_parts(f), {})

    def test_short_approach_and_reversed_source_report_why_they_do_not_fit(self):
        seen = []
        candidate = context()
        fid, spec, line, width = candidate.pavements()[0]
        candidate.pavements()[0] = (fid, spec._replace(dir=-1), line, width)
        self.assertFalse(frentrygantries.placements(FRAME, candidate, BOX, flat, diagnostics=seen))
        self.assertIn('direction', [event['reason'] for event in seen])
        start, fork = np.array(millau()['approach'])
        short = dict(millau(), approach=[(fork + .25 * (start-fork)).tolist(), fork.tolist()])
        index = SimpleNamespace(query=lambda *_: [{'entry': short}])
        with patch.object(frentrygantries, 'catalogue', return_value=('example', index)):
            self.assertFalse(frentrygantries.placements(FRAME, candidate, BOX, flat, diagnostics=seen))
        self.assertEqual(seen[-1]['reason'], 'short_approach')
        self.assertLess(seen[-1]['approach_m'], seen[-1]['minimum_m'])

    def test_cache_includes_layout_and_catalogue_only_for_eu_signs(self):
        self.assertIn('BNE_FR_ENTRY_DEBUG', revisit.NOT_SWITCHES)
        provider = SimpleNamespace(version=lambda: 'fixture')
        source = SimpleNamespace(tags=provider, shields=provider, boards=None)
        with patch('euguardrails.enabled', return_value=True):
            current = highwaysigns.Source.version(source)
            self.assertIn(frentrygantries.version(), current)
            with patch.object(frentrygantries, 'LAYOUT_VERSION', 'legacy'):
                self.assertNotEqual(current, highwaysigns.Source.version(source))
        with patch('euguardrails.enabled', return_value=False):
            self.assertNotIn(frentrygantries.version(), highwaysigns.Source.version(source))

    def test_diagnostics_explain_rejections_without_weakening_source_checks(self):
        displaced = context()
        displaced.pavements()[0][2][:, 0] += 12.
        for candidate, why in ((context(way=1), 'source'), (context(lanes=1), 'lanes'),
                               (context(link=False), 'classification'), (displaced, 'tolerance')):
            seen = []
            result = frentrygantries.placements(FRAME, candidate, BOX, flat, diagnostics=seen)
            self.assertFalse(result)
            self.assertIn(why, {r['reason'] for r in seen})
        recorded = []
        one, = frentrygantries.placements(FRAME, context(), BOX, flat)
        for params, why in (({'existing': [one]}, 'duplicate'),
                            ({'chunks': [{'deck': True, 'n': [[-90., 0., 9.], [90., 0., 9.]], 'w': 180.}]},
                             'clearance')):
            self.assertFalse(frentrygantries.placements(FRAME, context(), BOX, flat,
                                                        diagnostics=recorded, **params))
            self.assertEqual(recorded[-1]['reason'], why)
        other_box = (-160., -160., one['centre'][0], 160.)
        self.assertFalse(frentrygantries.placements(FRAME, context(), other_box, flat, diagnostics=recorded))
        self.assertEqual(recorded[-1]['reason'], 'tile_owner')
        # Neighbours can see the assembly in their planning halo but cannot emit it.
        halo = frentrygantries.placements(FRAME, context(), BOX, flat, diagnostics=recorded, owner_box=other_box)
        self.assertEqual(halo, [one])
        self.assertEqual(recorded[-1]['reason'], 'tile_owner')


if __name__ == '__main__':
    unittest.main()
