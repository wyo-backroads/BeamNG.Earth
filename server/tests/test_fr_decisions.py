"""Directed decision signs must survive pavement matching, ownership and mesh assembly."""
from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import exitsigns
import frdecisiondata
import frdecisions
import frentrygantries
import frhighwaysigns
import frroadmesh
import geodesy
import roads
import signroads
from test_roadlanes import highway


FRAME = geodesy.EnuFrame(45.18713, 1.49132)
WAY = 364818030
UPSTREAM = 162681257
BOX = (-900., -100., 200., 650.)


def flat(lat, lon):
    return np.zeros_like(lat)


class ChanourdieTest(unittest.TestCase):
    def setUp(self):
        self.row = deepcopy(next(r for r in frdecisiondata.query((1.488, 45.187, 1.491, 45.190)) if r['way'] == WAY))
        country = patch('euguardrails.country_at', return_value='FR')
        country.start()
        self.addCleanup(country.stop)
        path = exitsigns._xy(FRAME, self.row['approach'])
        self.line = np.c_[path[-2:], [111.55, 113.11]]
        self.fid = f'osm:w{UPSTREAM}:segment'
        self.sp = signroads.Spec(8.3, 'motorway', True, 1, True, lanes=2, drive_width=8.,
                                 way_ids=frozenset({UPSTREAM, WAY}), deck=True)
        ground = self.sp._replace(deck=False, lanes=1, way_ids=frozenset({UPSTREAM}))
        paved = signroads.Pavements([(self.fid, ground, np.c_[path[:-1], np.zeros(len(path)-1)], 8.3)])
        self.ctx = SimpleNamespace(pavements=lambda *args: paved)
        self.trace = []
        only = patch('frdecisions.query', return_value=[self.row])
        only.start()
        self.addCleanup(only.stop)

    def place(self, box=BOX, sp=None, line=None, **kw):
        line = self.line if line is None else line
        deck = exitsigns.deck_chunk(line, 8.3)
        deck.update(bridge_id=self.fid, sign_road=(self.fid, sp or self.sp, line, 8.3), widths=None)
        return frdecisions.placements(FRAME, self.ctx, box, flat, [deck], diagnostics=self.trace, **kw)

    def test_one_per_stage_across_tiles_and_lane_arrows_survive_export(self):
        signs = [s for x0, x1 in ((-900., -256.), (-256., 200.))
                 for y0, y1 in ((-100., 180.), (180., 650.)) for s in self.place((x0, y0, x1, y1))]
        self.assertEqual(sorted(s['fr_station_m'] for s in signs), [35, 113])
        self.assertEqual(len({s['id'] for s in signs}), 2)
        for sign in signs:
            self.assertGreaterEqual(sign['bottom']-sign['centre'][2], 6.)
            with patch('frhighwaysigns.arrow', wraps=frhighwaysigns.arrow) as draw:
                points = frroadmesh.build_highways([], [sign], (0., 0., 0.))[0]
            self.assertTrue(len(points) and np.isfinite(points).all())
            self.assertEqual(draw.call_count, 2)
            rebuilt = frhighwaysigns.finalize(sign)
            offsets = [p['offset'] for p in rebuilt['panels']]
            np.testing.assert_allclose(sorted(x+call.args[1] for x, call in zip(offsets, draw.call_args_list)),
                                       [-1.95, 1.95], atol=1e-6)
        self.assertFalse(self.place(existing=signs))

    def test_wrong_carriageway_lane_count_and_direction_rejected(self):
        self.assertFalse(self.place(sp=self.sp._replace(lanes=1)))
        self.assertFalse(self.place(sp=self.sp._replace(way_ids=frozenset())))
        self.assertFalse(self.place(line=self.line[::-1]))
        self.assertFalse(self.place(line=self.line+[12., 12., 0.]))
        self.assertFalse(self.place(left_hand=True))
        self.assertIn('lanes', {a['reason'] for a in self.trace})
        self.assertIn('pavement', {a['reason'] for a in self.trace})

    def test_tunnel_border_and_unresolved_source_do_not_spawn(self):
        with patch('euguardrails.country_at', return_value='ES'):
            self.assertFalse(self.place())
        self.row['eligible'] = False
        self.assertFalse(self.place())
        self.row['eligible'] = True
        for span in self.row['spans']:
            span['tunnel'] = True
        self.assertFalse(self.place())

    def test_motorway_fork_uses_each_incoming_span_and_respects_other_guides(self):
        line = np.array([[-650., 0., 0.], [-90., 0., 0.], [0., 0., 0.]])
        lat, lon, _ = FRAME.enu_to_geodetic(*line.T)
        spans = [dict(way=way, start=i, end=i+1, lanes=2, link=False, tunnel=False, bridge=False, kmh=110)
                 for i, way in enumerate([UPSTREAM, WAY])]
        self.row.update(verified=False, straight=0, spans=spans, approach=np.c_[lon, lat].tolist())
        self.row['branches'][1].update(route='A89')
        sp = self.sp._replace(deck=False, link=False, width=11., lanes=1, entry_lanes=(UPSTREAM, 0., 1., 2))
        rows = signroads.Pavements([(self.fid, sp, line[:2], 11.),
                                    (f'osm:w{WAY}:end', sp._replace(lanes=2), line[1:], 11.)])
        ctx = SimpleNamespace(pavements=lambda *args: rows)
        signs = frdecisions.placements(FRAME, ctx, BOX, flat)
        self.assertEqual({s['fr_way']: s['fr_station_m'] for s in signs}, {UPSTREAM: 255, WAY: 60})
        remaining = frdecisions.placements(FRAME, ctx, BOX, flat, existing=signs[:1])
        self.assertEqual([s['id'] for s in remaining], [signs[1]['id']])

    def test_welded_verge_cannot_move_a_d42_across_another_feeder(self):
        line = np.array([[-200., 0., 0.], [200., 0., 0.]])
        spec = self.sp._replace(deck=False, lanes=1, way_ids=frozenset({UPSTREAM}))
        base = (self.fid, spec, line, 8.3)
        match = (0., self.fid, exitsigns._nearest(np.zeros(2), [base]), np.array([1., 0.]), 8.3)
        other = WAY + 1
        second = spec._replace(way_ids=frozenset({other}))
        self.row.update(straight=0, verified=False, kind='connector', feeders=[
            dict(spans=[dict(way=way)]) for way in (UPSTREAM, other)])
        sheet = np.array([[-80., -16.], [80., -16.], [80., 5.], [-80., 5.], [-80., -16.]])

        def place(offset):
            rows = signroads.Pavements([base, (f'osm:w{other}:other', second, line+[0., -offset, 0.], 8.3)])
            rows.welded = lambda _: (sheet,)
            return frdecisions._diagram(FRAME, self.row, 170, match, rows, flat, (), -1, None)

        # Distinct approach ribbons can be separated or already partly joined.
        for offset in (9., 7.):
            self.assertEqual(place(offset), (None, 'roadside_clearance'))
        # A wide auxiliary lane without an intervening ramp can still use its far verge.
        sign, reason = place(40.)
        self.assertEqual(reason, 'placed')
        self.assertLess(sign['centre'][1], -16.)

    def test_welded_taper_retries_one_step_upstream_before_tile_ownership(self):
        line = np.array([[-500., 0., 0.], [0., 0., 0.]])
        lat, lon, _ = FRAME.enu_to_geodetic(*line.T)
        span = dict(way=WAY, start=0, end=1, lanes=2, link=False, tunnel=False, bridge=False, kmh=90)
        self.row.update(verified=False, lane_confidence='unknown', straight=0,
                        spans=[span], approach=np.c_[lon, lat].tolist())
        spec = self.sp._replace(deck=False, link=False, width=11.)
        pavement = signroads.Pavements([(f'osm:w{WAY}:end', spec, line, 11.)])
        ctx = SimpleNamespace(pavements=lambda *a: pavement)

        def advances():
            return [s for a, b in ((-500., -155.), (-155., 10.))
                    for s in frdecisions.placements(FRAME, ctx, (a, -100., b, 100.), flat)
                    if s['fr_stage'] == 'advance']

        original, = advances()
        self.assertEqual(original['distance'], '150 m')
        # The ordinary station and every shorter trial fall inside the widening.
        taper = np.array([[-154., -25.], [-103., -25.], [-103., 5.], [-154., 5.], [-154., -25.]])
        pavement.welded = lambda _: (taper,)
        moved, = advances()
        self.assertEqual(moved['id'], original['id'])
        self.assertEqual(moved['branches'], original['branches'])
        self.assertEqual(moved['distance'], '160 m')
        self.assertEqual(moved['fr_station_m'], 160)
        # The extra attempt is bounded even with usable pavement farther away.
        taper[taper[:, 0] == -154., 0] = -165.
        self.assertFalse(advances())

    @patch('franceroads.ON', True)
    @patch('euguardrails.enabled', return_value=True)
    def test_correct_only_paint_of_exact_verified_span(self, _):
        f = highway([[(0., 0.), (145., 0.)]], link=True, flags=[(0, 'is_bridge')])
        f.attrs['src_record'] = np.array([f'w{WAY}@1'])
        spec = roads.bridge_specs(f)[0]._replace(lanes=1, width=8.3)
        before = self.line.copy()
        def corrected(line):
            return frentrygantries.deck_paint(FRAME, f, 0, spec, line)
        self.assertEqual(corrected(self.line), spec._replace(lanes=2, france=True))
        np.testing.assert_array_equal(before, self.line)
        self.assertIs(corrected(self.line+[5., 0., 0.]), spec)
        f.attrs['src_record'] = np.array([f'w{UPSTREAM}@1'])
        self.assertIs(corrected(self.line), spec)
