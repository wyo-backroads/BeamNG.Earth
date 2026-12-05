"""Inactive lane-control gantries only for suitable French twin tunnels."""

import unittest

import numpy as np

import frroaddecor
import frtunnelgantries
import signroads
from test_roads import FRAME, features, rules


class ApproachContext:
    def __init__(self, rows):
        self.approaches = rows

    def pavements(self, _frame, _points, _left_hand):
        return self.approaches


def approach(way, coords, lanes=2, cls='motorway', reverse=False):
    spec = signroads.Spec(12., cls, True, -1 if reverse else 1, lanes=lanes, drive_width=3.5*lanes)
    return f'osm:w{way}:approach', spec, np.c_[coords, np.zeros(len(coords))], spec.width


def bores(length=1100., opposite=True, duplicate=False, west_middle=None):
    lines = [[(0., 0.), (length, 0.)], [(0., 24.), (length, 24.)]]
    if west_middle is not None:
        lines[1][1:1] = [(40., 24.), (length/2, west_middle), (length-40., 24.)]
    ids = ['bores-east', 'bores-west']
    if duplicate:
        lines.append(lines[0])
        ids.append('bores-east~lanes000000000-1000000000')
    feats = features(lines, ['motorway']*len(lines), flags=[(i, 'is_tunnel') for i in range(len(lines))], ids=ids)
    feats.rules['oneway'] = rules([(i, -1 if i == 1 and opposite else 1) for i in range(len(lines))], 'float')
    return feats


class TunnelGantryTest(unittest.TestCase):
    def setUp(self):
        self.context = ApproachContext([approach(103, [(-260., 0.), (0., 0.)]),
                                        approach(104, [(1100., 24.), (1360., 24.)], reverse=True)])
        self.box = (-200., -100., 1300., 100.)

    def records(self, feats, box=None, **kw):
        return frtunnelgantries.rows(FRAME, self.context, feats, self.box if box is None else box, **kw)

    def test_one_dark_seed_per_bore_entry_and_stable_at_tile_seams(self):
        feats = bores(duplicate=True)
        rows = self.records(feats)
        self.assertEqual(len(rows), 2)
        self.assertEqual([r['way'] for r in rows], [103, 104])
        self.assertEqual([r['lane_control'] for r in rows], [2, 2])
        self.assertEqual([r['display'] for r in rows], [False, False])
        self.assertTrue(all(r['inferred'] and 'lane_speeds' not in r for r in rows))
        self.assertGreater(rows[0]['travel'][0], .99)
        self.assertLess(rows[1]['travel'][0], -.99)
        self.assertEqual(self.records(feats, (-200., -50., -150., 50.)), rows[:1])
        self.assertEqual(self.records(feats, (-150., -50., -100., 50.)), rows[:1])

    def test_mapped_gantry_wins_only_for_its_carriageway(self):
        feats = bores()
        east, west = self.records(feats)
        mapped = dict(east, id=1000, inferred=False)
        self.assertEqual(list(frroaddecor._preferred_rows(FRAME, [east, west, mapped])), [mapped, west])
        opposite = dict(mapped, travel=[-1., 0.])
        self.assertCountEqual(frroaddecor._preferred_rows(FRAME, [east, west, opposite]), [opposite, east, west])

    def test_no_single_bore_short_tunnel_or_untraceable_approach(self):
        alone = features([[(0., 0.), (1100., 0.)]], ['motorway'], flags=[(0, 'is_tunnel')])
        alone.rules['oneway'] = rules([(0, 1)], 'float')
        self.assertEqual(self.records(alone), [])
        self.assertEqual(self.records(bores(length=490.)), [])
        self.assertEqual(self.records(bores(opposite=False)), [])
        self.context.approaches[0] = approach(103, [(-260., 0.), (0., 0.)], lanes=1)
        self.assertEqual([row['way'] for row in self.records(bores())], [104])
        fid, spec, line, width = self.context.approaches[1]
        self.context.approaches[1] = ('no-map-way-id', spec, line, width)
        self.assertEqual(self.records(bores()), [])

    def test_close_portals_can_serve_bores_that_fan_out_underground(self):
        self.assertEqual(len(self.records(bores(west_middle=85.))), 2)
        self.assertEqual(self.records(bores(west_middle=125.)), [])

    def test_follows_a_short_approach_onto_the_connected_mainline(self):
        self.context.approaches = [approach(103, [(-70., 0.), (0., 0.)]),
                                   approach(102, [(-260., 0.), (-70., 0.)])]
        row, = self.records(bores())
        self.assertEqual(row['way'], 102)
        # The existing gantry planner supplies the pole footprint and vertical clearance.
        gantry = frroaddecor.plan(FRAME, row, self.context, self.box, lambda lat, lon: np.full(np.shape(lat), 40.))
        self.assertIsNotNone(gantry)
        self.assertEqual(gantry['lane_speeds'], (None, None))
        self.assertGreater(gantry['bottom'] - gantry['centre'][2], 5.)
        self.assertLess(gantry['poles'][0], -6.)
        self.assertGreater(gantry['poles'][1], 6.)
