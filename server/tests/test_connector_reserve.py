"""Paired one-way carriageways. Test the delivered per-module bases and directions."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import franceroads
import frmedians
import medians
from test_fr_link_medians import FRAME, flat, pair, rows
from test_fr_urban_medians import _road


def sourced(paths, *, measured=False):
    seen = {}
    for fid, sp, path, _ in paths:
        f = _road('east', path[:, :2], kind='motorway', width=sp.width if measured else np.nan)
        seen[fid] = f, 0, sp
    return frmedians.context(paths, seen)[0]


class ConnectorReserve(unittest.TestCase):
    def setUp(self):
        index = SimpleNamespace(codes=['FR'], codes_at=lambda pts: ['FR'] * len(pts))
        self.enterContext(patch('countrybounds.bundled', return_value=index))
        self.enterContext(patch.object(franceroads, 'ON', True))
        self.enterContext(patch('euguardrails.enabled', return_value=True))

    def test_constrained_curved_approaches_and_common_deck(self):
        phi = np.linspace(-1.4, 1.4, 161)
        paths, decks = [], []
        for (fid, sp, _, lon), radius in zip(pair(), [82., 77.6]):
            xy = radius * np.c_[np.cos(phi), np.sin(phi)]
            path = np.c_[xy, 0.03 * xy[:, 1]]
            paths.extend((fid, sp, path[section], lon) for section in [slice(0, 61), slice(100, None)])
            decks.append((fid, sp._replace(france=False), xy[60:101], path[60:101, 2], lon))

        def build(paths, box=(-150., -150., 150., 150.)):
            return rows(sourced(paths), box, decks=decks, french_ground=lambda xy: .03 * xy[:, 1])

        actual = build(paths)
        self.assertGreater(len(actual), 72)
        self.assertEqual(sorted(actual), sorted(build(paths[::-1])))
        across = build(paths, (-150., -150., 150., 0.)) + build(paths, (-150., 0., 150., 150.))
        self.assertEqual(sorted(actual), sorted(across))
        p = np.array(sorted([r[1:4] for r in actual], key=lambda v: v[1]))
        np.testing.assert_allclose(np.linalg.norm(p[:, :2], axis=1), 79.8, atol=.05)
        np.testing.assert_allclose(p[:, 2], .03 * p[:, 1], atol=.011)
        self.assertLess(np.linalg.norm(np.diff(p, axis=0), axis=1).max(), 3.1)

    def test_only_reassign_inferred_width_on_tight_opposed_links(self):
        for spacing, expected in [(4.38, 3.), (5.30, 3.5), (6., 4.8)]:
            paths = sourced(pair(spacing))
            self.assertAlmostEqual(franceroads.paint_layout(paths[0][1])[0], expected)
            self.assertGreater(len(rows(paths)), 104)
        self.assertFalse(rows(sourced(pair(4.5), measured=True)))
        self.assertFalse(rows(sourced(pair(4.5, opposite=False))))
        self.assertFalse(rows(sourced(pair(3.4))))
        self.assertGreater(len(rows(sourced(pair(3.65)))), 100)
        self.assertGreater(len(rows(pair(8.5))), 100)

    def test_travel_direction_and_driving_side(self):
        import roadpairs
        paths = pair(4.4)
        def check(paths, drive_left):
            return roadpairs.opposing_spacing(paths, max_spacing=5.7, left_hand=drive_left)
        for reverse in [False, True]:
            paths = [(fid, sp._replace(dir=-sp.dir), path[::-1], lon)
                     if reverse else (fid, sp, path, lon) for fid, sp, path, lon in paths]
            self.assertEqual(set(check(paths, False)), {'a', 'b'})
            self.assertFalse(check(paths, True))
            mirror = [(fid, sp, path * [1., -1., 1.], lon) for fid, sp, path, lon in paths]
            self.assertEqual(set(check(mirror, True)), {'a', 'b'})
            self.assertFalse(check(mirror, False))

    def test_road_below_does_not_own_bridge_and_deck_does_not_own_ground(self):
        paths = sourced(pair(5.1))
        high = [(fid, sp, p[:, :2], np.full(len(p), 8.), lon) for fid, sp, p, lon in paths]
        base = rows(paths)
        self.assertGreater(len(base), 100)
        actual = rows(paths, decks=high, mapped_rows=base)
        self.assertEqual(len(actual), len(base))
        self.assertTrue(all(abs(r[3] - 8.) < .011 for r in actual))

    def test_signed_two_lane_envelope_hands_off_to_the_paired_arm(self):
        from test_roads import rules
        paths, seen = [], {}
        sp = pair()[0][1]
        for fid, points, direction in [
            ('east', [(-150., 0.), (0., 0.)], 1),
            ('west', [(0., 0.), (150., 0.)], 1),
            ('reserve', [(-150., 5.3), (-110., 5.3), (-50., 7.2),
                         (0., 7.2), (28., 5.3), (150., 5.3)], -1),
        ]:
            f = _road(fid, points, kind='motorway', width=np.nan)
            f.rules['connectors'] = rules([(0, 'fork' if fid == 'west' else fid, 0., 0.),
                                           (0, 'fork' if fid == 'east' else fid, 1., 1.)])
            spec = sp._replace(dir=direction)
            seen[fid] = f, 0, spec
            paths.append((fid, spec, np.c_[points, np.zeros(len(points))], 2.))

        def signed(f, *_):
            return (.70, {'lanes': '2'}) if f.ids[0] == 'east' else None

        with patch('frentrygantries.signed_approach', signed):
            prepared, _ = frmedians.context(paths, seen)
        barriers = rows(prepared)
        self.assertGreater(len(barriers), 100)
        self.assertEqual(sorted(barriers), sorted(rows(prepared[::-1])))
        centers = np.array(sorted((r[1], r[2]) for r in barriers))
        # The wall cannot cross the signed lane's inner edge at y=3.90 m.
        at_fork = centers[(centers[:, 0] > -42.) & (centers[:, 0] < 0.)]
        self.assertGreater(len(at_fork), 12)
        self.assertGreater(at_fork[:, 1].min(), 4.33)
        self.assertLess(np.linalg.norm(np.diff(centers, axis=0), axis=1).max(), 3.12)

    def test_continuous_bank_validates_the_actual_concrete_footprint(self):
        paths = sourced(pair(5.3))
        def bank(xy):
            return .22 * (xy[:, 1] - 2.65)
        actual = np.asarray(rows(paths, french_ground=bank))
        self.assertGreater(len(actual), 100)
        # Do not introduce extreme roll. Both lower edges of the base
        # must touch the bank; allow a few cm of seating on the high side.
        for side in (-1., 1.):
            edge = actual[:, 1:4] + side * .30 * actual[:, 8:11]
            embed = bank(edge) - edge[:, 2]
            self.assertLess(embed.max(), .08)
            self.assertGreater(embed.min(), -.002)
        self.assertLessEqual(np.abs(actual[:, 8+2]).max(), .15)
        # A trench under the base is not the same as continuous crossfall.
        def trench(xy):
            return bank(xy) - .18 * (np.abs(xy[:, 1] - 2.95) < .04)
        self.assertFalse(rows(paths, french_ground=trench))
        self.assertFalse(rows(paths, french_ground=lambda xy: 2 * bank(xy)))
