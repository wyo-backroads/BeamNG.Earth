"""Delivered French protective rows, junction exclusions and aligned deck transitions."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np

import franceroads
import frmedians
import medians
import roads
from test_fr_link_medians import FRAME, flat
from test_fr_urban_medians import _road
from test_medians import pair, BOX
from test_roads import rules


def site(turn=False, toll=False, width=13.1, oneway_arms=True):
    # A bidirectional link between an incoming/outgoing fork and a terminal junction.
    paths, seen = [], {}
    for fid, points in [
        ('east', [(-140.0, 30.0), (-80.0, 0.0)]),
        ('west', [(-80.0, 0.0), (-140.0, -30.0)]),
        ('reserve', [(-80.0, 0.0), (-50.0, 0.0), (-25.0, 0.0), (45.0, 0.0), (80.0, 0.0)]),
    ]:
        main = fid == 'reserve'
        sp = roads.Spec(
            width if main else 8.3,
            'paved',
            False,
            'motorway',
            oneway=not main,
            dir=0 if main else 1,
            france=True,
            link=True,
            lanes=2 if main else 1,
        )
        if not main and not oneway_arms:
            sp = sp._replace(oneway=False, dir=0)
        f = _road(fid, points, kind='motorway', width=sp.width, oneway=sp.oneway, lanes=sp.lanes)
        f.rules['connectors'] = rules(
            [(0, 'a' if fid == 'east' else 'joint', 0.0, 0.0), (0, 'joint' if fid == 'east' else 'b', 1.0, 1.0)]
        )
        if main:
            f.attrs['osm_width'] = np.array([np.nan])
            if turn:
                f.rules['connectors'] = rules([(0, 'joint', 0.0, 0.0), (0, 'other', 0.5, 0.5)])
            if toll:
                f.attrs['osm_barrier'] = np.array(['toll_booth'])
        seen[fid] = f, 0, sp
        for path in [points[:3], points[3:]] if main else [points]:
            paths.append((fid, sp, np.c_[np.array(path), np.zeros(len(path))], 2.0))
    return paths, seen


class ProtectionTest(unittest.TestCase):
    def setUp(self):
        index = SimpleNamespace(codes=['FR'], codes_at=lambda pts: ['FR'] * len(pts))
        self.enterContext(patch('countrybounds.bundled', return_value=index))
        self.enterContext(patch.object(franceroads, 'ON', True))
        self.enterContext(patch('euguardrails.enabled', return_value=True))

    def test_one_corridor_ground_and_deck_without_explicit_width(self):
        original, seen = site()
        paths, protected = frmedians.context(original, seen)
        self.assertEqual(set(protected), {'reserve'})
        # Deck must follow its own profile even with unrelated ground beneath.
        x = np.linspace(-25.0, 45.0, 50)
        z = 5.0 + 0.03 * x
        decks = [('reserve', seen['reserve'][2], np.c_[x, np.zeros_like(x)], z, 2.0)]

        def generate(box):
            return medians.tile_rows(
                FRAME, paths, box, flat, country='FR', decks=decks, french_ground=lambda p: 5.0 + 0.03 * p[:, 0]
            )

        rows = generate(BOX)
        self.assertGreater(len(rows), 40)
        self.assertEqual(
            sorted(rows), sorted(generate((-128.0, -128.0, 0.0, 128.0)) + generate((0.0, -128.0, 128.0, 128.0)))
        )
        a = np.asarray(rows)
        self.assertLess(np.diff(np.sort(a[:, 1])).max(), 3.05)
        np.testing.assert_allclose(a[:, 3], 5.0 + 0.03 * a[:, 1], atol=0.01)
        self.assertTrue((a[:, 1] > -74.0).all() and (a[:, 1] < 74.0).all())
        self.assertTrue((a[:, 0] == 7).sum() == 2)
        self.assertTrue((a[:, 2] == 0).all())
        self.assertFalse(frmedians.protected_link(original[-1][1]))

    def test_tolls_openings_and_width(self):
        for options in [dict(turn=True), dict(toll=True), dict(width=7.0), dict(oneway_arms=False)]:
            self.assertFalse(frmedians.context(*site(**options))[1])

    def test_wide_independently_supported_low_speed_motorway(self):
        paths = [(fid, sp._replace(kmh=50, france=True), p, z) for fid, sp, p, z in pair(30.0, urban=True)]
        rows = medians.tile_rows(FRAME, paths, BOX, flat, country='FR', french_ground=lambda p: (p[:, 0] > 0) * 5.0)
        self.assertGreater(len(rows), 145)
        a = np.asarray(rows)
        np.testing.assert_allclose(np.abs(a[:, 1]), 14.4, atol=0.01)
        np.testing.assert_allclose(a[:, 3], (a[:, 1] > 0) * 5.0)
        self.assertEqual(medians.tile_rows(FRAME, paths, BOX, flat, country='DE'), [])

    def test_unrelated_major_roads_are_not_corridors(self):
        paths = pair(3.0, cls='primary')
        paths = [(fid, s._replace(france=True, kmh=90), line, lon) for fid, s, line, lon in paths]
        seen = {
            fid: (_road('east', [(0.0, 0.0), (90.0, 0.0)], osm_ref=ref, name=''), 0, sp)
            for (fid, sp, *_), ref in zip(paths, ['N12', 'D9'])
        }
        candidates, _ = frmedians.context(paths, seen)
        self.assertEqual(medians.tile_rows(FRAME, candidates, BOX, flat, country='FR'), [])

    def test_mapped_ownership_on_deck_is_level_aware(self):
        paths, seen = site()
        paths, _ = frmedians.context(paths, seen)
        decks = [('reserve', seen['reserve'][2], np.array([[-25.0, 0.0], [45.0, 0.0]]), np.full(2, 8.0), 2.0)]

        def generated(z):
            row = [0.0, 0.0, 0.0, z, 0.0, 1.0, 0.8, 0.0, *np.eye(3).ravel()]
            rows = medians.tile_rows(FRAME, paths, BOX, flat, country='FR', decks=decks, mapped_rows=[row])
            return any(abs(r[1]) < 1.6 and abs(r[3] - 8.0) < 0.01 for r in rows)

        self.assertTrue(generated(0.0))
        self.assertFalse(generated(8.0))

    def test_explicit_two_plus_one_reserve_does_not_split_a_turn_lane(self):
        import railtags

        original, seen = site(width=12.0)
        f, i, sp = seen['reserve']
        sp = sp._replace(link=False, lanes=3, cls='trunk')
        seen['reserve'] = f, i, sp
        paths = [(fid, sp if fid == 'reserve' else s, p, x) for fid, s, p, x in original]
        for key, value in [
            ('divider', 'barrier'),
            ('lanes:forward', '2'),
            ('lanes:backward', '1'),
            ('lanes:both_ways', '0'),
            ('lanes', 3),
        ]:
            f.attrs[railtags.lane_attr(key)] = np.array([value])
        self.assertFalse(frmedians.context(paths, seen)[1])  # no measured width
        f.attrs['osm_width'] = np.array([12.0])
        out, selected = frmedians.context(paths, seen)
        self.assertEqual(frmedians.category(selected['reserve']), 'A')
        rows = medians.tile_rows(FRAME, out, BOX, flat, country='FR')
        self.assertTrue(rows)
        np.testing.assert_allclose(np.asarray(rows)[:, 2], (12.0 - 1.6) / 6.0, atol=0.001)
        for key, value in [('divider', 'solid_line'), ('divider', 'no'), ('lanes:both_ways', '1')]:
            f.attrs[railtags.lane_attr('divider')] = np.array(['barrier'])
            f.attrs[railtags.lane_attr(key)] = np.array([value])
            self.assertFalse(frmedians.context(paths, seen)[1])

    def test_overlapping_synthetic_shoulders_dont_hide_free_strip(self):
        def rows(widths, lanes, spacing, deck):
            ways = [
                (fid, sp._replace(width=w, france=not deck), p, z)
                for (fid, sp, p, z), w in zip(pair(0.0, width=spacing, lanes=lanes), widths)
            ]
            decks = [(fid, sp, p[:, :2], np.full(len(p), 20.0), 2.0) for fid, sp, p, z in ways] if deck else ()
            return medians.tile_rows(FRAME, [] if deck else ways, BOX, flat, country='FR', decks=decks)

        for deck in (False, True):
            actual = rows((10.22, 14.0), 2, 10.7, deck)
            self.assertGreater(len(actual), 70)
            self.assertTrue(all(abs(r[1]) < 0.99 for r in actual))
            self.assertFalse(rows((22.0, 12.41), 4, 13.18, deck))  # overlapping *travel* lanes

    def test_stitch_filler_keeps_endpoints_and_grade(self):
        m = np.zeros((7, 11))
        m[:, 0] = medians.JERSEY
        m[:, 2] = np.r_[np.arange(0.0, 18.0, 3.0), 15.36]
        m[:, 4] = m[:, 2] + 3.0
        m[:, 9:11] = 100.0 + 0.02 * m[:, [2, 4]]
        m[-1, 7] = 1.0
        frmedians.stitch(m)
        self.assertEqual((m[0, 2], m[-1, 4]), (0.0, 18.36))
        self.assertGreater(np.diff(m[:, 2]).min(), 2.4)
        np.testing.assert_allclose(m[:, 9:], 100.0 + 0.02 * m[:, [2, 4]])

    def test_inference_override_and_french_cache_key(self):
        with patch.object(frmedians, 'INFER', False):
            self.assertFalse(frmedians.context(*site())[1])
            self.assertEqual(medians.tile_rows(FRAME, pair(3.0), BOX, flat, country='FR'), [])
            self.assertTrue(medians.tile_rows(FRAME, pair(3.0), BOX, flat, country='DE'))
        import blockworker

        def paint_key():
            return blockworker._fr_road_paint_key(FRAME, BOX, 'FR')

        on = paint_key()
        with patch.object(frmedians, 'VERSION', 'off'):
            self.assertNotEqual(on, paint_key())

    def test_explicit_motorroad_evidence_and_layer(self):
        paths = pair(3.0, cls='primary')
        paths = [(fid, s._replace(france=True, kmh=70, urban=True, sides=()), p, lon) for fid, s, p, lon in paths]
        seen = {
            fid: (_road('east', [(0.0, 0.0), (90.0, 0.0)], name='', motorroad='yes', osm_layer=i), 0, sp)
            for i, (fid, sp, *_) in enumerate(paths)
        }
        candidates, _ = frmedians.context(paths, seen)
        self.assertTrue(all(frmedians.category(sp) == 'A' for _, sp, *_ in candidates))
        self.assertEqual(medians.tile_rows(FRAME, candidates, BOX, flat, country='FR'), [])
        seen[paths[1][0]][0].attrs['osm_layer'][0] = 0
        candidates, _ = frmedians.context(paths, seen)
        self.assertTrue(medians.tile_rows(FRAME, candidates, BOX, flat, country='FR'))
