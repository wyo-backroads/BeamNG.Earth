"""Mapped chain-link fences and noise walls (fences.py)."""
import json
import math
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import fences
import geodesy
import mapgeom


class KindTest(unittest.TestCase):
    def features(self, cls, tags=None):
        attrs = {"subtype": np.array(["barrier"]), "class": np.array([cls])}
        if tags is not None:
            attrs["tags"] = np.array([json.dumps(tags)])
        return type("F", (), {"attrs": attrs})()

    def test_chain_link_and_noise_wall_only(self):
        self.assertEqual(fences.kind_of(self.features("fence", {"fence_type": "chain_link"}), 0), "chainlink")
        self.assertEqual(fences.kind_of(self.features("fence", {"barrier": "fence", "fence_type": "chainlink"}), 0),
                         "chainlink")
        self.assertIsNone(fences.kind_of(self.features("fence", {"fence_type": "wood"}), 0))
        self.assertIsNone(fences.kind_of(self.features("fence"), 0))
        self.assertEqual(fences.kind_of(self.features("wall", {"wall": "noise_barrier"}), 0), "noisewall")
        self.assertEqual(fences.kind_of(self.features("noise_barrier"), 0), "noisewall")
        self.assertIsNone(fences.kind_of(self.features("wall", {"wall": "brick"}), 0))
        self.assertIsNone(fences.kind_of(self.features("barrier", {"tags": "nope"}), 0))
        self.assertIsNone(fences.kind_of(self.features("wall", {"tags": "null"}), 0))


class PlaceTest(unittest.TestCase):
    def setUp(self):
        self.frame = geodesy.EnuFrame(39.2834, -76.5934, 0.0)

    def line(self, cls, tags, xy, fid="line-1", level=None):
        xy = np.asarray(xy, np.float64)
        lat, lon, _ = self.frame.enu_to_geodetic(xy[:, 0], xy[:, 1], np.zeros(len(xy)))
        attrs = {"subtype": np.array(["barrier"]), "class": np.array([cls]),
                 "tags": np.array([json.dumps(tags)])}
        if level is not None:
            attrs["level"] = np.array([level], np.float64)
        return mapgeom.Features(
            layer="infrastructure", ids=np.array([fid]), kind=np.array([mapgeom.LINE], np.uint8),
            part_off=np.array([0, 1], np.int64), ring_off=np.array([0, 1], np.int64),
            coord_off=np.array([0, len(xy)], np.int64), lonlat=np.column_stack((lon, lat)),
            attrs=attrs)

    def rows(self, feats, box=(0.0, 0.0, 100.0, 100.0)):
        return fences.rows(self.frame, lambda key: feats, box, lambda la, lo: np.full(np.shape(la), 5.0))

    def test_chain_link_panels_follow_the_line(self):
        got = self.rows(self.line("fence", {"fence_type": "chain_link"}, [[10.0, 50.0], [90.0, 50.0]]))
        self.assertGreaterEqual(len(got), 30)
        self.assertLessEqual(len(got), 45)
        self.assertTrue(all(r[0] == "chainlink" and r[6] == fences.CHAIN_H for r in got))
        xs = np.array([r[1] for r in got])
        self.assertAlmostEqual(float(np.median(np.diff(np.sort(xs)))), fences.CHAIN_LEN, delta=0.05)
        self.assertTrue(all(abs(r[2] - 50.0) < 0.05 and abs(r[4]) < 0.5 and abs(r[3] - 5.16) < 0.02 for r in got))

    def test_a_plain_fence_is_not_chain_link(self):
        self.assertEqual(self.rows(self.line("fence", {"barrier": "fence"}, [[10.0, 50.0], [90.0, 50.0]])), [])

    def test_noise_wall_panels(self):
        got = self.rows(self.line("wall", {"wall": "noise_barrier"}, [[10.0, 20.0], [90.0, 20.0]]))
        self.assertGreaterEqual(len(got), 16)
        self.assertLessEqual(len(got), 22)
        self.assertTrue(all(r[0] == "noisewall" and r[6] == fences.WALL_H and abs(r[3] - 5.0) < 0.02 for r in got))
        xs = np.sort([r[1] for r in got])
        self.assertAlmostEqual(float(np.median(np.diff(xs))), fences.WALL_LEN, delta=0.05)
        self.assertTrue(all(abs(r[4] - 270.0) < 0.5 for r in got))

    def test_noise_wall_checks_its_final_ground_between_posts(self):
        wall = self.line("wall", {"wall": "noise_barrier"}, [[10., 20.], [22., 20.]])

        def drawn(xy):
            x, y = xy.T
            return 3. - .65 * ((abs(x - 11.) < .02) & (abs(y - 18.75) < .02))

        first, *_ = fences.rows(self.frame, lambda _: wall, (0., 0., 100., 100.),
                                lambda la, lo: np.full(np.shape(la), 8.), ground=drawn)
        self.assertAlmostEqual(first[3], 2.35, delta=.01)

    def test_french_limestone_settles_on_the_sports_terrace(self):
        import countrybounds
        import roadmesh
        import sportsgrade

        borders = Path(__file__).parent / 'fixtures' / 'regional' / countrybounds.FILE
        self.enterContext(patch.object(countrybounds, 'bundled', return_value=countrybounds.BandIndex(borders)))
        self.frame = geodesy.EnuFrame(43.47754, -1.47624)
        wall = self.line("wall", {"material": "concrete"}, [[12., 20.], [60., 20.]])

        def raw(la, lo):
            return np.full(np.shape(la), 7.)

        court = [[10., 20.], [64., 20.], [64., 50.], [10., 50.]]
        terrace = sportsgrade.Grade(self.frame, [(1620., 5., 8., [court])]).wrap(raw)

        def ground(xy):
            return roadmesh.drawn_ground(self.frame, terrace, xy, q=1. / 128.)

        box = (0., 0., 100., 100.)
        former = fences.rows(self.frame, lambda _: wall, box, raw, french=True)
        settled = fences.rows(self.frame, lambda _: wall, box, raw, french=True, ground=ground)
        self.assertTrue(former and len(former) == len(settled))
        self.assertTrue(all(row[0] == "fr_fence_limestone" for row in settled))
        np.testing.assert_allclose([row[3] for row in former], 7., atol=.02)
        np.testing.assert_allclose([row[3] for row in settled], 5., atol=.02)

    # GitHub #775: the B 29's noise wall on its bridge (layer=1) stood on the road under the bridge
    DECK = [{"n": np.array([[0.0, 22.0, 13.0], [100.0, 22.0, 13.0]]), "w": 8.0}]     # 8 m over the ground (5 m)

    def deck_rows(self, tags, y=20.0):
        feats = self.line("wall", dict({"wall": "noise_barrier"}, **tags), [[10.0, y], [90.0, y]])
        return fences.rows(self.frame, lambda key: feats, (0.0, 0.0, 100.0, 100.0),
                           lambda la, lo: np.full(np.shape(la), 5.0), decks=self.DECK)

    def test_a_noise_wall_on_a_bridge_stands_on_its_deck(self):
        for tags in ({"layer": "1"}, {"bridge": "yes"}):
            got = self.deck_rows(tags)
            self.assertTrue(got)
            self.assertTrue(all(abs(r[3] - 13.0) < 0.02 for r in got), (tags, [r[3] for r in got]))

    def test_a_noise_wall_under_or_beside_a_bridge_stays_on_the_ground(self):
        for tags, y in (({}, 20.0), ({"layer": "-1"}, 20.0), ({"layer": "1"}, 60.0)):
            got = self.deck_rows(tags, y)
            self.assertTrue(got)
            self.assertTrue(all(abs(r[3] - 5.0) < 0.02 for r in got), (tags, y, [r[3] for r in got]))

    def test_a_noise_wall_with_overture_level_but_no_layer_tag_stands_on_its_deck(self):
        # Rail-viaduct noise walls: Overture keeps some ways' OSM layer only in the feature's own level
        # (tags without layer, level=2.0): that counts as on a bridge too.
        feats = self.line("wall", {"wall": "noise_barrier"}, [[10.0, 20.0], [90.0, 20.0]], level=2.0)
        got = fences.rows(self.frame, lambda key: feats, (0.0, 0.0, 100.0, 100.0),
                          lambda la, lo: np.full(np.shape(la), 5.0), decks=self.DECK)
        self.assertTrue(got)
        self.assertTrue(all(abs(r[3] - 13.0) < 0.02 for r in got), [r[3] for r in got])

    def test_a_noise_wall_on_a_rail_viaduct_stands_on_its_deck(self):
        # A rail viaduct's noise walls (layer=2) stood across the street under it instead of on it. Rail decks
        # come from railways.tile_mesh's return_decks, in the same format as road decks.
        rail = [{"n": np.array([[-70.0, 3.0, 225.0], [70.0, 27.0, 225.0]]), "w": 4.8}]
        feats = self.line("wall", {"wall": "noise_barrier", "layer": "2"}, [[-60.0, 5.0], [60.0, 25.0]])
        got = fences.rows(self.frame, lambda key: feats, (-100.0, -100.0, 100.0, 100.0),
                          lambda la, lo: np.full(np.shape(la), 210.0), decks=rail)
        self.assertTrue(got)
        self.assertTrue(all(abs(r[3] - 225.0) < 0.1 for r in got), [r[3] for r in got])

    # The Stelling Road Overcrossing, Cupertino (OSM way 921088131, man_made=bridge, layer=1): its noise wall and
    # chain-link fence (ways 921088133 / 921088134, layer=1) run along the outline's long edges, on its nodes, about
    # 10 m either side of the 2-lane road deck's centreline (way 25796371: 6.6 m wide); the sidewalks between are
    # footways (no deck). Past the road deck's reach (half its width + 2 m) both stood on the road under the bridge.
    # As Overture gives them: the layer as the feature's level, not in its source_tags.
    # Metres from the road's centreline (x) along it (y), shifted into the tile.
    STELLING_OUTLINE = [[-10.0, -33.8], [-9.0, -35.0], [0.2, -44.5], [9.8, -54.5], [10.3, -55.1], [10.1, 38.4],
                        [9.5, 39.0], [-0.2, 49.4], [-9.1, 59.0], [-10.5, 60.4], [-10.0, -33.8]]
    STELLING_WALL = [[10.3, -55.1], [10.1, 38.4], [10.2, 51.2]]
    STELLING_FENCE = [[-10.2, -42.9], [-10.0, -33.8], [-10.5, 60.4], [-10.5, 66.6]]
    STELLING_DECK = [{"n": np.array([[49.8, 109.4, 13.0], [50.2, 15.5, 13.0]]), "w": 6.6}]   # 8 m over the ground

    def features(self, items):
        """One infrastructure Features of (fid, kind, subtype, class, tags, level, xy) items, a part and a ring
        each."""
        rings = []
        for _fid, _kind, _sub, _cls, _tags, _level, xy in items:
            xy = np.asarray(xy, np.float64) + (50.0, 60.0)
            lat, lon, _ = self.frame.enu_to_geodetic(xy[:, 0], xy[:, 1], np.zeros(len(xy)))
            rings.append(np.column_stack((lon, lat)))
        n = len(items)
        return mapgeom.Features(
            layer="infrastructure", ids=np.array([it[0] for it in items]),
            kind=np.array([it[1] for it in items], np.uint8), part_off=np.arange(n + 1, dtype=np.int64),
            ring_off=np.arange(n + 1, dtype=np.int64),
            coord_off=np.concatenate(([0], np.cumsum([len(r) for r in rings]))).astype(np.int64),
            lonlat=np.concatenate(rings), attrs={"subtype": np.array([it[2] for it in items]),
                                                 "class": np.array([it[3] for it in items]),
                                                 "tags": np.array([json.dumps(it[4]) for it in items]),
                                                 "level": np.array([it[5] for it in items], np.float64)})

    def stelling_rows(self, level=1.0, outline=True, barrier_tags=None):
        tags = barrier_tags or {}
        items = [("921088133", mapgeom.LINE, "barrier", "wall",
                  dict({"barrier": "wall", "wall": "noise_barrier"}, **tags), level, self.STELLING_WALL),
                 ("921088134", mapgeom.LINE, "barrier", "fence",
                  dict({"barrier": "fence", "fence_type": "chain_link"}, **tags), level, self.STELLING_FENCE)]
        if outline:
            items.append(("921088131", mapgeom.POLYGON, "bridge", "bridge",
                          {"bridge:structure": "beam", "man_made": "bridge", "ref": "37 0388"}, 1.0,
                          self.STELLING_OUTLINE))
        feats = self.features(items)
        return fences.rows(self.frame, lambda key: feats, (0.0, 0.0, 100.0, 140.0),
                           lambda la, lo: np.full(np.shape(la), 5.0), decks=self.STELLING_DECK)

    @staticmethod
    def base(r):
        """A row's ground or deck height: its z less the chain-link panel's lift."""
        return r[3] - (fences.CHAIN_LIFT if r[0] == fences.G_CHAIN else 0.0)

    def test_barriers_on_a_bridge_outline_past_the_road_deck_stand_on_the_deck(self):
        got = self.stelling_rows()
        self.assertEqual(got, self.stelling_rows(level=float("nan"), barrier_tags={"layer": "1"}))   # (or tagged)
        for group in (fences.G_WALL, fences.G_CHAIN):
            mine = [r for r in got if r[0] == group]
            over = [r for r in mine if 30.0 <= r[2] <= 95.0]        # along the road deck, inside the outline
            self.assertGreater(len(over), 10, group)
            self.assertTrue(all(abs(self.base(r) - 13.0) < 0.02 for r in over), (group, [r[3] for r in over]))
            self.assertTrue(all(abs(self.base(r) - 13.0) < 0.02 or abs(self.base(r) - 5.0) < 0.02 for r in mine))
        # off the outline (the fence's approach south of it, the wall's north end past its corner): the ground
        off = [r for r in got if (r[0] == fences.G_CHAIN and (r[2] < 20.0 or r[2] > 123.0))
               or (r[0] == fences.G_WALL and r[2] > 103.0)]
        self.assertTrue(off)
        self.assertTrue(all(abs(self.base(r) - 5.0) < 0.02 for r in off), [(r[0], r[2], r[3]) for r in off])

    def test_barriers_by_a_bridge_outline_not_tagged_on_it_stay_on_the_ground(self):
        # no level, under the bridge (level -1 or layer=-1), or on it with no outline mapped: the road deck's reach only
        for level, outline, tags in ((float("nan"), True, None), (-1.0, True, None),
                                     (float("nan"), True, {"layer": "-1"}), (1.0, False, None)):
            got = self.stelling_rows(level, outline, tags)
            self.assertTrue(got)
            self.assertTrue(all(abs(self.base(r) - 5.0) < 0.02 for r in got), (level, outline, tags))
    def test_an_untagged_wall_keeps_its_panels_over_an_underpass(self):
        # (OSM often leaves layer / bridge off a noise wall running along a bridge. Under the bridge the
        # ground is the road below, and the wall broke into it mid-span; between stretches standing at the
        # deck's height a wall keeps to the deck it runs onto)
        feats = self.line("wall", {"wall": "noise_barrier"}, [[5.0, 20.0], [95.0, 20.0]])

        def ground(la, lo):
            e, n, _ = self.frame.geodetic_to_enu(np.asarray(la), np.asarray(lo), np.zeros(np.shape(la)))
            return np.where(np.abs(e - 50.0) < 20.0, 5.0, 13.0)

        got = fences.rows(self.frame, lambda key: feats, (0.0, 0.0, 100.0, 100.0), ground, decks=self.DECK)
        self.assertTrue(got)
        self.assertTrue(all(abs(r[3] - 13.0) < 0.05 for r in got), sorted(r[3] for r in got))
        # (a wall really under the bridge, standing on the ground the whole way, is left there)
        low = fences.rows(self.frame, lambda key: feats, (0.0, 0.0, 100.0, 100.0),
                          lambda la, lo: np.full(np.shape(la), 5.0), decks=self.DECK)
        self.assertTrue(low)
        self.assertTrue(all(abs(r[3] - 5.0) < 0.05 for r in low), sorted(r[3] for r in low))

    def test_a_noise_wall_stands_off_the_carriageway_edge(self):
        # A wall is laid along the carriageway it runs along with its face WALL_EDGE_M beyond the painted edge,
        # not on the mapped line (that follows the real deck's outer edge, a shoulder further out).
        wall = self.line("wall", {"wall": "noise_barrier"}, [[10.0, 9.0], [90.0, 9.0]])
        spec = type("S", (), {"width": 14.0})()
        road = [("road", spec, np.array([[0.0, 0.0, 5.0], [100.0, 0.0, 5.0]]), None)]
        got = fences.rows(self.frame, lambda key: wall, (0.0, 0.0, 100.0, 100.0),
                          lambda la, lo: np.full(np.shape(la), 5.0), roads=road)
        self.assertTrue(got)
        for r in got:
            a = math.radians(r[4])
            cy = r[2] + 1.25 * math.sin(a) + 2.0 * math.cos(a)
            cx = r[1] + 1.25 * math.cos(a) - 2.0 * math.sin(a)
            self.assertAlmostEqual(cy, 7.0 + fences.WALL_EDGE_M + fences.WALL_ACROSS, delta=0.05)
            self.assertTrue(10.0 - 0.1 <= cx <= 90.0 + 0.1)       # (along the road, unmoved)
            self.assertAlmostEqual(r[4], 270.0, delta=0.5)      # (flat face south, toward the road)

    def test_french_acoustic_wall_keeps_mapped_setback_and_tilts_with_ground(self):
        wall = self.line("wall", {"wall": "noise_barrier"}, [[10.0, 9.0], [90.0, 9.0]])
        spec = type("S", (), {"width": 14.0})()
        road = [("road", spec, np.array([[0., 0., 5.], [100., 0., 11.]]), None)]

        def grade(lat, lon):
            x, _, _ = self.frame.geodetic_to_enu(lat, lon, np.zeros(np.shape(lat)))
            return 5. + .06*x

        box = (0., 0., 100., 100.)
        model = fences.rows(self.frame, lambda key: wall, box, grade, roads=road, french=True, noise_only=True)
        stock = fences.rows(self.frame, lambda key: wall, box, grade, roads=road, noise_only=True)
        self.assertEqual(len(model), len(stock))
        self.assertTrue(all(row[0] == fences.G_FR_WALL and len(row) == 17 for row in model))
        for row, standard in zip(model, stock):
            basis = np.array(row[8:]).reshape(3, 3)
            np.testing.assert_allclose(basis @ basis.T, np.eye(3), atol=2e-8)
            self.assertAlmostEqual(np.linalg.det(basis), 1., places=7)
            self.assertAlmostEqual(basis[1, 2]/np.linalg.norm(basis[1, :2]), .06, delta=.003)
            self.assertAlmostEqual(row[6]/fences.WALL_H, math.hypot(1., .06), delta=.001)
            points, base, opaque = fences.noise_face(row, endpoint_heights=True)
            standard_points, _, _ = fences.noise_face(standard)
            np.testing.assert_allclose(points[:, 1], 9.-fences.FR_WALL_HALF_M, atol=.02)
            np.testing.assert_allclose(standard_points[:, 1], 7.+fences.WALL_EDGE_M, atol=.02)
            self.assertAlmostEqual(row[3], 5.+.06*row[1], delta=.02)
            actual_height = (fences.FR_WALL_OPAQUE_H+fences.FR_WALL_SINK_M)*row[6]/fences.WALL_H/basis[2, 2]
            np.testing.assert_allclose(opaque-base, actual_height, atol=1e-7)
            np.testing.assert_allclose(np.diff(base), .06*np.diff(points[:, 0]), atol=.002)
        for a, b in zip(model, model[1:]):
            begin, end = fences.noise_face(a)[0]
            self.assertLess(fences.noise_face(b)[0][0][0], end[0])
            self.assertGreater(begin[0], a[1]-2.05)

    def test_french_wall_grounds_its_whole_plinth_behind_rails_on_a_graded_verge(self):
        wall = self.line("wall", {"wall": "noise_barrier"}, [[10., 8.], [90., 8.]])
        spec = type("S", (), {"width": 14.})()
        road = [("road", spec, np.array([[0., 0., 12.], [100., 0., 12.]]), None)]
        decks = [{"n": np.array([[100., -20., 20.], [100., 30., 20.]]), "w": 5.}]

        def grade(lat, lon):
            x, y, _ = self.frame.geodetic_to_enu(lat, lon, np.zeros(np.shape(lat)))
            return 4. + .20*x - .12*y

        rows = [[0, x, 8.1, z, 0, 1., .9, 0., 1., 0., 0., 0., 1., 0., 0., 0., 1.]
                for z in (12., 24.) for x in np.arange(9., 93., 2.8)]
        near, distant = rows[:len(rows)//2], rows[len(rows)//2:]

        def placed(box, rails):
            return fences.rows(self.frame, lambda _: wall, box, grade, roads=road, decks=decks,
                               french=True, noise_only=True, guardrail_rows=rails)

        box = (0., 0., 100., 100.)
        units = placed(box, rows)
        self.assertEqual(len(units), 20)
        self.assertEqual(units, placed(box, near))
        self.assertEqual(units, placed((0., 0., 51., 100.), rows) + placed((51., 0., 100., 100.), rows))
        for row in units:
            ends, _, _ = fences.noise_face(row)
            self.assertGreaterEqual(ends[0, 1], 8.1+.36+fences.FR_WALL_RAIL_CLEAR_M-.01)
            # Check the actual sloped plinth at all four corners of its footprint.
            reach = fences.WALL_ALONG+fences.FR_WALL_JOIN_M
            corners = np.array([[x, y, -fences.FR_WALL_SINK_M]
                                for x in (-fences.FR_WALL_HALF_M, fences.FR_WALL_HALF_M) for y in (-reach, reach)])
            basis = np.array(row[8:]).reshape(3, 3)
            corners = np.array(row[1:4]) + row[6]/fences.WALL_H*(corners @ basis)
            terrain = 4. + .20*corners[:, 0] - .12*corners[:, 1]
            np.testing.assert_array_less(corners[:, 2], terrain-.01)
        self.assertTrue(all(r[2] == 8. for r in placed(box, distant)))

    def test_french_wall_with_a_verified_bridge_keeps_its_deck_height(self):
        wall = self.line("wall", {"wall": "noise_barrier", "layer": "1"}, [[10., 10.], [90., 10.]])
        deck = [{"n": np.array([[0., 0., 18.], [100., 0., 18.]]), "w": 14.}]
        got = fences.rows(self.frame, lambda _: wall, (0., 0., 100., 100.),
                          lambda la, lo: np.full(np.shape(la), 5.), decks=deck, french=True, noise_only=True,
                          ground=lambda xy: np.full(len(xy), 2.))
        self.assertEqual(len(got), 20)
        self.assertTrue(all(row[3] == 18. and row[2] < 9. and len(row) == 8 for row in got))

    def test_french_wall_follows_the_grade_of_a_verified_bridge(self):
        wall = self.line("wall", {"wall": "noise_barrier", "layer": "1"}, [[10., 10.], [90., 10.]])
        deck = [{"n": np.array([[0., 0., 18.], [100., 0., 23.]]), "w": 14.}]
        rows = fences.rows(self.frame, lambda _: wall, (0., 0., 100., 100.),
                           lambda la, lo: np.full(np.shape(la), 5.), decks=deck, french=True, noise_only=True)
        self.assertEqual(len(rows), 20)
        for row in rows:
            self.assertEqual(len(row), 17)
            np.testing.assert_allclose(row[3], 18.+.05*row[1], atol=.012)
            self.assertAlmostEqual(row[13]/math.hypot(row[11], row[12]), .05, places=6)

    def test_missing_panel_footprint_dem_keeps_the_anchored_row_for_retry(self):
        from dem import DemUnavailable
        from unittest.mock import Mock, patch

        rows = [[fences.G_FR_WALL, 10., 9., 5., 270., 1., fences.WALL_H, 0.]]
        ground = Mock(side_effect=[np.array([4.8, 5.2]), DemUnavailable()])
        with patch("revisit.fault") as fault:
            self.assertEqual(fences._slope_rows(rows, ground), rows)
        fault.assert_called_once_with(here=True)

    def test_noise_only_does_not_load_regional_boundary_panels(self):
        from unittest.mock import patch

        fence = self.line("fence", {"fence_type": "chain_link"}, [[10.0, 9.0], [90.0, 9.0]])
        with patch.object(fences, "french_rows", side_effect=AssertionError("unrelated boundary scan")):
            got = fences.rows(self.frame, lambda key: fence, (0., 0., 100., 100.),
                              lambda la, lo: np.full(np.shape(la), 5.), french=True, noise_only=True)
        self.assertEqual(got, [])

    def test_a_noise_wall_is_never_drawn_across_the_carriageway(self):
        # A way mapped across a road (a data error) put its panels over the asphalt; those panels are left out.
        wall = self.line("wall", {"wall": "noise_barrier"}, [[50.0, -30.0], [50.0, 30.0]])
        spec = type("S", (), {"width": 14.0})()
        road = [("road", spec, np.array([[0.0, 0.0, 5.0], [100.0, 0.0, 5.0]]), None)]
        got = fences.rows(self.frame, lambda key: wall, (0.0, 0.0, 100.0, 100.0),
                          lambda la, lo: np.full(np.shape(la), 5.0), roads=road)
        self.assertTrue(got)                    # (the panels away from the carriageway stay)
        for r in got:
            a = math.radians(r[4])
            cy = r[2] + 1.25 * math.sin(a) + 2.0 * math.cos(a)
            self.assertGreaterEqual(abs(cy), 7.0 - 1e-6, "a panel over the carriageway")

    def test_no_panel_stands_on_the_carriageway_at_any_angle(self):
        # GitHub #1022 (a wildlife overpass over the S7, its deck not built): a wall crossing the road at 45 degrees
        # (neither along it nor across it) left panels on the lanes; none stands within the carriageway now
        wall = self.line("wall", {"wall": "noise_barrier"}, [[20.0, 30.0], [80.0, -30.0]])
        spec = type("S", (), {"width": 14.0})()
        road = [("road", spec, np.array([[0.0, 0.0, 5.0], [100.0, 0.0, 5.0]]), None)]
        got = fences.rows(self.frame, lambda key: wall, (0.0, -50.0, 100.0, 50.0),
                          lambda la, lo: np.full(np.shape(la), 5.0), roads=road)
        self.assertTrue(got)                    # (the panels off the road stay)
        for r in got:
            a = math.radians(r[4])
            cx = r[1] + 1.25 * math.cos(a) - 2.0 * math.sin(a)
            cy = r[2] + 1.25 * math.sin(a) + 2.0 * math.cos(a)
            tx, ty = -math.sin(a), math.cos(a)
            for sgn in (0.0, 1.0, -1.0):
                self.assertGreaterEqual(abs(cy + sgn * 2.0 * ty), 7.0 + fences.WALL_ON_ROAD_M - 1e-6,
                                        "a panel on the carriageway")

    def test_a_wall_on_a_bridge_ignores_the_road_under_it(self):
        # A rail viaduct's wall crosses a road below: the road is nearer in XY, but at another level, and must
        # not take the wall (it stood on the road below, or turned across it).
        wall = self.line("wall", {"wall": "noise_barrier", "layer": "2"}, [[10.0, 14.0], [90.0, 14.0]])
        deck = [{"n": np.array([[0.0, 20.0, 13.0], [100.0, 20.0, 13.0]]), "w": 8.0}]
        spec = type("S", (), {"width": 7.0})()
        under = [("road", spec, np.array([[0.0, 14.0, 5.0], [100.0, 14.0, 5.0]]), None)]
        got = fences.rows(self.frame, lambda key: wall, (0.0, 0.0, 100.0, 100.0),
                          lambda la, lo: np.full(np.shape(la), 5.0), decks=deck, roads=under)
        self.assertTrue(got)
        self.assertTrue(all(abs(r[4] - 90.0) < 0.5 for r in got), [r[4] for r in got])
        self.assertTrue(all(abs(r[3] - 13.0) < 0.05 for r in got), [r[3] for r in got])

    def test_an_untagged_barrier_along_a_bridge_over_a_road_is_its_parapet(self):
        # SR 103 over I-75 at Bluffton, Ohio (the user, 2026-11-10): 'barrier=jersey_barrier, fence_type=chain_link'
        # ways along both sides of the bridge, no bridge / layer tag, stood their chain-link across the interstate
        fence = self.line("jersey_barrier", {"barrier": "jersey_barrier", "fence_type": "chain_link"},
                          [[10.0, 17.5], [90.0, 17.5]])
        spec = type("S", (), {"width": 14.0})()
        under = [("road", spec, np.array([[50.0, -50.0, 5.0], [50.0, 150.0, 5.0]]), None)]
        flat = lambda la, lo: np.full(np.shape(la), 5.0)
        got = fences.rows(self.frame, lambda key: fence, (0.0, 0.0, 100.0, 100.0), flat, decks=self.DECK,
                          roads=under)
        self.assertTrue(got)
        self.assertTrue(all(abs(r[3] - (13.0 + fences.CHAIN_LIFT)) < 0.05 for r in got), sorted(r[3] for r in got))
        # (with no road under it, a fence along a viaduct can be on the ground there: left as it was)
        alone = fences.rows(self.frame, lambda key: fence, (0.0, 0.0, 100.0, 100.0), flat, decks=self.DECK)
        self.assertTrue(alone)
        self.assertTrue(all(abs(r[3] - (5.0 + fences.CHAIN_LIFT)) < 0.05 for r in alone))

    def test_no_chain_link_panel_stands_on_a_carriageway(self):
        fence = self.line("fence", {"fence_type": "chain_link"}, [[50.0, -30.0], [50.0, 30.0]])
        spec = type("S", (), {"width": 14.0})()
        road = [("road", spec, np.array([[0.0, 0.0, 5.0], [100.0, 0.0, 5.0]]), None)]
        got = fences.rows(self.frame, lambda key: fence, (0.0, -50.0, 100.0, 50.0),
                          lambda la, lo: np.full(np.shape(la), 5.0), decks=self.DECK, roads=road)
        self.assertTrue(got)                    # (the panels off the road stay)
        for r in got:
            a = math.radians(r[4])
            cy = r[2] + 1.0 * math.sin(a)       # (the panel's centre, CHAIN_OX along local +x)
            self.assertGreaterEqual(abs(cy), 7.0 + fences.WALL_ON_ROAD_M - 1.1, "a panel on the carriageway")

    def test_a_panel_past_the_tile_is_left_out(self):
        feats = self.line("fence", {"fence_type": "chain_link"}, [[-30.0, 10.0], [40.0, 10.0]])
        got = self.rows(feats, (0.0, 0.0, 100.0, 100.0))
        self.assertTrue(got)
        self.assertTrue(all(r[1] >= 0.0 for r in got))
        self.assertLess(min(r[1] for r in got), 5.0)

    def test_catalog_names_the_stock_shapes(self):
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        path = os.path.join(root, "mod", "beamng_earth", "lua", "ge", "extensions", "beamngEarth", "trees.lua")
        with open(path, encoding="utf-8") as f:
            source = f.read()
        self.assertIn("M.CATALOG.chainlink", source)
        self.assertIn("s_chainlink_old", source)
        self.assertIn("M.CATALOG.noisewall", source)
        self.assertIn("s_concrete_noiseblocker", source)
        self.assertNotIn("M.NO_COLLIDE.chainlink", source)
        self.assertNotIn("M.NO_COLLIDE.noisewall", source)

    def test_french_wall_asset_keeps_a_full_height_collision_hull(self):
        root = Path(__file__).resolve().parents[2]/"mod/beamng_earth"
        shapes = root/"levels/beamng_earth/art/shapes/beamngEarth/fr_fences"
        ns = {"c": "http://www.collada.org/2005/11/COLLADASchema"}
        doc = ET.parse(shapes/"bne_fr_noisewall.dae")
        node = doc.find(".//c:node[@name='Colmesh_bne_fr_noisewall-1']/c:instance_geometry", ns)
        collision = doc.find(f".//c:geometry[@id='{node.attrib['url'][1:]}']", ns)
        positions = collision.find("c:mesh/c:source/c:float_array", ns)
        points = np.fromstring(positions.text, sep=" ").reshape(-1, 3)
        np.testing.assert_allclose(points.min(0), (-fences.FR_WALL_HALF_M, -2.04, -fences.FR_WALL_SINK_M))
        np.testing.assert_allclose(points.max(0), (fences.FR_WALL_HALF_M, 2.04, fences.WALL_H))
        lua = root/"lua/ge/extensions/beamngEarth"
        self.assertIn("fr_noisewall", (lua/"frFenceAssets.lua").read_text())
        self.assertNotIn("M.NO_COLLIDE.fr_noisewall", (lua/"trees.lua").read_text())

    def test_french_glazing_is_transparent_over_the_full_bay_in_both_lods(self):
        shapes = (Path(__file__).resolve().parents[2] /
                  "mod/beamng_earth/levels/beamng_earth/art/shapes/beamngEarth/fr_fences")
        ns = {"c": "http://www.collada.org/2005/11/COLLADASchema"}
        doc = ET.parse(shapes/"bne_fr_noisewall.dae")
        name = "bne_fr_fence_mat_acoustic_glazing"
        glazing = json.loads((shapes/"main.materials.json").read_text())[name]
        self.assertEqual(glazing["mapTo"], name)
        self.assertTrue(glazing["translucent"] and glazing["doubleSided"])
        self.assertEqual(glazing["translucentBlendOp"], "LerpAlpha")
        self.assertFalse(glazing["alphaTest"] or glazing["translucentZWrite"] or glazing["castShadows"])
        self.assertTrue(0.0 < glazing["Stages"][0]["opacityFactor"] < .25)
        for lod in (96, 2):
            mesh = doc.find(f".//c:geometry[@id='bne_fr_noisewall{lod}-g']/c:mesh", ns)
            points = np.fromstring(mesh.find("c:source/c:float_array", ns).text, sep=" ").reshape(-1, 3)
            pane = mesh.find(f"c:triangles[@material='{name}-mat']", ns)
            self.assertEqual(int(pane.attrib["count"]), 2)
            corners = points[np.fromstring(pane.find("c:p", ns).text, sep=" ", dtype=int)]
            np.testing.assert_allclose(corners[:, 0], 0.)
            np.testing.assert_allclose((corners[:, 1].min(), corners[:, 1].max()),
                                       (-fences.WALL_ALONG, fences.WALL_ALONG))
            self.assertLess(corners[:, 2].min(), fences.FR_WALL_OPAQUE_H)
            self.assertGreater(corners[:, 2].max() - corners[:, 2].min(), 2.)
            concrete = mesh.find("c:triangles[@material='bne_fr_fence_mat_acoustic_concrete-mat']", ns)
            base = points[np.fromstring(concrete.find("c:p", ns).text, sep=" ", dtype=int)]
            self.assertLess(base[:, 2].max(), fences.FR_WALL_OPAQUE_H)
