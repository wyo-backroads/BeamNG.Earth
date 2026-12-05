"""droprails: estimated rails on a rural road's drop side (GitHub #1063)."""
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import droprails  # noqa: E402
import euguardrails  # noqa: E402
import roads  # noqa: E402


class Frame:
    enu_to_geodetic = staticmethod(lambda x, y, z: (y, x, z))
    geodetic_to_enu = staticmethod(lambda la, lo, h: (lo, la, h))


BOX = (-2000.0, -2000.0, 2000.0, 2000.0)
SPEC = roads.Spec(6.0, "paved", False, "secondary", False)
ROAD_Z = 100.0


def line(x0=0.0, x1=300.0, y=0.0):
    return np.c_[np.linspace(x0, x1, 31), np.full(31, y), np.full(31, ROAD_Z)]


def cliff(y_edge=-4.5, below=10.0, x0=-1e9, x1=1e9):
    """Ground at the road's height, falling below metres south of y_edge between x0 and x1."""
    def elev(la, lo):
        la, lo = np.asarray(la, np.float64), np.asarray(lo, np.float64)
        return np.where((la < y_edge) & (lo > x0) & (lo < x1), ROAD_Z - below, ROAD_Z)
    return elev


def rows(near, elev, box=BOX, mapped=(), decks=()):
    with mock.patch.dict(os.environ, {"BNE_DROP_RAILS": "on"}):
        got = droprails.tile_rows(Frame, near, box, elev, mapped, decks)
    return np.array(got).reshape(-1, 17)


class RunsTest(unittest.TestCase):
    def test_short_gaps_closed_short_runs_dropped_runs_led_in(self):
        f = np.zeros(30, bool)
        f[10:15] = True
        f[17:20] = True             # (a 2-station gap: one run 10-19)
        f[25:27] = True             # (too short)
        got = droprails.runs(f)
        self.assertEqual(np.flatnonzero(got).tolist(), list(range(8, 22)))

    def test_lead_stops_at_the_ends(self):
        f = np.ones(5, bool)
        self.assertTrue(droprails.runs(f).all())
        self.assertFalse(droprails.runs(np.zeros(5, bool)).any())


class PlaceTest(unittest.TestCase):
    def test_off_by_default(self):
        with mock.patch.dict(os.environ, {"BNE_DROP_RAILS": ""}):
            self.assertEqual(droprails.tile_rows(Frame, [("a", SPEC, line(), 0.0)], BOX, cliff()), [])
            self.assertEqual(droprails.key(), ())
        with mock.patch.dict(os.environ, {"BNE_DROP_RAILS": "on"}):
            self.assertEqual(droprails.key(), (droprails.VERSION,))

    def test_on_the_drop_side_only_smooth_face_to_the_road(self):
        r = rows([("a", SPEC, line(), 0.0)], cliff())
        run = r[r[:, 0] == droprails.G_RAIL]
        self.assertGreater(len(run), 90)
        self.assertTrue(np.allclose(run[:, 2], -(3.0 + droprails.OUT_M)), "a rail's line 0.75 m off the edge")
        self.assertTrue((run[:, 8] < -0.99).all(), "right of the way: forward against it")
        face = -run[:, 11:14]       # (-back: the smooth face)
        self.assertTrue((face[:, 1] > 0.99).all(), "the smooth face toward the road")
        self.assertTrue(np.allclose(run[:, 3], ROAD_Z), "on the ground at the rail")
        self.assertEqual(sorted(r[:, 0].astype(int).tolist()).count(droprails.G_START), 1)
        self.assertEqual(sorted(r[:, 0].astype(int).tolist()).count(droprails.G_END), 1)

    def test_left_side_runs_along_the_way(self):
        def north(la, lo):
            return np.where(np.asarray(la) > 4.5, ROAD_Z - 10.0, ROAD_Z)
        run = rows([("a", SPEC, line(), 0.0)], north)
        run = run[run[:, 0] == droprails.G_RAIL]
        self.assertTrue((run[:, 2] > 0).all() and (run[:, 8] > 0.99).all())
        self.assertTrue((-run[:, 12] < -0.99).all(), "the smooth face toward the road (south)")

    def test_none_where_flat_or_a_small_drop(self):
        self.assertEqual(len(rows([("a", SPEC, line(), 0.0)], cliff(below=0.0))), 0)
        self.assertEqual(len(rows([("a", SPEC, line(), 0.0)], cliff(below=2.0))), 0)
        self.assertEqual(len(rows([("a", SPEC, line(), 0.0)], cliff(y_edge=-15.0))), 0, "the drop beyond the reach")

    def test_a_run_with_its_lead_and_caps(self):
        r = rows([("a", SPEC, line(), 0.0)], cliff(x0=100.0, x1=150.0))
        run = r[r[:, 0] == droprails.G_RAIL]
        self.assertGreater(run[:, 1].min(), 100.0 - 4 * droprails.MODULE_STEP_M)
        self.assertLess(run[:, 1].max(), 150.0 + 4 * droprails.MODULE_STEP_M)
        start, end = r[r[:, 0] == droprails.G_START], r[r[:, 0] == droprails.G_END]
        self.assertEqual((len(start), len(end)), (1, 1))
        self.assertGreater(start[0, 1], end[0, 1], "forward runs west: the start cap at the east end")

    def test_none_too_short_in_town_on_gravel_or_a_track(self):
        self.assertEqual(len(rows([("a", SPEC, line(), 0.0)], cliff(x0=100.0, x1=106.0))), 0)
        for sp in (SPEC._replace(urban=True), SPEC._replace(kind="gravel"), SPEC._replace(cls="track"),
                   SPEC._replace(cls="residential")):
            self.assertEqual(len(rows([("a", sp, line(), 0.0)], cliff())), 0, str(sp))

    def test_not_on_another_carriageway(self):
        side = roads.Spec(6.0, "paved", False, "tertiary", False)
        cross = np.c_[np.full(2, 150.0), [-60.0, 0.0], [ROAD_Z, ROAD_Z]]
        run = rows([("a", SPEC, line(), 0.0), ("b", side, cross, 0.0)], cliff())
        run = run[(run[:, 0] == droprails.G_RAIL) & (run[:, 2] < 0)]
        self.assertFalse((np.abs(run[:, 1] - 150.0) < 3.0 + droprails.CLEAR_M).any(), "the junction left open")
        self.assertGreater(len(run), 80)

    def test_not_beside_a_mapped_rail(self):
        mapped = [[0, x, -3.75, ROAD_Z, 180.0, 0.0, 0.9, 0.5, -1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0]
                  for x in np.arange(0.0, 301.0, 2.8)]
        self.assertEqual(len(rows([("a", SPEC, line(), 0.0)], cliff(), mapped=mapped)), 0)

    def test_not_on_a_deck(self):
        deck = {"n": np.c_[[50.0, 250.0], [0.0, 0.0], [ROAD_Z, ROAD_Z]], "w": 6.0}
        run = rows([("a", SPEC, line(), 0.0)], cliff(), decks=[deck])
        run = run[run[:, 0] == droprails.G_RAIL]
        self.assertFalse(((run[:, 1] > 55.0) & (run[:, 1] < 245.0)).any())

    def test_tiles_share_the_modules(self):
        near, elev = [("a", SPEC, line(), 0.0)], cliff()
        whole = rows(near, elev)
        west, east = rows(near, elev, (-2000.0, -2000.0, 150.0, 2000.0)), rows(near, elev, (150.0, -2000.0, 2000.0, 2000.0))
        both = np.r_[west, east]
        self.assertEqual(len(both), len(whole))
        self.assertTrue(np.allclose(np.sort(both[:, 1]), np.sort(whole[:, 1])))

    def test_french_main_road_uses_only_sustained_drop_evidence(self):
        near = [('ordinary', SPEC._replace(kmh=80.), line(), 0.)]
        with mock.patch.dict(os.environ, {'BNE_EU_ROAD_DETAILS': 'on', 'BNE_DROP_RAILS': 'off'}), \
                mock.patch.object(euguardrails, 'near_france', return_value=True), \
                mock.patch.object(euguardrails, '_french_stations', side_effect=lambda _, p: p[:, 0] >= 0.):
            self.assertEqual(euguardrails.extend(Frame, near, BOX, cliff(), []), [])
            self.assertEqual(droprails.tile_rows(Frame, near, BOX, cliff(below=0.), french_verges=True), [])
            short = droprails.tile_rows(Frame, near, BOX, cliff(x0=100., x1=106.), french_verges=True)
            self.assertEqual(short, [])
            rails = droprails.tile_rows(Frame, near, BOX, cliff(x0=90., x1=190.), french_verges=True)
            halves = [droprails.tile_rows(Frame, near, b, cliff(x0=90., x1=190.), french_verges=True)
                      for b in ((-2000., -2000., 150., 2000.), (150., -2000., 2000., 2000.))]
            self.assertEqual(sorted(rails), sorted(halves[0]+halves[1]))
        self.assertTrue(all(row[2] < 0. for row in rails))
        self.assertEqual({row[0] for row in rails}, {droprails.G_RAIL, droprails.G_START, droprails.G_END})

    def test_french_drop_fallback_respects_geography_and_mapped_deck_rails(self):
        near = [('ordinary', SPEC, line(), 0.)]
        deck = {'n': line(50., 250.), 'w': 6.}
        def mapped_rows(x0, x1):
            return [[0, x, -3.75, ROAD_Z, 180., 0., .9, .5, -1., 0., 0., 0., -1., 0., 0., 0., 1.]
                    for x in np.arange(x0, x1, 2.8)]
        with mock.patch.dict(os.environ, {'BNE_EU_ROAD_DETAILS': 'on', 'BNE_DROP_RAILS': 'off'}), \
                mock.patch.object(euguardrails, '_french_stations', side_effect=lambda _, p: p[:, 0] >= 100.):
            rails = droprails.tile_rows(Frame, near, BOX, cliff(), mapped_rows(255., 304.), [deck], french_verges=True)
            self.assertEqual(rails, [])
            exposed = droprails.tile_rows(Frame, near, BOX, cliff(), decks=[deck], french_verges=True)
            self.assertTrue(exposed)
            self.assertTrue(all(row[1] >= 245. or 98. <= row[1] <= 105. for row in exposed))
            self.assertEqual(droprails.tile_rows(Frame, near, BOX, cliff(), mapped_rows(0., 304.), french_verges=True), [])

    def test_french_motorways_divided_trunk_and_interchange_rails_stay_continuous(self):
        for spec in (SPEC._replace(cls='motorway', oneway=True, dir=1),
                     SPEC._replace(cls='trunk', oneway=True, dir=1, median=20., kmh=90.),
                     SPEC._replace(cls='motorway', oneway=True, dir=1, link=True)):
            self.assertTrue(euguardrails.verge_candidate(spec, french=True))
            self.assertFalse(euguardrails.french_drop_candidate(spec))
        self.assertFalse(euguardrails.verge_candidate(SPEC, french=True))
        self.assertTrue(euguardrails.french_drop_candidate(SPEC))


class StoneTest(unittest.TestCase):
    def place(self, elev=None, *, road=SPEC, box=BOX, steel=False, mapped=(), walls=(), drives=(), decks=()):
        output = []
        with mock.patch.dict(os.environ, {"BNE_DROP_RAILS": "on" if steel else "off"}):
            rails = droprails.tile_rows(Frame, [("a", road, line(), 0.0)], box, elev or cliff(), mapped, decks,
                                        stone_out=output, walls=walls, drives=drives)
        return output, rails

    def test_european_detail_gate_and_cache(self):
        with mock.patch.dict(os.environ, {"BNE_EU_ROAD_DETAILS": "on", "BNE_DROP_RAILS": "off"}):
            self.assertEqual(droprails.key("IT"), (droprails.STONE_VERSION,))
            self.assertEqual(droprails.key("CA"), ())
            with mock.patch("fences.STONE_ON", False):
                self.assertEqual(droprails.key("FR"), (droprails.VERSION,))
        with mock.patch.dict(os.environ, {"BNE_EU_ROAD_DETAILS": "off", "BNE_DROP_RAILS": "off"}):
            self.assertEqual(droprails.key("IT"), ())

    def test_grounded_low_masonry_replaces_steel_on_a_safe_ledge(self):
        walls, rails = self.place(steel=True)
        self.assertEqual(len(walls), 1)
        self.assertEqual(rails, [])
        wall = walls[0]
        self.assertEqual(wall["masonry"], "fieldstone")
        self.assertTrue(wall["parapet"])
        self.assertFalse((wall["concrete"] or wall["rock"]))
        self.assertTrue(np.allclose(wall["top"], ROAD_Z + droprails.STONE_HEIGHT_M))
        self.assertTrue((wall["foot"] < ROAD_Z).all())
        self.assertTrue(np.allclose(wall["base"][:, 1], -SPEC.width / 2 - droprails.STONE_OFF_M))
        self.assertTrue(np.allclose(wall["toward"], [0, 1]))

    def test_no_wall_on_flat_land_exposed_foot_or_fast_divided_roads(self):
        for elev in (cliff(below=0), cliff(y_edge=-4.0)):
            self.assertEqual(self.place(elev)[0], [])
        for road in (SPEC._replace(urban=True), SPEC._replace(cls="trunk"), SPEC._replace(link=True),
                     SPEC._replace(median=14), SPEC._replace(kmh=110)):
            self.assertEqual(self.place(road=road)[0], [])

    def test_mapped_barrier_and_masonry_exclude_inferred_runs(self):
        mapped = rows([("a", SPEC, line(), 0.0)], cliff())
        self.assertEqual(self.place(steel=True, mapped=mapped), ([], []))
        existing, _ = self.place()
        self.assertIn("masonry", existing[0])
        self.assertEqual(self.place(steel=True, walls=existing), ([], []))

    def test_mapped_wall_splits_only_an_overlapping_estimated_parapet(self):
        old = self.place()[0][0]
        surveyed = {k: v[30:50].copy() if isinstance(v, np.ndarray) else v for k, v in old.items()}
        for control in ({**surveyed, "foot": surveyed["foot"] + 3.0},
                        {**surveyed, "base": surveyed["base"] + [0.0, 1.0]}):
            self.assertIs(droprails.prefer_mapped_parapets([old], [control])[0], old)
        for control in ({**old, "parapet": False}, {**old, "parapet": False, "concrete": True}):
            self.assertIs(droprails.prefer_mapped_parapets([control], [surveyed])[0], control)
        kept = droprails.prefer_mapped_parapets([old], [surveyed])
        self.assertEqual(len(kept), 2)
        self.assertLessEqual(kept[0]["base"][-1, 0], surveyed["base"][0, 0])
        self.assertGreaterEqual(kept[1]["base"][0, 0], surveyed["base"][-1, 0])
        self.assertEqual(kept[0]["base"][0, 0], old["base"][0, 0])
        self.assertEqual(kept[1]["base"][-1, 0], old["base"][-1, 0])

    def test_driveway_and_bridge_open_the_entire_wall_footprint(self):
        driveway = (np.array([[100.0, -25.0], [100.0, 0.0]]), 2.0)
        deck = {"n": np.array([[210.0, -25.0], [210.0, 0.0]]), "w": 6.0}
        walls, _ = self.place(drives=[driveway], decks=[deck])
        self.assertEqual(len(walls), 3)
        for w in walls:
            x = w["base"][:, 0]
            for center, half_width in ((100, 2), (210, 3)):
                self.assertTrue(x.max() < center - half_width or x.min() > center + half_width)

    def test_seam_shares_endpoints_and_keeps_steel_outside_wall(self):
        def elev(la, lo):
            return np.where(la < np.where(lo < 170, -4.5, -4.0), ROAD_Z - 10, ROAD_Z)

        whole, steel = self.place(elev, steel=True)
        west, _ = self.place(elev, box=(-2000, -2000, 125, 2000), steel=True)
        east, _ = self.place(elev, box=(125, -2000, 2000, 2000), steel=True)
        self.assertEqual([len(w) for w in (whole, west, east)], [1, 1, 1])
        for key in ("base", "top", "foot", "toward", "thick"):
            self.assertTrue(np.allclose(west[0][key][-1], east[0][key][0]))
            self.assertTrue(np.allclose(np.concatenate([west[0][key], east[0][key][1:]]), whole[0][key]))
        first_post = min(r[1] for r in steel if r[0] == droprails.G_RAIL)
        self.assertLess(whole[0]["base"][-1, 0], first_post - droprails.MODULE_LENGTH_M / 2)


if __name__ == "__main__":
    unittest.main()
