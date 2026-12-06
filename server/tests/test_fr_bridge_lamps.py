"""Deck lighting uses the rendered span and keeps genuine lower street lights."""

import json
import unittest
from unittest.mock import patch

import numpy as np

import bridgelamps
import busfurniture
import furniture
import geodesy
import mapgeom
import roads
import worldprops
from test_roads import rules
from test_worldprops import FakeMD, feats


FRAME = geodesy.EnuFrame(46.14248, 5.62064)
BOX = (0., 0., 240., 240.)


def _post(x, y, layer=None):
    row = ["streetlight", x, y, 5., 0., 1., 9., 0.]
    return row if layer is None else [*row, None, layer]


def _deck(fid, y, height, **style):
    return dict(deck=True, fid=fid, n=[[0., y, height], [240., y, height]], w=14., **style)


def _sources(fid, y, level, lit):
    prop = {"class": "motorway", "tags": json.dumps({"bridge": "yes", "layer": level}),
            "osm_lit": lit}
    road = feats("roads", [(fid, [[0., y], [240., y]], prop)], mapgeom.LINE, FRAME)
    road.rules["level"] = rules([(0, level)], "float")
    spec = roads.Spec(14., "paved", False, "motorway", True, dir=1)
    return fid, (road, 0, spec)


class FrenchBridgeLamps(unittest.TestCase):
    def test_two_decks_and_a_lower_crossing(self):
        upper = _deck("west", 100., 42.)
        other = _deck("east", 61., 31.)
        ground = [("local", roads.Spec(6., "paved", False, "secondary", False),
                   np.array([[40., 0., 5.], [40., 200., 5.]]), 0.)]
        under = _post(40., 97.)
        explicitly_lower = _post(48., 106., 0.)
        west_lamp = _post(91., 105.)
        east_lamp = _post(80., 55.)
        ground_rows, fitted = bridgelamps.plan(FRAME, BOX, [upper, other], ground,
                                               [under, explicitly_lower, west_lamp, east_lamp], {})
        self.assertEqual(ground_rows, [explicitly_lower, under])
        self.assertEqual(sorted(r[2:5] for r in fitted), [[53.83, 31., 90.], [107.17, 42., 270.]])
        self.assertEqual(west_lamp[3], 5.)
        # The deck's own collision plane must not reject the light or its emissive head.
        rendered = furniture.place(ground, [], BOX, decks=[(np.asarray(c["n"]), 7.) for c in [upper, other]],
                                   mapped_lamps=ground_rows, bridge_lamps=fitted)
        on_deck = [p for p in rendered if isinstance(p, furniture.DeckLampRow)]
        self.assertEqual(len(on_deck), 6)
        self.assertGreater(min(r[3] for r in on_deck if r[0] == furniture.G_LENS), 38.)
        keep = type("Keep", (), {"contains": lambda self, pts, gap: np.ones(len(pts), bool)})()
        with patch.object(busfurniture.bs, "ON", True), patch("busstationkeep.keepout", return_value=keep):
            remaining = busfurniture.drop_stock_lamps(rendered, FRAME, None, BOX)
        self.assertTrue(all(p in remaining for p in on_deck))
        self.assertFalse(any(r[0] == furniture.G_LAMP and r[3] < 30 for r in remaining))

    def test_explicit_lamp_level_selects_lower_stacked_deck(self):
        lower = _deck("ramp", 50., 22.)
        upper = _deck("main", 51., 65., ws=None, bk=None)
        sources = dict([_sources("ramp", 50., 1., "no"), _sources("main", 51., 2., "no")])
        base, fitted = bridgelamps.plan(FRAME, BOX, [upper, lower], [], [_post(50., 54., 1.)], sources)
        self.assertEqual(base, [])
        self.assertEqual([r[2:4] for r in fitted], [[57.17, 22.]])

    def test_lit_bridge_inference_is_kept_on_the_tapered_banked_deck(self):
        deck = _deck("lit", 100., 55., ws=[12., 16.], bk=[.02, .02])
        dark = _deck("dark", 50., 22.)
        src = dict([_sources("lit", 100., 1, "yes"), _sources("dark", 50., 1, "no")])
        base, fitted = bridgelamps.plan(FRAME, BOX, [deck, dark], [], [], src)
        self.assertFalse(base)
        self.assertGreater(len(fitted), 2)
        self.assertTrue(all(91.8 < r[2] < 93.9 and 54.83 < r[3] < 54.9 for r in fitted))
        # Solving each half of a tile must not introduce duplicate inferred posts at the cut.
        halves = [bridgelamps.plan(FRAME, (start, 0., end, 240.), [deck, dark], [], [], src)[1]
                  for start, end in ((0., 120.), (120., 240.))]
        self.assertEqual(halves[0] + halves[1], fitted)
        _, border = bridgelamps.plan(FRAME, BOX, [deck], [], [], src, in_country=lambda x, y: x < 120.)
        self.assertEqual(border, halves[0])

    def test_preserves_osm_lamp_mount_level_to_furniture(self):
        props = feats("infrastructure", [
            ("tagged", (30., 80.), {"class": "street_lamp", "src_record": "n9001@1",
                                     "tags": json.dumps({"highway": "street_lamp", "location": "on_bridge",
                                                         "layer": "2"})}),
        ], mapgeom.POINT, FRAME)
        seen = []
        worldprops.tile_props(FRAME, 0, 0, FakeMD({"infrastructure": props}), lambda lat, lon: np.full_like(lat, 5.),
                              lamps=seen)
        self.assertEqual([row[9] for row in seen], [2.])
        self.assertTrue(all(len(row) == 8 for row in furniture.place([], [], BOX, mapped_lamps=seen)))
