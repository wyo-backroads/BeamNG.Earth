"""Generated French roadsides against sampled final terrain, no map data needed."""
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import droprails
import euguardrails
import guardrails
import franceroads
import roads


BOX = (-100., -100., 100., 100.)
RURAL = roads.Spec(5., "paved", False, "unclassified", False)
ROAD = np.array([[-60., 0., 100.], [60., 0., 100.]])


def slope(xy):
    return 100. + .04 * xy[:, 0] - np.maximum(-xy[:, 1] - 5., 0.)


def run(near=None, sample=slope, box=BOX, stone=False, **kwargs):
    masonry = [] if stone else None
    near = near if near is not None else [("main", RURAL, ROAD)]
    with patch.object(franceroads, "ON", True), patch.dict(os.environ, {"BNE_DROP_RAILS": "off"}), \
            patch.object(euguardrails, "_french_stations", side_effect=lambda _, q: np.ones(len(q), bool)):
        rows = droprails.tile_rows(None, near, box, None, stone_out=masonry, french_verges=True,
                                   french_ground=sample, **kwargs)
    return rows, masonry


class FrenchDropTests(unittest.TestCase):
    def test_graded_shelf_only_where_steep_fall_continues(self):
        def shelf(p):
            return 100. - np.maximum(-p[:, 1] - 10.25, 0.)
        rows, walls = run(sample=shelf, stone=True)
        self.assertFalse(walls)
        self.assertGreater(len(rows), 40)
        self.assertTrue(all(r[2] < 0. and r[8] < -.99 for r in rows))
        self.assertFalse(run(sample=lambda p: 100. + np.abs(p[:, 1]))[0])
        self.assertFalse(run(sample=lambda p: 100. + p[:, 0] * .04)[0])
        self.assertFalse(run(sample=lambda p: np.where(np.abs(p[:, 0]) < 3., slope(p), 100.))[0])

    def test_narrow_ravine_keeps_six_metre_probe(self):
        def ravine(q):
            return np.where(np.abs(q[:, 1] + 9.2) < .5, 95., 100.)
        rows, _ = run(sample=ravine)
        self.assertGreater(len(rows), 40)
        self.assertTrue(all(r[2] < 0. for r in rows))

    def test_through_short_parts_and_tiles(self):
        parts = [(str(i), RURAL, np.array([[x, 0., 100.], [x+6., 0., 100.]]))
                 for i, x in enumerate(np.arange(-60., 60., 6.))]
        # Also reverse every other source part, preserving road identity on both sides.
        parts = [(fid, spec, p[::-1] if int(fid) % 2 else p) for fid, spec, p in parts]
        whole = run(parts)[0]
        halves = [run(parts, box=b)[0] for b in ((-100., -100., 0., 100.), (0., -100., 100., 100.))]
        self.assertEqual(sorted(whole), sorted(halves[0]+halves[1]))
        self.assertEqual(sorted(whole), sorted(run(parts[::-1])[0]))
        self.assertTrue(all(row[0] == 0 for row in whole))
        self.assertLessEqual(np.max(np.diff(sorted(row[1] for row in whole))), 2.86)
        self.assertGreater(len(whole), 39)

    def test_outer_bend_uses_outside_length_and_final_pavement_grade(self):
        a = np.linspace(0., np.pi, 25)
        p = np.c_[16. * np.cos(a), 16. * np.sin(a), np.zeros(len(a))]
        def verge(q):
            return 93. - np.maximum(np.linalg.norm(q, axis=1) - 21., 0.)
        rows, _ = run([("turn", RURAL, p)], sample=verge)
        r = np.asarray(rows)
        self.assertGreaterEqual(len(r), 21)
        self.assertTrue((np.linalg.norm(r[:, 1:3], axis=1) > 18.8).all())
        self.assertTrue(np.allclose(r[:, 3], 93.))
        join = r[:-1, 1:4] + 1.5*r[:-1, 8:11] - r[1:, 1:4] + 1.5*r[1:, 8:11]
        self.assertLess(np.linalg.norm(join, axis=1).max(), .35)

    def test_another_level_and_actual_openings(self):
        rows = run()[0]
        low = [[*r[:3], r[3]-5., *r[4:]] for r in rows]
        elevated = dict(n=ROAD + [0., -3.1, 8.], w=6.)
        lower = ("other", RURAL._replace(urban=True), ROAD + [0., -3.1, -7.])
        self.assertEqual(run([("main", RURAL, ROAD), lower], mapped=low, decks=[elevated])[0], rows)
        self.assertFalse(run(mapped=rows)[0])
        drive = np.array([[0., 0.], [0., -10.]])
        opened = run(drives=[(drive, 1.6)])[0]
        self.assertGreater(len(opened), 30)
        self.assertTrue(all(abs(r[1]) > 3.3 for r in opened))
        self.assertFalse(any(int(r[0]) in (guardrails.G_FR_START, guardrails.G_FR_END) for r in opened))

    def test_short_masonry_returns_respect_real_parapet_ends(self):
        base = np.array([[-11.2, -2.7], [13.26, -2.7]])
        wall = dict(base=base, foot=98.+base[:, 0]*.04, top=100.6+base[:, 0]*.04,
                    toward=np.array([[0., 1.], [0., 1.]]), thick=np.full(2, .45))
        _, walls = run(walls=[wall], stone=True)
        points = np.concatenate([w["base"] for w in walls])
        self.assertTrue((np.abs(points[:, 0]+11.2) < .01).any())
        self.assertTrue((np.abs(points[:, 0]-13.26) < .01).any())
        for w in walls:
            x = w["base"][:, 0]
            self.assertTrue(np.max(x) <= -11.19 or np.min(x) >= 13.25)
        low = dict(wall, foot=wall["foot"]-7., top=wall["top"]-7.)
        self.assertEqual(run(walls=[low])[0], run()[0])

    def test_steep_shoulder_uses_supported_stone_only(self):
        # A rough edge can reject a rigid steel post while still seating both
        # faces of the existing masonry model. A vertical lip seats neither.
        def shoulder(q, depth):
            return slope(q) - np.where((q[:, 1] < -2.8) & (np.abs(q[:, 0]) < 4.), depth, 0.)
        _, shallow = run(sample=lambda q: shoulder(q, .7), stone=True)
        _, deep = run(sample=lambda q: shoulder(q, 7.), stone=True)
        self.assertTrue(any(w["base"][:, 0].min() < 0. < w["base"][:, 0].max() for w in shallow))
        self.assertFalse(any(w["base"][:, 0].min() < 0. < w["base"][:, 0].max() for w in deep))

    def test_rural_through_road_and_opt_out(self):
        street = [("through", RURAL._replace(cls="residential", kmh=60.), ROAD)]
        self.assertTrue(run(street)[0])
        self.assertFalse(run([("town", RURAL._replace(urban=True), ROAD)])[0])
        with patch.object(franceroads, "ON", False), patch.dict(os.environ, {"BNE_DROP_RAILS": "off"}):
            rows = droprails.tile_rows(None, street, BOX, None, french_verges=True, french_ground=slope)
        self.assertFalse(rows)

    def test_tapers_only_replace_supported_approaches(self):
        def hazard(q):
            return np.where(np.abs(q[:, 0]) < 26., slope(q), 100. + .04*q[:, 0])
        rows = run(sample=hazard)[0]
        self.assertEqual(rows[0][0], guardrails.G_FR_START)
        self.assertEqual(rows[-1][0], guardrails.G_FR_END)
        self.assertTrue(all(r[0] == 0 for r in rows[1:-1]))
        def missing(q):
            return np.where(q[:, 1] < -2.8, 92., 100.)
        self.assertFalse(run(sample=missing)[0])
