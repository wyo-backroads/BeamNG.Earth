"""An outside lane may not move the median into the opposing carriageway."""
import unittest
from unittest.mock import patch

import numpy as np

import franceroads
import frmedians
import geodesy
import medians
from test_medians import BOX, line, spec
from test_france_roads import french_features


class AuxiliaryReserve(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(franceroads, 'ON', True))

    def plan(self, gap=9.6, reverse=False, measured=False, other_dir=-1):
        x = gap / 2
        def lane(count, direction):
            return frmedians.CorridorSpec(*spec(width=6.+4.*count, lanes=count, d=direction)._replace(france=True))
        turn = -1 if reverse else 1
        paths = [('wide', lane(3, turn), line(x, -220., 0.)[::turn], 0.),
                 ('narrow', lane(2, turn), line(x, 0., 220.)[::turn], 0.),
                 ('other', lane(2, other_dir), line(-x), 0.)]
        f = french_features([p[:, :2] for _, _, p, _ in paths], ['motorway'] * 3)
        f.attrs['osm_width'] = np.array([18. if measured else np.nan, np.nan, np.nan])
        originals = {fid: (f, i, sp) for i, (fid, sp, *_) in enumerate(paths)}
        selected = {}
        frmedians._outside_lane(paths, originals, selected)
        return paths, selected

    def test_inferred_outside_lane_keeps_both_through_lanes_across_join(self):
        for reverse in (False, True):
            with self.subTest(reverse=reverse):
                paths, selected = self.plan(reverse=reverse)
                self.assertEqual(set(selected), {'wide', 'narrow'})
                for fid, sp, p, _ in paths[:2]:
                    widths = np.where(p[:, 1] == 0., 16., sp.width)
                    paint = franceroads.paint(sp, p, ws=widths)
                    inside = [q for style, _, q in paint if style.get('side') == sp.dir]
                    self.assertEqual(len(inside), 1)
                    np.testing.assert_allclose(inside[0][:, 0], .8)
                    grid = [q for style, _, q in paint if style.get('kind') == 'lane']
                    self.assertTrue(any(np.allclose(q[:, 0], 4.8) for q in grid))
                    if fid == 'wide':
                        self.assertTrue(any(np.allclose(q[:, 0], 8.8) for q in grid))
                frame = geodesy.EnuFrame(47., 1.)
                rows = medians.tile_rows(frame, paths, BOX, None, country='FR', french_ground=lambda p: np.zeros(len(p)))
                self.assertGreater(len(rows), 80)
                np.testing.assert_allclose([r[1] for r in rows], 0., atol=.01)  # filler stagger

    def test_tile_containing_only_the_elevated_end_of_a_lane_section(self):
        paths, _ = self.plan()
        parts = [(fid+'~lanes00' if fid == 'wide' else fid, frmedians.CorridorSpec(*sp), p, lon)
                 for fid, sp, p, lon in paths]
        self.assertEqual(set(frmedians.deck_auxiliary(parts)), {'wide~lanes00', 'narrow'})
        decks = [(fid, sp, p[:, :2], np.full(len(p), 9.), lon) for fid, sp, p, lon in parts]
        bars = medians.modules([], BOX, country='FR', decks=decks)
        self.assertGreater(len(bars), 80)
        np.testing.assert_allclose(bars[:, 2], 0.)
        self.assertEqual(frmedians.deck_auxiliary(parts[:2]), {})
        # On a bridge, the outside lane may be added/removed at the
        # opposite end of the span from the two-arm through transition.
        for side in (-1., 1.):
            ramp = np.array([[4.8, 0., 0.], [4.8 + 10.*side, 50., 0.]])
            fork = [*parts, ('exit', spec(width=6., lanes=1)._replace(link=True), ramp, 0.)]
            self.assertEqual(bool(frmedians.deck_auxiliary(fork)), side > 0)

    def test_no_inference_on_an_independent_or_measured_layout(self):
        for args in [dict(measured=True), dict(other_dir=1), dict(gap=18.), dict(gap=8.5)]:
            with self.subTest(args=args):
                self.assertFalse(self.plan(**args)[1])

    def test_mixed_measured_widths_weight_the_wall_between_running_lanes(self):
        x = 5.6
        near = [('wide', frmedians.CorridorSpec(*spec(width=11.7, lanes=3)._replace(france=True)), line(x), 0.),
                ('other', frmedians.CorridorSpec(*spec(width=14., lanes=2, d=-1)._replace(france=True)), line(-x), 0.)]
        frmedians._outside_lane(near, {}, {})
        bars = medians.modules(near, BOX, country='FR')
        self.assertGreater(len(bars), 80)
        np.testing.assert_allclose(bars[:, 2], -.8)
