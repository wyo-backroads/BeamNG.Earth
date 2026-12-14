"""Local protected widths and ownership at divided-road splits and merges."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import franceroads
import frmedians
import medians
from test_fr_link_medians import FRAME, flat
from test_fr_motorway_infrastructure import site
from test_medians import BOX, line, spec


def carriageway(width, direction, route='A1', ramp=False):
    sp = spec(width=width, lanes=1 if ramp else 2, d=direction, link=ramp)._replace(france=True)
    candidate = frmedians.CorridorSpec(*sp)
    candidate.refs = (route,)
    return candidate


def mixed(apart=9.2, mirror=1.):
    x = apart/2.*mirror
    return [('a', carriageway(14., 1), line(x), 2.), ('b', carriageway(9., -1), line(-x), 2.)]


def modules(paths, **options):
    return medians.modules(paths, BOX, country='FR', **options)


class BalancedMedians(unittest.TestCase):
    def setUp(self):
        index = SimpleNamespace(codes=['FR'], codes_at=lambda pts: ['FR'] * len(pts))
        self.enterContext(patch('countrybounds.bundled', return_value=index))
        self.enterContext(patch.object(franceroads, 'ON', True))
        self.enterContext(patch('euguardrails.enabled', return_value=True))

    def test_asymmetric_asphalt_against_both_painted_edges(self):
        for side in (-1., 1.):
            paths = mixed(mirror=side)
            self.assertEqual([franceroads.paint_layout(sp) for _, sp, *_ in paths], [(8., 2), (8., 2)])
            self.assertFalse(len(modules(paths, left_hand=side > 0.)))
            m = modules(paths, left_hand=side < 0.)
            self.assertGreater(len(m), 80)
            np.testing.assert_allclose(m[:, [2, 4]], 0., atol=.001)
            np.testing.assert_equal(m, modules(paths[::-1], left_hand=side < 0.))
            # Crossing the source split must not move a wall laterally by
            # half of a synthetic shoulder-width change.
            a, b = paths
            x = b[2][0, 0]
            split = [a, ('early', b[1], line(x, -400., -10.), 2.),
                     ('late', carriageway(14., -1), line(x, -10., 400.), 2.)]
            changed = modules(split, left_hand=side < 0.)
            np.testing.assert_allclose(changed[:, [2, 4]], 0., atol=.001)
            self.assertLess(np.diff(np.sort(changed[:, 3])).max(), 3.05)

    def test_marker_probe_reports_reserve_distinct_from_steel_spread(self):
        # 8.8 - 2*4 m running strips - 2*20 cm stripe margin leaves
        # 40 cm, too narrow for a 60 cm DBA. No physical row is emitted.
        near = mixed(8.8)
        self.assertFalse(len(modules(near)))
        probes = modules(near, marker_radius=.08)
        self.assertGreater(len(probes), 80)
        np.testing.assert_allclose(probes[:, 8], .4)
        np.testing.assert_allclose(probes[:, [2, 4]], 0.)
        self.assertFalse(len(modules(mixed(8.5), marker_radius=.08)))
        self.assertTrue((modules(mixed(), marker_radius=.08)[:, 8] >= .6).all())

    def test_pairwise_exclusion_survives_an_unrelated_compatible_peer(self):
        near = mixed()
        near[1][1].refs = ('A2',)
        peers = [('far-' + fid, sp, p + [80., 0., 0.], lon) for fid, sp, p, lon in near]
        for paths in (near, near+peers, peers+near):
            self.assertFalse(len(modules(paths)))
            self.assertFalse(len(modules(paths, marker_radius=.08)))
        near[1][1].refs = ('A1',)
        near[1][1].layer_id = 1
        near[0][1].layer_id = -1
        self.assertFalse(len(modules(near+peers)))

    def test_deck_ribbons_retain_route_evidence_across_width_changes(self):
        near = mixed()
        near[1][1].refs = ('A2',)
        ground, decks = [], []
        for fid, sp, p, lon in near:
            owner = frmedians.CorridorSpec(*sp._replace(median=9.2))
            owner.refs = sp.refs
            ground.append((fid, owner, p[:5], lon))
            decks.append((fid, spec(width=sp.width, lanes=2, d=sp.dir), p[:, :2], np.full(len(p), 9.), lon))
        self.assertFalse(len(modules(ground, decks=decks)))
        ground[1][1].refs = ('A1',)
        self.assertGreater(len(modules(ground, decks=decks)), 80)
        ground[1][1].restricted = True
        self.assertFalse(len(modules(ground, decks=decks)))

    def test_widening_checks_localised_base_width(self):
        import guardrails
        def build(distance):
            taper = [(.5, np.array([[distance, -160.], [distance, 160.]]))]
            rows = medians.tile_rows(FRAME, mixed(), BOX, flat, country='FR', widened=taper)
            return frmedians.localize(FRAME, rows, widened=taper)

        full, narrow = build(.82), build(.78)
        self.assertGreater(len(full), 80)
        self.assertEqual([r[1:6] for r in full], [r[1:6] for r in narrow])
        self.assertTrue(all(r[0] == guardrails.G_DBA and r[6] == .81 for r in full))
        self.assertTrue(all(r[0] == guardrails.G_JERSEY and r[6] == .88 for r in narrow))
        self.assertFalse(build(.74))
        with patch('euguardrails.enabled', return_value=False):
            self.assertTrue(all(r[0] == guardrails.G_JERSEY for r in build(.82)))

    def test_widened_taper_keeps_the_stock_end_and_checks_shifted_fillers(self):
        import guardrails
        rows = medians.tile_rows(FRAME, mixed(), BOX, flat, country='FR')
        end, filler = rows[0].copy(), rows[0].copy()
        end[0] = guardrails.G_JERSEY_END
        filler[1] += .01
        taper = [(.5, np.array([[.805, -165.], [.805, 165.]]))]
        result = frmedians.localize(FRAME, [end, filler], widened=taper)
        self.assertEqual([r[0] for r in result], [guardrails.G_DBA_END, guardrails.G_JERSEY])
        taper = [(.5, np.array([[.78, -165.], [.78, 165.]]))]
        self.assertEqual(frmedians.localize(FRAME, [end], widened=taper)[0][0], guardrails.G_JERSEY_END)

    def test_actual_deck_match_and_unsupported_transition(self):
        near = mixed()
        def pair(z):
            return [(fid, sp, p[:, :2], 9. + p[:, 1]*.02 + (z if fid == 'b' else 0.), lon)
                    for fid, sp, p, lon in near]
        m = modules([], decks=pair(.2))
        self.assertGreater(len(m), 80)
        np.testing.assert_allclose(m[:, 9], 9.1 + m[:, 3]*.02)
        self.assertFalse(len(modules([], decks=pair(1.2))))

    def test_outer_merge_keeps_its_pavement_and_never_opens_the_opposite_edge(self):
        def make(side):
            a, b = mixed(10.)
            ramp = carriageway(8.3, 1, ramp=True)
            paths = [('in', a[1], line(5., -400., 0.), 2.), ('out', a[1], line(5., 0., 400.), 2.), b,
                     ('ramp', ramp, np.array([[5., 0., 0.], [5.+side*14., 90., 0.]]), 2.)]
            frmedians._external_merges(paths)
            return paths
        outward = make(1.)
        self.assertEqual(outward[-1][1].external_join, 256)
        self.assertLess(np.diff(np.sort(modules(outward)[:, 3])).max(), 3.05)
        probes = modules(outward, marker_radius=.08)
        self.assertTrue(np.all(np.abs(probes[:, 3]) > 3.))
        inward = make(-1.)
        self.assertFalse(hasattr(inward[-1][1], 'external_join'))
        self.assertFalse(((modules(inward)[:, 3] > -3.) & (modules(inward)[:, 3] < 60.)).any())
        # A branch that turns back across the median cannot use the
        # outer-merge allowance once it is no longer outside.
        outward[-1][2][-1, 0] = -9.
        m = modules(outward)
        self.assertFalse(((m[:, 3] > 4.) & (m[:, 3] < 58.)).any())

    def test_verified_split_has_a_short_run_but_no_wall_in_pinched_throat(self):
        paths, seen = site()
        arms = []
        for (fid, sp, _, lon), side in zip(paths[:2], [-1., 1.]):
            # Two incoming/outgoing arms diverge after a short paired bend.
            xy = np.array([[-80., 0.], [-90., 3.2*side], [-105., 3.4*side],
                           [-110., 4.*side], [-130., 18.*side]])
            arms.append((fid, sp, np.c_[xy, np.zeros(len(xy))][::int(side)], lon))
        prepared, _ = frmedians.context([*arms, *paths[2:]], seen)
        def rows(paths, box=BOX):
            return medians.tile_rows(FRAME, paths, box, flat, country='FR')
        bars = rows(prepared)
        curve = np.asarray([r for r in bars if r[1] < -80.])
        self.assertGreaterEqual(len(curve), 4)
        self.assertTrue((curve[:, 1] < -89.).all())
        self.assertFalse([r for r in rows(arms) if r[1] < -80.])
        chunks = [r for y in (-128., 0.) for r in rows(prepared[::-1], (-128., y, 128., y+128.))]
        self.assertEqual(sorted(chunks), sorted(bars))
        # A separate pair in the same tile must retain its original
        # pitch, even with a confirmed split in the neighbourhood.
        other = [('link-' + name, carriageway(8.3, direction, ramp=True),
                  np.array([[-160., y, 0.], [160., y, 0.]]), 2.)
                 for name, direction, y in [('a', 1, 80.), ('b', -1, 86.5)]]
        nearby = [r for r in rows([*prepared, *other]) if r[2] > 70.]
        self.assertTrue(nearby)
        self.assertEqual(sorted(nearby), sorted(rows(other)))
