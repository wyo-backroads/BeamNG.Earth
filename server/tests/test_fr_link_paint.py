"""French motorway link paint at forks and beside opposing ramps."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np

import franceroads as fr
import geodesy
import markings
import roadmesh
import roads
from test_fr_millau_paint import elevation
from test_france_roads import french_features, spec
from test_roads import flat, rules


class LinkPaintTest(TestCase):
    def setUp(self):
        self.enterContext(patch.object(fr, 'ON', True))
        self.enterContext(patch('euguardrails.enabled', return_value=True))
        self.frame = geodesy.EnuFrame(49.02127, 7.80967)
        self.link = spec(8.3, 'motorway', oneway=True, dir=1, link=True, lanes=1)

    def links(self, lines):
        f = french_features(lines, ['motorway']*len(lines), subclasses=[(i, 'link') for i in range(len(lines))])
        f.rules['oneway'] = rules([(i, 1) for i in range(len(lines))], 'float')
        f.attrs['osm_lanes'] = np.ones(len(lines), int)
        return f

    def strips(self, f, tile=0):
        return [(chunk['w'], np.asarray(chunk['n'])) for chunk in roads.build_tile(
            self.frame, tile, 0, [f], flat, country='FR') if chunk['m'] == fr.PAINT_MATERIAL and chunk['n']]

    def test_single_unlabelled_lane_does_not_count_the_shoulders(self):
        drive, count = fr.paint_layout(self.link._replace(lanes=None))
        self.assertEqual(count, 1)
        self.assertAlmostEqual(drive, 4.8)

    def test_both_median_edges_survive_opposing_shoulders_across_tiles(self):
        f = self.links([[(-50, 100), (550, 100)], [(550, 106), (-50, 106)]])
        for tile in (0, 1):
            visible = [p for w, p in self.strips(f, tile) if w > .2 and np.ptp(p[:, 0]) > 230]
            self.assertEqual(len(visible), 2)
            np.testing.assert_allclose(sorted(p[:, 1].mean() for p in visible), [102.4, 103.6], atol=.02)

    def test_final_ground_mesh_has_two_inner_edges_with_clear_space_between(self):
        f = self.links([[(-50, 100), (550, 100)], [(550, 106), (-50, 106)]])
        chunks = roads.build_tile(self.frame, 0, 0, [f], flat, country='FR')
        mesh = roadmesh.build(self.frame, chunks, flat, (0., 0., 0.), 0.,
                              clip=(0., 0., 256., 256.), follow=True, q=1.)
        triangles = mesh[0][mesh[1][mesh[4] == mesh[3].index(fr.PAINT_MATERIAL)]]
        for station in (5.235, 120.235, 250.235):
            for y, expected in ((102.4, 1), (103., 0), (103.6, 1)):
                self.assertEqual(len(elevation(triangles, [station, y])), expected, (station, y))

    def test_dash_phase_runs_across_both_abutments_without_changing_the_deck(self):
        f = french_features([[(10, 100), (210, 100)]], ['motorway'], flags=[(0, 'is_bridge', .235, .60)])
        f.rules['oneway'] = rules([(0, 1)], 'float')
        f.attrs['osm_lanes'] = np.array([2], int)

        def generate():
            return roads.build_tile(self.frame, 0, 0, [f], flat, country='FR')

        chunks = generate()
        ink = [c for c in chunks if c['m'] == fr.PAINT_MATERIAL and c['w'] == .15]
        self.assertTrue(any(c.get('fixed') for c in ink))
        np.testing.assert_allclose(sorted(c['n'][0][0] for c in ink), np.arange(10, 210, 13), atol=.02)
        with patch.object(fr, 'source_phase', return_value=0.):
            previous = generate()
        self.assertEqual([c for c in chunks if c.get('deck')], [c for c in previous if c.get('deck')])

    def test_only_the_verified_terminal_section_gets_a_divider(self):
        f = self.links([[(10, 100), (210, 100)]])
        source = [(0., .75, '1', {'lanes': '1'}), (.75, 1., '2', {'lanes': '2'})]
        self.assertFalse(any(w > .3 or w < .2 for w, p in self.strips(f)))
        with patch('frentrygantries.entry_lane_parts', return_value={0: source}):
            strips = self.strips(f)
            ink = [p for w, p in strips if w > .3]
            inner = next(p for w, p in strips if w == .22 and p[0, 1] > 100.)
            self.assertAlmostEqual(np.interp(45., inner[:, 0], inner[:, 1]), 102.4, delta=.02)
        self.assertTrue(ink)
        self.assertGreaterEqual(min(p[0, 0] for p in ink), 159.99)
        self.assertGreater(max(p[-1, 0] for p in ink), 198.)
        self.assertTrue(all(np.max(abs(p[:, 1] - 100.)) < .02 for p in ink))
        self.assertEqual(roads.road_specs(f)[0].lanes, 1)

    def test_tile_beyond_the_stem_still_gets_the_same_hatches_and_one_channel(self):
        f = self.links([[(-450, 100), (-120, 100)], [(-120, 100), (300, 100)], [(-120, 100), (300, 79)]])
        for tile in (-1, 0):
            strips = self.strips(f, tile)
            self.assertGreater(sum(w == .50 for w, _ in strips), 2)
            # The solid boundary replaces the outer dashed edge of the
            # straight branch. Do not paint two strips on top of one another.
            x = -12. if tile == -1 else 25.
            channels = [p for w, p in strips if w == .22 and np.max(abs(p[:, 1] - 97.6)) < .02
                        and p[0, 0] <= x <= p[-1, 0]]
            self.assertEqual(len(channels), 1)

    def test_signed_layout_participates_in_road_paint_cache(self):
        import blockworker
        def key():
            return blockworker._fr_road_paint_key(self.frame, (0., 0., 256., 256.), 'FR')
        current = key()
        with patch('frentrygantries.version', return_value='changed'):
            self.assertNotEqual(current, key())
        with patch('euguardrails.enabled', return_value=False):
            self.assertNotEqual(current, key())
        with patch.object(fr, 'ON', False):
            self.assertEqual(key(), ())

    def test_link_fork_has_one_supported_gore_in_each_direction(self):
        p = np.array([[0., 0., 0.], [160., 0., 0.]])
        for direction in (1, -1):
            road = self.link._replace(dir=direction)
            stem = ('stem', road, p - [160., 0., 0.], 3.)
            through = ('through', road, p, 3.)
            branch = ('branch', road, p - [[0., 0., 0.], [0., 24., 0.]], 3.)
            rows = [through, stem, branch]
            [(members, strokes)] = markings.french_gores(rows)
            self.assertEqual(set(members), {'branch', 'through'})
            self.assertTrue(any(kind == 'stripe' for kind, _, _ in strokes))
            paint = list(roads._french_gore_chunks(rows, (-5., -40., 160., 40.), lambda *_: None))
            hatches = [c for c in paint if c['w'] == .5]
            self.assertGreater(len(hatches), 2)
            self.assertEqual(len(hatches) % 2, 0)
            for a, b in zip(hatches[::2], hatches[1::2]):
                np.testing.assert_allclose(a['n'][-1], b['n'][0])
            self.assertEqual(markings.french_gores([through, branch]), [])
            high = (*branch[:2], branch[2] + [0., 0., 5.], 3.)
            self.assertEqual(markings.french_gores([through, stem, high]), [])
