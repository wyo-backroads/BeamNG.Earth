"""Mapped stone walls (fences.stone_walls, GitHub #938): OSM's barrier=wall + wall=dry_stone drawn as stone solids
along the mapped line, cut where a road runs, each tile drawing its own part."""
import json
import os
import sys
import unittest
from collections import namedtuple

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import fences  # noqa: E402
import geodesy  # noqa: E402
import mapgeom  # noqa: E402
import roadmesh  # noqa: E402
from test_wallsolid import edge_counts  # noqa: E402

Spec = namedtuple("Spec", "width")
GROUND = 5.0


class StoneWallTest(unittest.TestCase):
    def setUp(self):
        self.frame = geodesy.EnuFrame(53.35, -6.26, 0.0)        # (Ireland)

    def line(self, tags, xy, cls="wall", fid="wall-1", level=None):
        xy = np.asarray(xy, np.float64)
        lat, lon, _ = self.frame.enu_to_geodetic(xy[:, 0], xy[:, 1], np.zeros(len(xy)))
        attrs = {"subtype": np.array(["barrier"]), "class": np.array([cls]), "tags": np.array([json.dumps(tags)])}
        if level is not None:
            attrs["level"] = np.array([level], np.float64)
        return mapgeom.Features(
            layer="infrastructure", ids=np.array([fid]), kind=np.array([mapgeom.LINE], np.uint8),
            part_off=np.array([0, 1], np.int64), ring_off=np.array([0, 1], np.int64),
            coord_off=np.array([0, len(xy)], np.int64), lonlat=np.column_stack((lon, lat)), attrs=attrs)

    def walls(self, feats, box=(0.0, 0.0, 100.0, 100.0), roads=(), **options):
        return fences.stone_walls(self.frame, lambda key: feats, box,
                                  lambda la, lo: np.full(np.shape(la), GROUND), roads=roads, **options)

    def point(self, xy, cls, subtype='barrier'):
        lat, lon, _ = self.frame.enu_to_geodetic(*xy, 0.)
        return mapgeom.Features(
            layer='infrastructure', ids=np.array(['opening-1']), kind=np.array([mapgeom.POINT], np.uint8),
            part_off=np.array([0, 1], np.int64), ring_off=np.array([0, 1], np.int64),
            coord_off=np.array([0, 1], np.int64), lonlat=np.array([[lon, lat]]),
            attrs={'subtype': np.array([subtype]), 'class': np.array([cls]), 'tags': np.array(['{}'])})

    def test_stone_wall_types(self):
        f = lambda tags, cls="wall": self.line(tags, [[0.0, 0.0], [10.0, 0.0]], cls=cls)  # noqa: E731
        self.assertEqual(fences.stone_height(f({"barrier": "wall", "wall": "dry_stone"}), 0), fences.STONE_H_M)
        self.assertEqual(fences.stone_height(f({"barrier": "wall", "material": "stone"}), 0), fences.STONE_H_M)
        self.assertEqual(fences.stone_height(f({"barrier": "wall", "wall": "dry_stone", "height": "1.6"}), 0), 1.6)
        # an implausible height= is the default's
        self.assertEqual(fences.stone_height(f({"barrier": "wall", "wall": "dry_stone", "height": "12"}), 0),
                         fences.STONE_H_M)
        self.assertIsNone(fences.stone_height(f({"barrier": "wall", "wall": "noise_barrier"}), 0))
        self.assertIsNone(fences.stone_height(f({"barrier": "wall", "wall": "brick"}), 0))
        self.assertIsNone(fences.stone_height(f({"barrier": "wall"}), 0))
        self.assertIsNone(fences.stone_height(f({"barrier": "fence", "material": "stone"}, cls="fence"), 0))

    def test_a_dry_stone_wall_stands_on_the_ground_along_its_line(self):
        got = self.walls(self.line({"barrier": "wall", "wall": "dry_stone"}, [[10.0, 50.0], [90.0, 50.0]]))
        self.assertEqual(len(got), 1)
        w = got[0]
        self.assertAlmostEqual(float(w["base"][:, 0].min()), 10.0, delta=0.01)
        self.assertAlmostEqual(float(w["base"][:, 0].max()), 90.0, delta=0.01)
        # the mapped line runs down its middle: the face half its thickness to one side, the back to the other
        mid = w["base"] - w["toward"] * (fences.STONE_THICK_M / 2)
        self.assertTrue(np.allclose(mid[:, 1], 50.0, atol=1e-6))
        self.assertTrue(np.allclose(w["top"], GROUND + fences.STONE_H_M, atol=0.01))
        self.assertTrue(np.allclose(w["foot"], GROUND - fences.STONE_FOOT_M, atol=0.01))
        self.assertTrue(w["parapet"] and not w["concrete"])

    def test_off_switch_and_other_walls(self):
        self.assertEqual(self.walls(self.line({"barrier": "wall", "wall": "brick"}, [[10.0, 50.0], [90.0, 50.0]])), [])
        old = fences.STONE_ON
        fences.STONE_ON = False
        try:
            self.assertEqual(self.walls(self.line({"barrier": "wall", "wall": "dry_stone"},
                                                  [[10.0, 50.0], [90.0, 50.0]])), [])
        finally:
            fences.STONE_ON = old

    def test_low_untyped_walls_use_regional_fieldstone(self):
        def wall(tags, cls='wall'):
            return self.line(tags, [[10., 50.], [90., 50.]], cls=cls)

        unknown = wall({'barrier': 'wall'})
        self.assertEqual(self.walls(unknown, country='US'), [])
        for country in ('FR', 'IT'):
            low, = self.walls(unknown, country=country)
            self.assertEqual(low['masonry'], 'fieldstone')
            np.testing.assert_allclose(low['top'], GROUND + fences.STONE_LOCAL_H_M, atol=.01)
        for tags in ({'material': 'brick'}, {'wall': 'noise_barrier'}, {'height': '2.4'}):
            self.assertEqual(self.walls(wall(tags), country='IT'), [])
        stone, = self.walls(wall({'material': 'cobblestone', 'barrier': 'retaining_wall'}, cls='retaining_wall'))
        self.assertEqual(stone['masonry'], 'fieldstone')

    def test_explicit_european_retaining_walls_can_use_a_terrain_fit(self):
        route = [[10., 50.], [90., 50.]]
        for cls, tags in (('retaining_wall', {'barrier': 'retaining_wall'}),
                          ('wall', {'barrier': 'wall', 'wall': 'retaining_wall'}),
                          ('wall', {'barrier': 'wall', 'wall': 'retaining'})):
            feat = self.line(tags, route, cls=cls)
            self.assertEqual(self.walls(feat, country='CA'), [])
            wall, = self.walls(feat, country='FR')
            np.testing.assert_allclose(wall['top'], GROUND + fences.STONE_RETAINING_H_M, atol=.01)

        for tags in ({'material': 'concrete'}, {'height': '3.2'}, {'layer': '-1'}, {'location': 'underground'}):
            with self.subTest(tags=tags):
                feat = self.line({'barrier': 'retaining_wall', **tags}, route, cls='retaining_wall', level=0.)
                self.assertFalse(self.walls(feat, country='FR'))
        for height in (None, '2'):
            tags = {'barrier': 'retaining_wall'}
            if height:
                tags['height'] = height
            feat = self.line(tags, route, cls='retaining_wall')

            def sloped(lat, lon):
                _, y, _ = self.frame.geodetic_to_enu(lat, lon, np.zeros(np.shape(lat)))
                return GROUND + 0.7 * (y - 50.)

            settled, = fences.stone_walls(self.frame, lambda _key: feat, (0., 0., 100., 100.), sloped, country='IT')
            np.testing.assert_allclose(settled['foot'], GROUND - .7 * fences.STONE_THICK_M / 2 - fences.STONE_FOOT_M,
                                       atol=.01)
            target = float(height) if height else 2 * fences.STONE_RETAINING_PROBE_M * .7 + .20
            np.testing.assert_allclose(settled['top'] - settled['foot'], target + fences.STONE_FOOT_M, atol=.01)

    def test_retaining_wall_keeps_gateway_and_road_clear(self):
        feat = self.line({'barrier': 'retaining_wall'}, [[10., 50.], [90., 50.]], cls='retaining_wall')
        road = ('road', Spec(6.), np.array([[50., 0., GROUND], [50., 100., GROUND]]), None)
        keep, = self.walls(mapgeom.concat(self.point((70., 50.), 'entrance', 'building'), feat), country='FR')
        self.assertGreater(keep['base'][-1, 0], 80.)
        gate = self.point((70., 50.), 'entrance')
        left, middle, right = self.walls(mapgeom.concat(gate, feat), roads=[road], country='FR')
        self.assertLess(left['base'][-1, 0], 47.)
        self.assertGreater(middle['base'][0, 0], 53.)
        self.assertLess(middle['base'][-1, 0], 70. - fences.STONE_GATE_GAP_M)
        self.assertGreater(right['base'][0, 0], 70. + fences.STONE_GATE_GAP_M)
        mesh = roadmesh.tunnel([], (0., 0., 0.), walls=[left, middle, right])
        self.assertTrue(all(n == 2 for n in edge_counts(mesh[0], mesh[1]).values()))

    def test_french_retaining_wall_follows_supported_bank_but_breaks_at_the_cliff(self):
        feature = self.line({'barrier': 'retaining_wall'}, [[10., 50.], [90., 50.]], cls='retaining_wall')

        def ground(lat, lon):
            x, y, _ = self.frame.geodetic_to_enu(lat, lon, np.zeros(np.shape(lat)))
            return GROUND + np.clip(2. * (x - 40.), 0., 8.) + .7 * (y - 50.)

        left, right = fences.stone_walls(self.frame, lambda key: feature, (0., 0., 100., 100.), ground, country='FR')
        self.assertLessEqual(left['base'][-1, 0], 40.01)
        self.assertGreaterEqual(right['base'][0, 0], 43.99)
        for wall, z in ((left, GROUND), (right, GROUND+8.)):
            crest = z + .7*fences.STONE_RETAINING_PROBE_M + fences.STONE_BANK_FREEBOARD_M
            np.testing.assert_allclose(wall['top'], crest, atol=.01)
            np.testing.assert_allclose(wall['foot'], z - .7*fences.STONE_THICK_M/2 - fences.STONE_FOOT_M, atol=.01)
        mesh = roadmesh.tunnel([], (0., 0., 0.), walls=[left, right])
        self.assertTrue(all(n == 2 for n in edge_counts(mesh[0], mesh[1]).values()))

    def test_french_stone_wall_avoids_low_decks_and_pier_footprints(self):
        feature = self.line({'barrier': 'wall', 'wall': 'dry_stone'}, [[10., 50.], [90., 50.]])

        def deck(z):
            return {'n': [[42., 27., z], [42., 70., z]], 'w': 6.}

        # A deck far above the wall leaves it intact, while its support does not.
        high = deck(18.)
        self.assertEqual(len(self.walls(feature, country='FR', decks=[high])), 1)
        pier = (42., 50., 0., 1., 16., 3., 6.)
        first, second = self.walls(feature, country='FR', decks=[high], piers=[pier])
        self.assertLess(first['base'][-1, 0], 40.)
        self.assertGreater(second['base'][0, 0], 44.)
        below, above = self.walls(feature, country='FR', decks=[deck(7.5)])
        self.assertLess(below['base'][-1, 0], 38.)
        self.assertGreater(above['base'][0, 0], 46.)

    def test_mapped_gates_break_the_physical_wall(self):
        wall = self.line({'barrier': 'wall'}, [[10., 50.], [90., 50.]])
        gate = self.point((42., 50.), 'gate')
        a, b = self.walls(mapgeom.concat(gate, wall), country='FR')
        self.assertLess(a['base'][-1, 0], 42. - fences.STONE_GATE_GAP_M)
        self.assertGreater(b['base'][0, 0], 42. + fences.STONE_GATE_GAP_M)

    def test_a_wall_on_a_bridge_is_left_out(self):
        for tags, level in (({"bridge": "yes"}, None), ({"layer": "1"}, None), ({}, 1.0)):
            feats = self.line(dict({"barrier": "wall", "wall": "dry_stone"}, **tags), [[10.0, 50.0], [90.0, 50.0]],
                              level=level)
            self.assertEqual(self.walls(feats), [], (tags, level))

    def test_a_road_through_the_wall_cuts_it(self):
        # a 6 m road across the wall at x = 50: the wall stops short of its edge on both sides
        road = ("road-1", Spec(6.0), np.array([[50.0, 0.0, GROUND], [50.0, 100.0, GROUND]]), None)
        got = self.walls(self.line({"barrier": "wall", "wall": "dry_stone"}, [[10.0, 50.0], [90.0, 50.0]]),
                         roads=[road])
        self.assertEqual(len(got), 2)
        gap = 3.0 + fences.STONE_ROAD_GAP_M
        for w in got:
            self.assertTrue((np.abs(w["base"][:, 0] - 50.0) >= gap - 1e-6).all())
        self.assertLess(min(abs(float(w["base"][:, 0][np.argmin(np.abs(w["base"][:, 0] - 50.0))]) - 50.0)
                            for w in got), gap + fences.STONE_STEP_M + 1e-6)

    def test_a_wall_across_two_tiles_is_drawn_once(self):
        feats = self.line({"barrier": "wall", "wall": "dry_stone"}, [[10.0, 50.0], [190.0, 50.0]])
        a = self.walls(feats, box=(0.0, 0.0, 100.0, 100.0))
        b = self.walls(feats, box=(100.0, 0.0, 200.0, 100.0))
        self.assertEqual((len(a), len(b)), (1, 1))
        self.assertAlmostEqual(float(a[0]["base"][-1, 0]), float(b[0]["base"][0, 0]), delta=1e-6)   # they meet
        self.assertLessEqual(float(a[0]["base"][-2, 0]), 100.0)
        self.assertGreaterEqual(float(b[0]["base"][1, 0]), 100.0)

    def test_wall_keeps_mapped_corners_and_texture_alignment_at_tile_join(self):
        wall = self.line({'wall': 'dry_stone'}, [[10., 40.], [99.7, 51.], [103.3, 60.], [120., 67.]])
        halo = []
        left, = self.walls(wall, box=(0., 0., 100., 100.), context_out=halo)
        right, = self.walls(wall, box=(100., 0., 200., 100.))
        self.assertGreater(halo[0]['base'][-1, 0], 103.)
        self.assertLess(halo[0]['base'][-1, 0], 106.)
        np.testing.assert_allclose(left['base'][-1], right['base'][0], atol=1e-6)
        self.assertAlmostEqual(left['uv_along'][-1], right['uv_along'][0], places=8)
        center = left['base'] - left['toward'] * fences.STONE_THICK_M / 2
        self.assertLess(np.linalg.norm(center - (99.7, 51.), axis=1).min(), 1e-6)

    def test_footing_follows_lower_terrain_between_vertices_at_tile_join(self):
        wall = self.line({'wall': 'dry_stone'}, [[10., 50.], [90., 50.]])

        def ground(xy):
            x, y = xy.T
            return 3. - .6 * ((abs(x - 30.5) < .04) & (y < 49.8))

        left, = self.walls(wall, box=(0., 0., 30.2, 100.), ground=ground)
        right, = self.walls(wall, box=(30.2, 0., 100., 100.), ground=ground)
        np.testing.assert_allclose(left["base"][-1], right["base"][0])
        self.assertAlmostEqual(float(left["foot"][-1]), float(right["foot"][0]), places=7)
        midpoint = (right["base"][0] + right["base"][1]) / 2. - (0., fences.STONE_THICK_M)
        self.assertLess(float(right["foot"][:2].mean()), ground(midpoint.reshape(1, 2))[0])
        np.testing.assert_allclose(right["top"], 3. + fences.STONE_H_M)

    def test_the_mesh_is_a_closed_stone_solid(self):
        got = self.walls(self.line({"barrier": "wall", "wall": "dry_stone"}, [[10.0, 50.0], [40.0, 60.0], [90.0, 40.0]]))
        mesh = roadmesh.tunnel([], (0.0, 0.0, 0.0), walls=got)
        P, T = np.asarray(mesh[0], np.float64), np.asarray(mesh[1])
        self.assertEqual([e for e, n in edge_counts(P, T).items() if n != 2], [], "open edges")
        self.assertEqual(set(np.asarray(mesh[4]).tolist()), {2}, "all stone")


if __name__ == "__main__":
    unittest.main()
