import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from xml.etree import ElementTree

import numpy as np

import frposters
import geodesy
import signplacement


FRAME = geodesy.EnuFrame(43.48725, -1.48086)
ROAD = np.array([[-425., 0., 16.], [425., 0., 16.]])
SPEC = SimpleNamespace(urban=True, width=10., cls='primary', kind='paved', link=False)
ROADS = [('d810', SPEC, ROAD, None)]
WALK = {'pts': [[-425., 6.25, 16.], [425., 6.25, 16.]], 'w': 2.5, 'side': 1, 'height': .12}


def ground(points):
    return np.full(len(points), 16.)


class TownPosterTest(unittest.TestCase):
    def setUp(self):
        stations = list(frposters._stations(FRAME, ROADS[0][0], ROAD[:, :2], (-100., -20., 400., 20.)))
        self.x = min(stations, key=lambda station: abs(station[0][0]))[0][0]
        self.box = (self.x-55., -20., self.x+55., 20.)
        self.pavement = signplacement.pavement([(5., ROAD)])

    def test_panel_faces_traffic_from_the_back_of_a_sidewalk_and_has_one_tile_owner(self):
        out = frposters.rows(FRAME, self.box, ROADS, [WALK], ground, self.pavement)
        row, = out
        self.assertIn(row[0], frposters.POSTERS)
        self.assertAlmostEqual(row[2], 7.28)
        self.assertAlmostEqual(row[3], 16.12)
        self.assertEqual(row[4], 90.)
        boxes = [(self.box[0], -20., self.x, 20.), (self.x, -20., self.box[2], 20.)]
        merged = [row for box in boxes for row in frposters.rows(FRAME, box, ROADS, [WALK], ground, self.pavement)]
        self.assertEqual(out, merged)

    def test_diagonal_panel_faces_follow_the_actual_road(self):
        angle = np.deg2rad(35.)
        rotation = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
        road = ROAD.copy()
        road[:, :2] = road[:, :2] @ rotation
        walk_points = np.array(WALK['pts'])
        walk_points[:, :2] = walk_points[:, :2] @ rotation
        walk = dict(WALK, pts=walk_points)
        box = (-100., -100., 100., 100.)
        row, = frposters.rows(FRAME, box, [('d810', SPEC, road, None)], [walk], ground,
                               signplacement.pavement([(5., road)]))
        yaw = np.deg2rad(row[4])
        artwork_normal = np.array([-np.sin(yaw), np.cos(yaw)])
        self.assertAlmostEqual(abs(artwork_normal @ rotation[0]), 1.)

    def test_panel_checks_its_rotated_width_and_keeps_walkway_clear(self):
        x = self.x
        behind = signplacement.Context([[(x-.4, 7.7), (x+.4, 7.7), (x+.4, 8.), (x-.4, 8.)]])
        self.assertEqual(frposters.rows(FRAME, self.box, ROADS, [WALK], ground, self.pavement, behind), [])
        rear_road = ROAD + np.array([0., 8.25, 0.])
        pavement = signplacement.pavement([(5., ROAD), (.5, rear_road)])
        self.assertEqual(frposters.rows(FRAME, self.box, ROADS, [WALK], ground, pavement), [])
        narrow = dict(WALK, w=2.4, pts=[[p, 6.2, z] for p, _, z in WALK['pts']])
        self.assertEqual(frposters.rows(FRAME, self.box, ROADS, [narrow], ground, self.pavement), [])
        wider = dict(WALK, w=3.4, pts=[[p, 6.7, z] for p, _, z in WALK['pts']])
        row, = frposters.rows(FRAME, self.box, ROADS, [wider], ground, self.pavement)
        self.assertGreaterEqual(row[2] - frposters.HALF_WIDTH - 5., frposters.WALKWAY)
        self.assertLess(row[2] + frposters.HALF_WIDTH, 8.4)

    def test_panel_keeps_out_of_narrow_walks_driveways_and_passage_blockers(self):
        narrow = dict(WALK, w=1.6)
        driveway = dict(WALK, drives=[(self.x+424., self.x+426.)])
        for walk in (narrow, driveway):
            self.assertEqual(frposters.rows(FRAME, self.box, ROADS, [walk], ground, self.pavement), [])
        x = self.x
        obstacle = signplacement.Context([[(x-1., 5.7), (x+1., 5.7), (x+1., 6.1), (x-1., 6.1)]])
        self.assertEqual(frposters.rows(FRAME, self.box, ROADS, [WALK], ground, self.pavement, obstacle), [])
        rural = SimpleNamespace(**{**vars(SPEC), 'urban': False})
        self.assertEqual(frposters.rows(FRAME, self.box, [('d810', rural, ROAD, None)],
                                       [WALK], ground, self.pavement), [])

    def test_arterial_station_retries_a_driveway_and_keeps_the_next_ad(self):
        limit = self.x + frposters.SPACING_M + 36.
        box = (self.x-36., -45., limit, 45.)
        driveway = self.x + 425.
        walk = dict(WALK, drives=[(driveway-1., driveway+1.)])
        first, second = frposters.rows(FRAME, box, ROADS, [walk], ground, self.pavement)
        self.assertAlmostEqual(abs(first[1]-self.x), 8., places=2)
        self.assertAlmostEqual(second[1]-self.x, frposters.SPACING_M, delta=1.5)
        self.assertEqual(first[0], frposters.rows(FRAME, box, ROADS, [WALK], ground, self.pavement)[0][0])
        self.assertLess(second[1]-first[1], 180.)

    def test_all_artwork_can_spawn_on_either_side_of_the_street(self):
        opposite = dict(WALK, pts=[[x, -y, z] for x, y, z in WALK['pts']], side=-1)
        by_side = {1: set(), -1: set()}
        for way in range(810, 842):
            road = [(f'w{way}', SPEC, ROAD, None)]
            for at, _, _ in frposters._stations(FRAME, road[0][0], ROAD[:, :2], (-350., -20., 350., 20.)):
                box = (at[0]-30., -20., at[0]+30., 20.)
                row, = frposters.rows(FRAME, box, road, [WALK, opposite], ground, self.pavement)
                side = 1 if row[2] > 0 else -1
                self.assertEqual(row[4], 90. if side == 1 else 270.)
                by_side[side].add(row[0])
        self.assertEqual(by_side, {side: set(frposters.POSTERS) for side in by_side})

    def test_every_poster_has_a_registered_asset_and_an_installable_texture(self):
        root = Path(__file__).resolve().parents[2] / 'mod'
        folder = 'levels/beamng_earth/art/shapes/beamngEarth/fr_posters/'
        manifest = json.loads((root / 'texture_sources/textures.json').read_text())['textures']
        materials = json.loads((root / 'beamng_earth' / folder / 'posters.materials.json').read_text())
        lua = (root / 'beamng_earth/lua/ge/extensions/beamngEarth/trees.lua').read_text()
        ns = {'c': 'http://www.collada.org/2005/11/COLLADASchema'}
        for group in frposters.POSTERS:
            poster = group.removeprefix('fr_poster_')
            path = folder + poster + '.color.dds'
            self.assertTrue((root / 'texture_sources' / manifest[path]['source']).is_file())
            self.assertEqual(materials[f'bne_{group}_ink']['Stages'][0]['baseColorMap'], '/' + path)
            self.assertIn(f"'{poster}'", lua)
            model = ElementTree.parse(root / 'beamng_earth' / folder / f'bne_{group}.dae')
            self.assertEqual(len(model.findall('.//c:geometry', ns)), 3)


if __name__ == '__main__':
    unittest.main()
