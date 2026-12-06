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

    def test_panel_uses_back_of_wide_sidewalk_and_one_owner_at_a_tile_seam(self):
        out = frposters.rows(FRAME, self.box, ROADS, [WALK], ground, self.pavement)
        row, = out
        self.assertIn(row[0], frposters.POSTERS)
        self.assertAlmostEqual(row[2], 7.23)
        self.assertAlmostEqual(row[3], 16.12)
        boxes = [(self.box[0], -20., self.x, 20.), (self.x, -20., self.box[2], 20.)]
        merged = [row for box in boxes for row in frposters.rows(FRAME, box, ROADS, [WALK], ground, self.pavement)]
        self.assertEqual(out, merged)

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
