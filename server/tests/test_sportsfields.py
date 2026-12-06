"""The sports scenery follows the anchor's terrain and owns fixtures once."""
import json
from pathlib import Path
import unittest
from types import SimpleNamespace

import numpy as np

import blockworker
import geodesy
import mapgeom
import sportsfields


def outline(x0, y0, x1, y1):
    return np.array(((x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)), np.float64)


def area(mesh):
    p, tri = mesh[:2]
    edges = p[tri, :2] - p[tri[:, 0], :2][:, None]
    return np.abs(edges[:, 1, 0] * edges[:, 2, 1] - edges[:, 1, 1] * edges[:, 2, 0]).sum() * .5


class SportsSceneryTest(unittest.TestCase):
    def setUp(self):
        self.frame = geodesy.EnuFrame(43.49, -1.48)
        self.bounds = (-40., -40., 40., 40.)

    def test_mapped_court_uses_content_and_skin_parts(self):
        court = outline(-18., -9., 18., 9.)
        lat, lon, _ = self.frame.enu_to_geodetic(*court.T, 0.)
        feats = mapgeom.build('land_use', ['court'], [(mapgeom.POLYGON, [[np.column_stack((lon, lat))]])])
        feats.attrs.update({'class': np.array(['pitch']), 'tags': np.array([json.dumps({'sport': 'tennis'})])})
        cell = SimpleNamespace(layers={'land_use': feats})
        data = SimpleNamespace(cells=lambda keys, *args: [cell] * len(keys))
        zero = lambda la, lo: np.zeros(np.shape(la))
        plan, gear, fences = blockworker._sports_tile(data, self.frame, self.bounds, zero, zero, None, (), (), 'FR',
                                                        (0., 0., 0.))
        self.assertIsNotNone(gear)
        self.assertGreater(len(fences), 6)
        full = blockworker._with_sports(None, plan, self.frame, self.frame, self.bounds, zero, (0., 0., 0.), None)
        self.assertIn(sportsfields.PAINT, full[3])
        left = (-40., -40., 0., 40.)
        right = (0., -40., 40., 40.)
        halves = [blockworker._with_sports(None, plan, self.frame, self.frame, box, zero, (0., 0., 0.), None)
                  for box in (left, right)]
        self.assertAlmostEqual(area(full), sum(map(area, halves)), places=5)
        self.assertTrue((halves[0][0][:, 0] <= 1.e-8).all())
        self.assertTrue((halves[1][0][:, 0] >= -1.e-8).all())

    def test_closed_mapped_track_leaves_infield_open(self):
        mapped = outline(-65., -24., 65., 24.)
        source = SimpleNamespace(sport='athletics', surface='tartan', tags={'lanes': '6'}, geometry=mapgeom.LINE,
                                 parts=[(mapped,)])
        field, = sportsfields.fields([source])
        self.assertIsNotNone(sportsfields.track_infield(field))
        p, tri, _, materials, idx = sportsfields.planar([field], (-70., -32., 70., 32.))
        self.assertIn(sportsfields.TRACK, materials)
        self.assertIn(sportsfields.PAINT, materials)
        centre = p[tri, :2].mean(1)
        self.assertFalse(((np.abs(centre[:, 1]) < 12.) & (np.abs(centre[:, 0]) < 50.)).any())
        self.assertTrue((idx >= 0).all())

    def test_sports_materials_reference_bundled_textures(self):
        mod = Path(__file__).resolve().parents[2] / 'mod'
        assets = mod / 'beamng_earth/levels/beamng_earth/art/shapes/beamngEarth'
        materials = json.loads((assets / 'sports.materials.json').read_text(encoding='utf-8'))
        textures = mod / 'texture_sources'
        manifest = json.loads((textures / 'textures.json').read_text(encoding='utf-8'))['textures']
        for name, material in materials.items():
            self.assertEqual(material['mapTo'], name)
            for usage, path in material['Stages'][0].items():
                if usage.endswith('Map'):
                    self.assertTrue((textures / manifest[path.lstrip('/')]['source']).is_file())


if __name__ == '__main__':
    unittest.main()
