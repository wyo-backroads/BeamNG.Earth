"""Historic street lamps retain the underlying station and lighting rules."""
import json
from pathlib import Path
import sys
import unittest

import numpy as np

import frornatelamps
import furniture
import geodesy
import poleprofiles
import roads
from test_furniture import road


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
import build_fr_ornate_lamps as assets


class OrnateLampTest(unittest.TestCase):
    def setUp(self):
        self.frame = geodesy.EnuFrame(48.861, 2.336)
        self.road = road('boulevard', 'secondary', True, width=12.)
        self.side = 1 if furniture._h01(self.road[0], 'side') < .5 else -1
        self.box = (0., 0., 512., 256.)

    def walk(self, width):
        return {'fid': self.road[0], 'pts': roads.offset_polyline(self.road[2], self.side * (6. + width / 2.)),
                'side': self.side, 'w': width, 'caps': (False, False)}

    def place(self, walks, *, box=None, frame=None, lines=(), **opts):
        return furniture.place([self.road, *lines], walks, box or self.box, buried=1., country='FR',
                               pole_profile=poleprofiles.FR_KIT, pole_frame=frame or self.frame, **opts)

    def test_boulevards_replace_lamps_at_the_same_owned_stations(self):
        walk = self.walk(3.2)
        rows = self.place([walk])
        posts = [row for row in rows if row[0] == frornatelamps.GROUP]
        self.assertGreater(len(posts), 5)
        lenses = [row for row in rows if row[0] == 'fr_lantern_light']
        self.assertEqual(len(posts), len(lenses))
        for post, lens in zip(posts, lenses):
            self.assertEqual(post[1:3], lens[1:3])
            self.assertAlmostEqual(lens[3] - post[3], frornatelamps.HEAD[2] - furniture.LENS_DROP_M, places=2)
        split = (self.place([walk], box=(0., 0., 256., 256.)) + self.place([walk], box=(256., 0., 512., 256.)))
        self.assertEqual(sorted(rows), sorted(split))
        lyon = self.place([walk], frame=geodesy.EnuFrame(45.7604, 4.8328))
        self.assertTrue(any(row[0] == frornatelamps.GROUP for row in lyon))

    def test_ornate_lamps_stay_on_wide_sidewalks_in_the_city_core(self):
        wide = self.walk(3.2)
        rural = geodesy.EnuFrame(48.8, 3.9)
        for rows in (self.place([self.walk(1.8)]), self.place([wide], frame=rural),
                     self.place([{**wide, 'median': True}]),
                     self.place([wide], lighting={self.road[0]: 'no'}), self.place([])):
            self.assertFalse(any(row[0] == frornatelamps.GROUP for row in rows))

    def test_mapped_posts_keep_position_and_explicit_colour(self):
        walk = self.walk(3.2)
        curb_y = 50. + self.side*6.6
        standard = ['streetlight', 100., curb_y, .15, 0., 1., 9., 0., 'white']
        pedestrian = ['streetlight_pedestrian', 125., 73., .15, 0., 1., 3.48, 0., 'yellow']
        mast = ['streetlight_high_mast', 145., 73., .15, 0., 1., 18.03, 0., None]
        rows = self.place([walk], mapped_lamps=[standard, pedestrian, mast])
        by_at = {(row[0], row[1], row[2]): row for row in rows}
        self.assertEqual(by_at[(frornatelamps.GROUP, *standard[1:3])][3], standard[3])
        self.assertEqual(by_at[(frornatelamps.GROUP, *pedestrian[1:3])][6], pedestrian[6])
        self.assertIn(('lamplens_white', *standard[1:3]), by_at)
        self.assertIn(('lamplens_yellow', *pedestrian[1:3]), by_at)
        self.assertEqual(by_at[(mast[0], *mast[1:3])], mast[:8])

    def test_swept_lantern_is_filtered_by_a_crossing_carriageway(self):
        walk = self.walk(3.2)
        target = next(row for row in self.place([walk]) if row[0] == frornatelamps.GROUP)
        crossing = ('crossing', roads.Spec(8., 'paved', False, 'service', False),
                    np.array([[target[1], -500., 0.], [target[1], 500., 0.]]), 0.)
        rows = self.place([walk], lines=[crossing])
        self.assertTrue(any(row[0] == frornatelamps.GROUP for row in rows))
        self.assertFalse(any(row[1:3] == target[1:3] and row[0] in
                             (frornatelamps.GROUP, 'fr_lantern_light', furniture.G_GLOW) for row in rows))

    def test_export_and_collision_envelope(self):
        materials = json.loads((assets.OUT / 'main.materials.json').read_text())
        self.assertTrue((assets.OUT / (assets.NAME + '.dae')).exists())
        self.assertIn(assets.GLASS, materials)
        counts = []
        for detail in range(3):
            mesh = assets.model(detail)
            points = np.asarray(mesh.p)
            self.assertAlmostEqual(points[:, 2].max(), frornatelamps.HEIGHT)
            triangles = np.asarray([tri for elements in mesh.tri.values() for tri in elements])
            a, b, c = points[triangles].transpose(1, 0, 2)
            self.assertTrue(np.all(np.linalg.norm(np.cross(b-a, c-a), axis=1) > 1e-9))
            self.assertTrue(set(mesh.tri) <= set(materials))
            counts.append(len(triangles))
        self.assertEqual(counts, sorted(counts, reverse=True))
        col = np.asarray(assets.collision().p)
        self.assertTrue(all(any(np.all(p >= box[:3]) and np.all(p <= box[3:])
                                for box in frornatelamps.BOXES) for p in col))


if __name__ == '__main__':
    unittest.main()
