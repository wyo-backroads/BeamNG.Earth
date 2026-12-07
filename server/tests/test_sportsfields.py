"""The sports scenery follows the anchor's terrain and owns fixtures once."""
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np

import blockworker
import cdae
import geodesy
import geotiles
import mapgeom
import polygon
import sportlayouts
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

    def test_shared_courts_combine_playing_layouts_without_stacking_slabs(self):
        def site(key, sport, bounds):
            return SimpleNamespace(key=key, sport=sport, surface='', tags={}, geometry=mapgeom.POLYGON,
                                   parts=[(outline(*bounds),)])

        sites = [site('handball', 'handball', (-20.5, -10.3, 20.5, 10.3)),
                 site('hoops-west', 'basketball', (-17., -13., -2.5, 13.)),
                 site('hoops-east', 'basketball', (2.5, -13., 17., 13.)),
                 site('hoops-copy', 'basketball', (2.5, -13., 17., 13.)),
                 site('adjacent', 'handball', (-20.5, 17., 20.5, 37.6))]
        merged = sportsfields.fields(sites)
        self.assertEqual(len(merged), 2)
        shared, = [court for court in merged if abs(court.centre[1]) < .01]
        self.assertEqual(shared.sport, 'handball')
        self.assertCountEqual([prop['kind'] for prop in shared.layout.equipment],
                              ['handball_goal'] * 2 + ['basketball_hoop'] * 4)
        self.assertEqual(sum(mark.material == sportsfields.SHARED_PAINT for mark in shared.layout.lines), 30)

        p, tris, _, materials, ids = sportsfields.planar(merged, self.bounds)
        self.assertIn(sportsfields.PAINT, materials)
        self.assertIn(sportsfields.SHARED_PAINT, materials)
        self.assertAlmostEqual(area((p, tris[ids == materials.index(sportsfields.COURT)])),
                               41. * (26. + 20.6))
        order_reversed = sportsfields.fields(reversed(sites))
        for first, second in zip(merged, order_reversed):
            np.testing.assert_array_equal(first.outer, second.outer)

    def test_a_court_with_multiple_sports_has_one_surface(self):
        source = SimpleNamespace(sport='handball', sports=('handball', 'basketball'), surface='',
                                 tags={}, geometry=mapgeom.POLYGON,
                                 parts=[(outline(-20.5, -10.3, 20.5, 10.3),)])
        court, = sportsfields.fields([source])
        self.assertEqual(court.sport, 'handball')
        self.assertTrue(any(mark.material == sportsfields.SHARED_PAINT for mark in court.layout.lines))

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

    def test_mapped_track_preserves_infield_edge_and_paints_extra_sprint_lanes(self):
        outer = sportlayouts.stadium(178., 94.)
        # Space for eight sprint lanes on one straight, with six on the bends.
        outer[outer[:, 1] < 0., 1] *= 1.07
        inner = sportlayouts.stadium(178. - 14.64, 94. - 14.64)[::-1]
        field = sportsfields._field('athletics', 'tartan', {'lanes': '6', 'lanes:sprint': '8'},
                                    (outer, inner), False)
        self.assertIsNotNone(sportsfields.track_infield(field))
        lines = field.circuit[1]
        self.assertEqual(len(lines), 10)  # seven circuit edges, two sprint edges, one finish line
        for lane in lines[:7]:
            np.testing.assert_allclose(lane.points[0], lane.points[-1])
        self.assertTrue(all(len(lane.points) < len(lines[0].points) for lane in lines[7:9]))

        def ring_area(ring):
            x, y = ring.T
            return .5 * abs(x @ np.roll(y, -1) - y @ np.roll(x, -1))

        box = (-100., -60., 100., 60.)
        full = sportsfields.planar([field], box)
        points, faces, _, materials, idx = full
        track_faces = faces[idx == materials.index(sportsfields.TRACK)]
        self.assertAlmostEqual(area((points, track_faces)), ring_area(outer) - ring_area(inner), places=7)
        self.assertFalse(polygon.contains_points(inner, points[track_faces, :2].mean(1)).any())
        paint_faces = faces[idx == materials.index(sportsfields.PAINT)]
        self.assertGreater(len(paint_faces), 100)
        self.assertFalse(polygon.contains_points(inner, points[paint_faces, :2].mean(1)).any())
        ground = lambda xy: xy[:, 0] * .01
        origin = (0., 0., 0.)
        corners = sportsfields._box_quad(box)
        rendered = sportsfields.draw(full, self.frame, self.frame, origin, corners, ground)
        halves = [sportsfields.draw(full, self.frame, self.frame, origin, sportsfields._box_quad(half), ground)
                  for half in ((-100., -60., 0., 60.), (0., -60., 100., 60.))]
        self.assertAlmostEqual(area(rendered), sum(map(area, halves)), places=7)

    def test_soccer_and_futsal_goals_owned_at_both_end_lines(self):
        for sport, half_length, half_width in (('soccer', 55., 35.), ('futsal', 19., 12.)):
            with self.subTest(sport=sport):
                source = SimpleNamespace(sport=sport, surface='grass', tags={}, geometry=mapgeom.POLYGON,
                                         parts=[(outline(-half_length, -half_width, half_length, half_width),)])
                field, = sportsfields.fields([source])
                full_box = (-half_length, -half_width, half_length, half_width)
                ground = lambda xy: xy[:, 1] * .025
                full = sportsfields.equipment([field], full_box, ground, (0., 0., 0.))
                total = 0
                for direction in (-1., 1.):
                    x0, x1 = sorted((0., direction * half_length))
                    gear = sportsfields.equipment([field], (x0, -half_width, x1, half_width), ground, (0., 0., 0.))
                    station = gear[0][:, 0] * direction
                    self.assertGreater(station.min(), field.layout.length / 2. - .1)
                    self.assertGreater(station.max(), field.layout.length / 2. + .6)
                    total += len(gear[1])
                self.assertEqual(total, len(full[1]))

    def test_goal_equipment_is_written_as_resident_visual_and_lean_collision(self):
        tile = geotiles.geobox(*geotiles.tile_of(43.49, -1.48))
        source = SimpleNamespace(sport='soccer', surface='grass', tags={}, geometry=mapgeom.POLYGON,
                                 parts=[(outline(-55., -35., 55., 35.),)])
        collider_boxes = []
        gear = sportsfields.equipment(sportsfields.fields([source]), tile.box, lambda xy: np.full(len(xy), 8.),
                                      (*tile.box[:2], 0.), collider_boxes=collider_boxes)
        parts = SimpleNamespace(chunks=[], ctx=[], walks_raw=[], dmesh=None, bld=None, props=None, wires=None,
                                park=None, tmesh=None, fuel=None, rmesh=None, guardrail_rows=None, garage_sound=(),
                                wells=[], sports_gear=(gear, collider_boxes))
        with tempfile.TemporaryDirectory() as folder:
            path, _, info = blockworker._write_geo_content(folder, '/v', tile, parts)
            data = json.loads(Path(folder, Path(path).name).read_text())
            self.assertNotIn('tunnel', data)
            self.assertFalse(info['parts']['sports']['col'])
            self.assertTrue(info['parts']['sportscol']['col'])
            left, right = data['colliders']['sportscol']
            self.assertLess(left[3], -52.)
            self.assertGreater(right[0], 52.)
            self.assertLess(right[3] - right[0], 2.5)
            self.assertLess(right[2], 8.)
            self.assertGreater(right[5], 10.4)
            visual = cdae.read(Path(folder, Path(data['sports']['shape']).name))
            rigid = cdae.read(Path(folder, Path(data['sportscol']['shape']).name))
            self.assertEqual({m['name'] for m in visual['materials']}, {'bne_steel_white', 'bne_fr_fence_mat_white'})
            self.assertEqual({m['name'] for m in rigid['materials']}, {'bne_steel_white'})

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
