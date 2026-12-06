"""Playing surfaces have matching terrain grip and unobstructed vegetation tiles."""

import json
import unittest

import numpy as np

import blockworker
import genground
import geodesy
import heightmap
import mapgeom
import roadmesh
import sportlayouts
import sportsfields
import sportsgrade
import surface
import vegetation
from test_vegetation import FakeMapData, KEY


def feature(kind, parts, sport, *, cls='pitch', material=None, **tags):
    result = mapgeom.build('land_use', ['sport'], [(kind, parts)])
    result.attrs['class'] = np.array([cls])
    result.attrs['tags'] = np.array([json.dumps(dict(tags, sport=sport))])
    if material is not None:
        result.attrs['surface'] = np.array([material])
    return result


def rect(x0, y0, x1, y1):
    return np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)], np.float64)


class SportsGroundTest(unittest.TestCase):
    def setUp(self):
        self.frame = geodesy.EnuFrame(39.29, -76.58)
        x, y = np.meshgrid(np.arange(-80., 80.), np.arange(-80., 80.))
        self.lat, self.lon, _ = self.frame.enu_to_geodetic(x, y, 0.)
        self.base = np.full(x.shape, surface.GRASS, np.uint8)

    def degrees(self, points):
        lat, lon, _ = self.frame.enu_to_geodetic(*points.T, 0.)
        return np.column_stack((lon, lat))

    def test_ground_material_preserves_explicit_holes_and_other_areas(self):
        tennis = feature(mapgeom.POLYGON, [[self.degrees(rect(10., 10., 42., 28.)),
                                          self.degrees(rect(20., 16., 32., 24.))]], 'tennis')
        soccer = feature(mapgeom.POLYGON, [[self.degrees(rect(-65., -45., 40., 5.))]], 'soccer', material='grass')
        indoor = feature(mapgeom.POLYGON, [[self.degrees(rect(50., 10., 70., 30.))]], 'basketball', indoor='yes')
        out = surface.paint_sports(self.base, self.lat, self.lon, [tennis, soccer, indoor])
        self.assertEqual(out[92, 94], surface.ASPHALT)
        self.assertEqual(out[99, 104], surface.GRASS)
        self.assertEqual(out[60, 60], surface.GOLF_FAIRWAY)
        self.assertEqual(out[100, 140], surface.GRASS)

    def test_mapped_track_line_uses_its_width(self):
        route = feature(mapgeom.LINE, [[self.degrees(np.array([(-45., 10.), (45., 10.)]))]],
                        'athletics', cls='track', width='8 m')
        out = surface.paint_sports(self.base, self.lat, self.lon, [route])
        self.assertEqual(out[91, 80], surface.ASPHALT)
        self.assertEqual(out[97, 80], surface.GRASS)
        self.assertEqual(out[91, 143], surface.GRASS)

    def test_generic_and_beach_court_have_kind_defaults(self):
        bounds = [[self.degrees(rect(10., 10., 42., 28.))]]
        for sport, material, kind in [('multi', surface.GOLF_FAIRWAY, genground.TURF),
                                      ('beachvolleyball', surface.SAND, genground.BARE)]:
            pitch = feature(mapgeom.POLYGON, bounds, sport)
            out = surface.paint_sports(self.base, self.lat, self.lon, [pitch])
            self.assertEqual(out[100, 100], material)
            self.assertEqual(genground.polygon_kind('land_use', pitch, 0)[0], kind)

    def test_solid_oval_gives_the_infield_a_grass_surface(self):
        ring = sportlayouts.stadium(119., 57.)
        track = feature(mapgeom.POLYGON, [[self.degrees(ring)]], 'athletics', cls='track')
        out = surface.paint_sports(self.base, self.lat, self.lon, [track])
        self.assertEqual(out[80, 80], surface.GOLF_FAIRWAY)
        self.assertEqual(out[105, 80], surface.ASPHALT)
        photo = genground.polygons(self.frame, -80., -80., 160., 160, [('land_use', track)])[0:2]
        ids, kinds = photo
        self.assertEqual(kinds[ids[80, 80] - 1], genground.GRASS)
        self.assertEqual(kinds[ids[55, 80] - 1], genground.TARTAN)

    def test_procedural_crown_removed_from_pitch_nearby_tree_kept(self):
        md = FakeMapData()
        lon, lat = md.lonlat(100, 100)
        pitch = feature(mapgeom.POLYGON, [[rect(lon - .00018, lat - .00018, lon + .00018, lat + .00018)]], 'tennis')
        md.cd.layers['land_use'] = pitch
        result = vegetation.Vegetation(md).cell(KEY)
        trees = result.take(result.kind == vegetation.KIND_TREE)
        self.assertEqual(len(trees), 1, 'only the nearby street tree stays')
        self.assertGreater(abs(float(trees.lon[0]) - lon), .001)

    def test_terrain_paint_and_fixtures_follow_the_same_flat_platform(self):
        from types import SimpleNamespace

        class Maps:
            def cell(self, _key, layers, kind):
                return SimpleNamespace(layers={name: sports if name == 'land_use' else None for name in layers})

        specs = [('tennis', rect(-54., -13., -25., 4.), 'pitch'),
                 ('soccer', rect(-16., -37., 83., 31.), 'pitch'),
                 ('athletics', sportlayouts.stadium(104., 52.) + [0., 73.], 'track')]
        sports = mapgeom.build('land_use', [name for name, _, _ in specs],
                               [(mapgeom.POLYGON, [[self.degrees(ring)]]) for _, ring, _ in specs])
        sports.attrs['class'] = np.array([kind for _, _, kind in specs])
        sports.attrs['src_record'] = np.array([name for name, _, _ in specs])
        sports.attrs['tags'] = np.array([json.dumps({'sport': name}) for name, _, _ in specs])

        def slope(lat, lon):
            x, y, _ = self.frame.geodetic_to_enu(lat, lon, 0.)
            return 50. + .08 * x + .03 * y

        md = Maps()
        frame = self.frame
        dem = SimpleNamespace(sample=lambda la, lo, _zoom: slope(la, lo))
        size, q = 256, 1 / 32.
        extent = size * heightmap.SQUARE / 2.
        box = (-extent, -extent, extent, extent)
        info, post = blockworker._terrain_sports_and_pools(md, dem, frame, 0., 0., size, slope, q)
        self.assertEqual(len(info['sportPads']), len(specs))
        raw = heightmap.grid_u(frame, slope, size=size)
        flat = post(raw.copy(), {})
        field_axes = [(-40., -4.), (30., 0.), (0., 73.)]
        x, y = heightmap.sample_coords(0., 0., size)
        for fx, fy in field_axes:
            a = (x > fx - 5.) & (x < fx + 5.)
            b = (y > fy - 4.) & (y < fy + 4.)
            self.assertGreater(np.ptp(raw[np.ix_(b, a)]), .25)
            self.assertLess(np.ptp(flat[np.ix_(b, a)]), .003)
        np.testing.assert_array_equal(raw[0], flat[0])

        mapped = sportsgrade.mapped(md, frame, box, dem)
        drawn = sportsgrade.Grade(frame, mapped[2]).wrap(slope)
        np.testing.assert_array_equal(heightmap.quantise(flat, q),
                                      heightmap.quantise(heightmap.grid_u(frame, drawn, size=size), q))
        plan, gear, _ = blockworker._sports_tile(md, frame, box, slope, drawn, q, (), (), 'FR', (0., 0., 0.),
                                                mapped=mapped)
        mesh = blockworker._with_sports(None, plan, frame, frame, box, drawn, (0., 0., 0.), q)
        verts, faces, _, materials, ids = mesh
        outline = verts[faces[ids == materials.index(sportsfields.PAINT)]]
        under = roadmesh.drawn_ground(frame, drawn, outline[:, :, :2].reshape(-1, 2), q)
        np.testing.assert_array_less(np.full(len(under), .059), outline[:, :, 2].ravel() - under)
        self.assertIsNotNone(gear)

    def test_adjacent_courts_share_level_across_view_edges_and_anchors(self):
        from types import SimpleNamespace

        rings = [rect(start, -12., start + 28., 12.) for start in (0., 29., 58.)]
        stacked = mapgeom.build('land_use', [f'court-{i}' for i in range(len(rings))],
                                [(mapgeom.POLYGON, [[self.degrees(ring)]]) for ring in rings])
        stacked.attrs['src_record'] = np.array([f'court-{i}' for i in range(len(rings))])
        stacked.attrs['class'] = np.array(['pitch'] * len(rings))
        stacked.attrs['tags'] = np.full(len(rings), '{"sport":"tennis"}')
        md = SimpleNamespace(cell=lambda *_a, **kwargs: SimpleNamespace(layers={
            layer: stacked if layer == 'land_use' else None for layer in kwargs['layers']}))

        def slope(lat, lon):
            x, _, _ = self.frame.geodetic_to_enu(lat, lon, 0.)
            return 50. + .05 * x

        dem = SimpleNamespace(sample=lambda la, lo, _zoom: slope(la, lo))
        match = []
        for offset, bounds in ((0., (-8., -40., 16., 40.)), (63., (-4., -40., 29., 40.))):
            lat, lon, _ = self.frame.enu_to_geodetic(offset, 0., 0.)
            frame = geodesy.EnuFrame(lat, lon)
            fields, _infra, pads = sportsgrade.mapped(md, frame, bounds, dem)
            self.assertEqual(len(fields), 1)
            self.assertEqual(len({p[1] for p in pads}), 1)
            match.append(pads[0][1])
        self.assertEqual(match[0], match[1])

    def test_mapped_motor_road_clearance_keeps_the_overlapping_field_untouched(self):
        from types import SimpleNamespace
        import signplacement

        field = sportsfields._field('tennis', '', {}, [rect(-15., -9., 15., 9.)], False)
        pavement = signplacement.pavement([(3., np.array([(-30., 4.), (30., 4.)]))])
        dem = SimpleNamespace(sample=lambda la, lo, _zoom: np.full_like(la, 50.))
        self.assertEqual(sportsgrade.pads(self.frame, [field], dem, pavement), [])


if __name__ == '__main__':
    unittest.main()
