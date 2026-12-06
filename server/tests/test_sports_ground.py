"""Playing surfaces have matching terrain grip and unobstructed vegetation tiles."""

import json
import unittest

import numpy as np

import genground
import geodesy
import mapgeom
import sportlayouts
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


if __name__ == '__main__':
    unittest.main()
