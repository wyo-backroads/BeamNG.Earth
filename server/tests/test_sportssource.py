"""Sport footprints keep their original outlines across the provider's cell cuts."""

import json
import unittest

import numpy as np

import geodesy
import mapgeom
import signplacement
import sportssource


def rectangle(x0, y0, x1, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]], np.float64)


def feature(layer, geometry, parts, tags, *, clipped=False, key='w12001@2', cls='pitch', surface=''):
    feats = mapgeom.build(layer, np.array([layer]), [(geometry, parts)])
    feats.clipped = np.array([clipped])
    feats.attrs.update(cx=np.array([0.]), cy=np.array([0.]), src_record=np.array([key]),
                       surface=np.array([surface]), tags=np.array([json.dumps(tags)]))
    feats.attrs['class'] = np.array([cls])
    return feats


class SportsSourceTest(unittest.TestCase):
    def setUp(self):
        self.frame = geodesy.EnuFrame(0., 0.)
        self.box = (-90., -90., 90., 90.)

    def test_clipped_ring_rejoins_across_cells_and_preserves_hole(self):
        oval = [[rectangle(-.0004, -.0002, .0004, .0002), rectangle(-.0002, -.0001, .0002, .0001)[::-1]]]
        halves = [mapgeom.clip_polygon_parts(oval, box)[0] for box in ((-1., -1., 0., 1.), (0., -1., 1., 1.))]
        tables = [feature('land_use', mapgeom.POLYGON, part, {'leisure': 'track', 'sport': 'athletics'}, clipped=True)
                  for part in halves]
        self.assertEqual(sportssource.sites(self.frame, self.box, tables[:1]), [])
        a, = sportssource.sites(self.frame, self.box, tables)
        outer, hole = a.parts[0]
        self.assertEqual(a.sport, 'athletics')
        self.assertGreater(np.ptp(outer[:, 0]), 88.)
        self.assertTrue(signplacement.inside((0., 0.), hole))
        for ring in (outer, hole):
            opposite = np.roll(ring, -1, axis=0)
            self.assertFalse(np.any((np.abs(ring[:, 0]) < .001) & (np.abs(opposite[:, 0]) < .001)
                                    & (np.abs(ring[:, 1] - opposite[:, 1]) > .01)))

    def test_full_duplicate_preserves_mapped_sport_and_fence_tags(self):
        bounds = rectangle(-.00012, -.0001, .00012, .0001)
        base = {'leisure': 'pitch', 'sport': 'multi;basketball;handball'}
        half = feature('land_use', mapgeom.POLYGON, [[bounds[:3]]], base, clipped=True)
        full = feature('infrastructure', mapgeom.POLYGON, [[bounds]], {**base, 'barrier': 'fence'},
                       cls='fence', surface='recreation_paved')
        court, = sportssource.sites(self.frame, self.box, [half], [full])
        self.assertEqual(court.sports, ('basketball', 'handball'))
        self.assertEqual(court.surface, 'paved')
        self.assertEqual(court.tags['barrier'], 'fence')

    def test_indoor_courts_and_cycleways_are_excluded(self):
        polygon = [[rectangle(-.0001, -.0001, .0001, .0001)]]
        indoor = feature('land_use', mapgeom.POLYGON, polygon, {'sport': 'tennis', 'indoor': 'yes'})
        bike = feature('land_use', mapgeom.LINE, polygon, {'sport': 'cycling'}, cls='track')
        track = feature('land_use', mapgeom.LINE, polygon, {'sport': 'athletics', 'lanes': '6'}, cls='track')
        self.assertIsNone(sportssource.classify(indoor, 0))
        self.assertIsNone(sportssource.classify(bike, 0))
        a, = sportssource.sites(self.frame, self.box, [indoor, bike, track])
        self.assertEqual(a.geometry, mapgeom.LINE)
        self.assertAlmostEqual(sportssource.line_width(a.tags), 7.32)
        self.assertAlmostEqual(sportssource.line_width({'width': '8.5 m'}), 8.5)

    def test_landing_area_stays_open_without_a_court_or_white_perimeter(self):
        import genground
        import surface
        polygon = [[rectangle(-.0001, -.0001, .0001, .0001)]]
        field = feature('land_use', mapgeom.POLYGON, polygon, {'sport': 'free_flying', 'free_flying:site': 'landing'})
        self.assertEqual(len(list(sportssource.classifications(field))), 1, 'retain the vegetation mask')
        self.assertEqual(sportssource.sites(self.frame, self.box, [field]), [])
        self.assertEqual(genground.polygon_kind('land_use', field, 0), (genground.GRASS, 1))
        grid = np.linspace(-.0002, .0002, 41)
        lon, lat = np.meshgrid(grid, grid)
        soil = np.full(lon.shape, surface.FRENCH_CROP, np.uint8)
        self.assertEqual(surface.paint_sports(soil, lat, lon, [field])[20, 20], surface.GRASS)
        football = feature('land_use', mapgeom.POLYGON, polygon, {'sport': 'soccer'})
        self.assertEqual(genground.polygon_kind('land_use', football, 0), (genground.TURF, 1))
        self.assertEqual(len(sportssource.sites(self.frame, self.box, [football])), 1)


if __name__ == '__main__':
    unittest.main()
