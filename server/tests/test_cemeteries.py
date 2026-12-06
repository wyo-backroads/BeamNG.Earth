"""Mapped cemeteries keep their bounds, paths and prop ownership."""

import json
from pathlib import Path
import unittest
import xml.etree.ElementTree as ET

import numpy as np

import cemeteries
import genground
import geotiles
import mapgeom
import worldprops
from test_worldprops import FakeMD, box, feats


FRAME = geotiles.WorldFrame(43.48522, -1.48400)
AREA = (0., 0., 90., 70.)


def ll(ring):
    lat, lon, _ = FRAME.enu_to_geodetic(*np.asarray(ring, dtype=float).T, 0.)
    return np.column_stack((lon, lat))


def cemetery(*rings, key='w123@4', indoor=False):
    f = mapgeom.build('land_use', np.array(['site']), [(mapgeom.POLYGON, [[ll(r) for r in rings]])])
    t = {'landuse': 'cemetery'}
    if indoor:
        t['location'] = 'indoor'
    f.attrs.update(src_record=np.array([key]), tags=np.array([json.dumps(t)]))
    f.attrs['class'] = np.array(['cemetery'])
    return f


def ground(x, y):
    return 12. + .015 * np.asarray(x)


class CemeteriesTest(unittest.TestCase):
    def setUp(self):
        self.outline = box(45., 35., 90., 70.)
        self.hole = box(30., 24., 20., 15.)[::-1]
        self.land = [(cemetery(self.outline, self.hole), None)]

    def test_layout_and_yaws_match_across_tile_cuts(self):
        def lay(tile):
            return cemeteries.layout(FRAME, tile, self.land, [], [], [], ground)

        whole = lay(AREA)
        left, right = lay((0., 0., 42., 70.)), lay((42., 0., 90., 70.))
        self.assertEqual(sorted(whole), sorted(left + right))
        self.assertGreater(len(whole), 200)
        self.assertEqual({r[0] for r in whole}, set(cemeteries.GRAVES))
        for _, x, y, *_ in whole:
            self.assertTrue(1.6 < x < 88.4 and 1.6 < y < 68.4)
            self.assertFalse(20. <= x <= 40. and 16.5 <= y <= 31.5)

    def test_footway_and_building_clearances_in_production_rows(self):
        path = feats('roads', [('a path', ((0., 46.), (90., 46.)),
                               {'class': 'footway', 'subclass': 'footway', 'tags': '{"highway":"footway"}'})],
                     mapgeom.LINE, FRAME)
        building = feats('buildings', [('shed', box(65., 31., 9., 6.), {})], mapgeom.POLYGON, FRAME)
        md = FakeMD({'land_use': self.land[0][0], 'roads': path, 'buildings': building})
        rows, _ = worldprops.tile_props(FRAME, 0, 0, md, lambda lat, lon: np.zeros_like(lat), ground=ground)
        graves = [r for r in rows if r[0] in cemeteries.GRAVES]
        self.assertGreater(len(graves), 200)
        for _, x, y, z, *_ in graves:
            self.assertGreater(abs(y - 46.), 1.15)
            self.assertFalse(60.5 <= x <= 69.5 and 28. <= y <= 34.)
            self.assertAlmostEqual(z, ground(x, y), delta=.02)

    def test_indoor_footprint_is_omitted_and_memorial_uses_its_original_site(self):
        self.assertEqual(cemeteries.layout(FRAME, AREA, [(cemetery(self.outline, indoor=True), None)],
                                          [], [], [], ground), [])
        mark = feats('infrastructure', [('obelisk', (52., 20.),
                                         {'class': 'memorial', 'tags': '{"historic":"memorial"}'})],
                     mapgeom.POINT, FRAME)
        rows = cemeteries.layout(FRAME, AREA, self.land, [(mark, None)], [], [], ground)
        found, = [row for row in rows if row[0] == cemeteries.MEMORIAL]
        self.assertEqual(found[1:4], [52., 20., 12.78])
        self.assertTrue(all(np.hypot(x - 52., y - 20.) >= 2.99 for g, x, y, *_ in rows
                            if g in cemeteries.GRAVES))

    def test_model_heights_match_the_placement_catalog(self):
        root = Path(__file__).resolve().parents[2]
        folder = root / 'mod/beamng_earth/levels/beamng_earth/art/shapes/beamngEarth/cemetery_props'
        ns = {'d': 'http://www.collada.org/2005/11/COLLADASchema'}
        for group, height in cemeteries.HEIGHT.items():
            model = ET.parse(folder / f'bne_{group}.dae')
            source = model.find('.//d:geometry/d:mesh/d:source/d:float_array', ns)
            positions = np.fromstring(source.text, sep=' ').reshape(-1, 3)
            self.assertAlmostEqual(float(np.ptp(positions[:, 2])), height, places=4)

    def test_physical_stones_replace_the_baked_pattern(self):
        f = self.land[0][0]
        self.assertEqual(genground.polygon_kind('land_use', f, 0), (genground.LAWN, 0))
        f.attrs['surface'] = np.array(['gravel'])
        self.assertEqual(genground.polygon_kind('land_use', f, 0), (genground.GRAVEL, 0))


if __name__ == '__main__':
    unittest.main()
