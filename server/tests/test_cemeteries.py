"""Mapped cemeteries keep their bounds, paths and prop ownership."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np

import cemeteries
import countrybounds
import franceroads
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
        self.border = SimpleNamespace(codes_at=lambda points: ['FR'] * len(points))
        for setting in (patch.object(franceroads, 'ON', True),
                        patch.object(countrybounds, 'bundled', return_value=self.border)):
            setting.start()
            self.addCleanup(setting.stop)

    def test_layout_and_yaws_match_across_tile_cuts(self):
        def lay(tile):
            return cemeteries.layout(FRAME, tile, self.land, [], [], [], ground)

        whole = lay(AREA)
        left, right = lay((0., 0., 42., 70.)), lay((42., 0., 90., 70.))
        self.assertEqual(sorted(whole), sorted(left + right))
        self.assertGreater(len(whole), 200)
        self.assertEqual({r[0] for r in whole}, {*cemeteries.GRAVES, cemeteries.FENCE})
        for group, x, y, *_ in whole:
            if group == cemeteries.FENCE:
                self.assertLess(min(abs(x), abs(x - 90.), abs(y), abs(y - 70.)), .01)
                continue
            self.assertTrue(1.6 < x < 88.4 and 1.6 < y < 68.4)
            self.assertFalse(20. <= x <= 40. and 16.5 <= y <= 31.5)

    def test_footway_and_building_clearances_in_production_rows(self):
        path = feats('roads', [('a path', ((0., 46.), (90., 46.)),
                               {'class': 'footway', 'subclass': 'footway', 'tags': '{"highway":"footway"}'})],
                     mapgeom.LINE, FRAME)
        building = feats('buildings', [('shed', box(65., 31., 9., 6.), {})], mapgeom.POLYGON, FRAME)
        driveway = feats('roads', [('driveway', ((55., -10.), (55., 7.)),
                                   {'class': 'service', 'subclass': 'driveway',
                                    'tags': '{"highway":"service","service":"driveway"}'})], mapgeom.LINE, FRAME)
        md = FakeMD({'land_use': self.land[0][0], 'roads': mapgeom.concat(path, driveway), 'buildings': building})
        rows, _ = worldprops.tile_props(FRAME, 0, 0, md, lambda lat, lon: np.zeros_like(lat), ground=ground)
        graves = [r for r in rows if r[0] in cemeteries.GRAVES]
        self.assertGreater(len(graves), 200)
        panels = [r for r in rows if r[0] == cemeteries.FENCE]
        self.assertTrue(panels)
        self.assertFalse(any(abs(y - 46.) < 1.6 for _, _, y, *_ in panels))
        bottom = [x for _, x, y, *_ in panels if abs(y) < .01]
        self.assertGreater(min(abs(x - 55.) for x in bottom), 2.5)
        for _, x, y, z, *_ in graves:
            self.assertGreater(abs(y - 46.), 1.15)
            self.assertFalse(60.5 <= x <= 69.5 and 28. <= y <= 34.)
            self.assertAlmostEqual(z, ground(x, y), delta=.02)

    def test_mapped_wall_and_gate_keep_their_own_space(self):
        wall = feats('infrastructure', [('wall', ((0., 69.5), (90., 69.5)), {'class': 'wall'})],
                     mapgeom.LINE, FRAME)
        gate = feats('infrastructure', [('gate', (20., 0.), {'class': 'gate'})], mapgeom.POINT, FRAME)
        rows = cemeteries.layout(FRAME, (-1., -1., 91., 71.), self.land, [(wall, None), (gate, None)],
                                  [], [], ground)
        panels = [r for r in rows if r[0] == cemeteries.FENCE]
        self.assertGreater(len(panels), 70)
        self.assertFalse(any(y > 69. for _, _, y, *_ in panels))
        bottom = [x for _, x, y, *_ in panels if abs(y) < .01]
        self.assertTrue(bottom)
        self.assertGreater(min(abs(x - 20.) for x in bottom), cemeteries.ACCESS_M)
        self.assertLess(min(abs(x - 45.) for x in bottom), 1.1)

    def test_touching_parcels_share_one_perimeter_across_tiles(self):
        adjoining = cemetery(box(110., 35., 40., 70.), key='w124@2')
        areas = [*self.land, (adjoining, None)]

        def panels(tile, areas=areas):
            rows = cemeteries.layout(FRAME, tile, areas, [], [], [], ground)
            return sorted(r for r in rows if r[0] == cemeteries.FENCE)

        tile = (-1., -1., 131., 71.)
        whole = panels(tile)
        halves = panels((-1., -1., 90., 71.)) + panels((90., -1., 131., 71.))
        self.assertEqual(whole, sorted(halves))
        self.assertTrue(any(x > 115. for _, x, _, *_ in whole))
        self.assertFalse(any(abs(x - 90.) < .01 and .1 < y < 69.9 for _, x, y, *_ in whole))
        duplicate = cemetery(self.outline[::-1], self.hole[::-1], key='w125@2')
        self.assertEqual(panels(tile, [(duplicate, None), *areas]), whole)

    def test_overlapping_and_nested_parcels_leave_interior_clear(self):
        overlap = cemetery(box(96., 35., 32., 40.), key='w124@2')
        nested = cemetery(box(53., 39., 12., 14.), key='w125@2')
        areas = [*self.land, (overlap, None), (nested, None)]
        rows = cemeteries.layout(FRAME, (-1., -1., 114., 71.), areas, [], [], [], ground)
        panels = [(x, y) for g, x, y, *_ in rows if g == cemeteries.FENCE]
        self.assertTrue(any(x > 105. for x, _ in panels))
        self.assertFalse(any(46. < x < 60. and 31. < y < 47. for x, y in panels))
        self.assertFalse(any(abs(x - 90.) < .01 and 16. < y < 54. for x, y in panels))
        self.assertFalse(any(abs(x - 80.) < .01 and 16. < y < 54. for x, y in panels))
        self.assertTrue(any(abs(x - 90.) < .01 and 55. < y < 69. for x, y in panels))

    def test_mapped_cemetery_outline_can_be_the_wall(self):
        area = self.land[0][0]
        area.attrs['tags'] = np.array(['{"landuse":"cemetery","barrier":"wall"}'])
        rows = cemeteries.layout(FRAME, AREA, self.land, [], [], [], ground)
        self.assertEqual({row[0] for row in rows}, set(cemeteries.GRAVES))

    def test_perimeter_is_france_only_and_uses_terrain_support(self):
        def panels(terrain):
            rows = cemeteries.layout(FRAME, AREA, self.land, [], [], [], terrain)
            return [row for row in rows if row[0] == cemeteries.FENCE]

        level = panels(ground)
        self.assertTrue(level)
        self.assertTrue(any(len(row) > 8 for row in level))
        steep = panels(lambda x, y: 12. + np.asarray(x))
        self.assertTrue(steep)
        self.assertFalse(any(0.1 < x < 89.9 for _, x, _, *_ in steep))
        self.assertEqual(panels(lambda x, y: np.full(np.shape(x), np.nan)), [])
        self.border.codes_at = lambda points: ['FR'] * (len(points) - 1) + ['ES']
        self.assertEqual(panels(ground), [])
        self.border.codes_at = lambda points: [None] * len(points)
        self.assertEqual(panels(ground), [])

    def test_country_data_change_invalidates_warm_road_content(self):
        import blockworker
        import revisit
        import revisitpack

        key = geotiles.geobox(*geotiles.tile_of(FRAME.lat0, FRAME.lon0)).key
        with tempfile.TemporaryDirectory() as cache:
            with patch.object(revisit, 'ON', True), \
                    patch.object(countrybounds, 'signature', return_value='borders-before') as signature:
                def content_key():
                    return blockworker._geo_content_key(key, 15, True, False, False, False, 0., None, 'FR',
                                                        md=(), rules=(), cache_dir=cache)

                old_key = content_key()
                try:
                    self.assertTrue(revisit.store(cache, 'roadsg', old_key, {'cemetery': b'cached'}))
                    self.assertIsNotNone(revisit.load(cache, 'roadsg', old_key))
                    signature.return_value = 'borders-after'
                    self.assertNotEqual(old_key, content_key())
                    self.assertIsNone(revisit.load(cache, 'roadsg', content_key()))
                finally:
                    revisitpack.reset()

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
