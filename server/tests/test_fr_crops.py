"""Regional modelled crops fit only unlabelled, open mapped fields."""
import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import frcrops
import genground
import geodesy
import mapgeom
import vegetation as veg


class FrenchCropTests(unittest.TestCase):
    def test_only_empty_field_gets_new_stands_and_road_buffer(self):
        frame = geodesy.EnuFrame(50.71494, 2.17982)

        def polygon(x0, y0, x1, y1):
            x = [x0, x1, x1, x0, x0]
            y = [y0, y0, y1, y1, y0]
            lat, lon, _ = frame.enu_to_geodetic(np.asarray(x), np.asarray(y), 0.)
            return np.column_stack((lon, lat))

        f = mapgeom.build('land_use', np.array(['untyped', 'mapped-crop', 'vines']), [
            (mapgeom.POLYGON, [[polygon(-220, -150, -15, 150)]]),
            (mapgeom.POLYGON, [[polygon(0, -150, 95, 150)]]),
            (mapgeom.POLYGON, [[polygon(100, -150, 220, 150)]])])
        f.attrs.update({'class': np.array(['farmland', 'farmland', 'vineyard']),
                        'tags': np.array(['{}', '{"crop":"rapeseed"}', '{}'])})
        area = polygon(-260, -210, 260, 210)
        lo, la = area.min(axis=0), area.max(axis=0)
        w, s, e, n = *lo, *la
        ex0, ey0 = veg._to3857(w, s)
        ex1, ey1 = veg._to3857(e, n)
        chm = SimpleNamespace(x0=ex0, y0=ey1, dx=1.8, dy=1.8)
        cover = np.zeros((int((ey1-ey0)/chm.dy)+2, int((ex1-ex0)/chm.dx)+2))
        blocked = np.zeros(cover.shape, bool)
        middle = int((ey1-(ey0+ey1)/2)/chm.dy)
        blocked[middle-3:middle+3] = True
        with (patch.object(frcrops.franceroads, 'ON', True), patch('countrybounds.bundled') as bounds,
              patch('countrybounds.cached', bounds)):
            bounds.return_value.at.return_value = 'FR'
            crops, replaced = frcrops.items(f, chm, blocked, cover, (w, s, e, n), veg._empty(),
                                            groups=veg.CROP_GROUPS)
            vines = veg.vineyard_items(f, chm, blocked, (w, s, e, n))
            styles = []
            poly, kinds, _, _ = genground.polygons(frame, -260., -210., 520., 104,
                                                   [('land_use', f)], crop_styles=styles)
        self.assertEqual(replaced, {'untyped'})
        self.assertGreater(len(crops) * frcrops.ALONG_M * frcrops.ACROSS_M, 40000.)
        self.assertGreater(len(vines), 0)
        x, y, _ = frame.geodetic_to_enu(crops.lat, crops.lon, 0.)
        self.assertTrue((x < -20.).all())
        self.assertTrue((abs(y) > 8.).all())
        self.assertTrue(np.isin(crops.group, veg.CROP_GROUPS).all())
        self.assertEqual(veg.vineyard_items(f, chm, blocked, (w, s, e, n)).group.tolist(), vines.group.tolist())
        self.assertEqual(sum(bool(style) for style in styles), 1)
        self.assertEqual(styles[poly[50, 25]-1], int(crops.group[0])-veg.CROP_GROUPS[0]+1)
        self.assertEqual(styles[poly[50, 60]-1], 0)
        self.assertEqual(styles[poly[50, 86]-1], 0)
        self.assertEqual(kinds[poly[50, 86]-1], genground.VINEYARD)

    def test_cap_keeps_continuous_furrows_in_each_field(self):
        points = np.array([(i, j) for i in range(15) for j in range(15)], dtype=float)
        axis, scales = np.array([1., 0.]), np.ones(len(points))
        with patch.object(frcrops, 'CELL_MAX', 50):
            a, b = frcrops._budget([(points, 'first', 1, axis, 0, scales),
                                     (points+50, 'second', 2, axis, 0, scales)])
        self.assertEqual((len(a[0]), len(b[0])), (25, 25))
        self.assertEqual((a[1], b[1]), ('first', 'second'))
        self.assertEqual(np.count_nonzero(a[0][:, 1] == 7.), 15)
        self.assertLessEqual(np.abs(a[0][:, 1]-7.).max(), 1.)
        np.testing.assert_equal(a[0], b[0]-50.)

    def test_field_lanes_stagger_and_reduced_footprints_fit_the_margin(self):
        from polygon import Path

        field = np.array([[-100., -60.], [100., -60.], [100., 60.], [-100., 60.]])
        axis, turn = np.array([1., 0.]), np.array([0., 1.])
        points = frcrops._staggered(field, (), axis, 35., 20., (.2, .4))
        np.testing.assert_allclose(np.unique(points[:, 0] % 35.), [7., 24.5])
        self.assertTrue(all(len(np.unique(points[points[:, 1] == y, 0] % 35.)) == 1 for y in set(points[:, 1])))
        chm = SimpleNamespace(x0=-120., y0=80., dx=1., dy=1.)
        mask = np.zeros((160, 240), bool)
        points = np.array([[0., 54.], [40., 51.]])
        full = frcrops._plantable(points, Path(field), (), axis, turn, 1., 1., chm, mask)
        margin = frcrops._plantable(points, Path(field), (), axis, turn, 1., frcrops.FRINGE_SCALE, chm, mask)
        np.testing.assert_array_equal(full, [False, False])
        np.testing.assert_array_equal(margin, [False, True])

    def test_rotated_footprint_excludes_only_actual_road_pixels(self):
        chm = SimpleNamespace(x0=-40., y0=40., dx=1., dy=1.)
        cells = np.zeros((80, 80), bool)
        axis = np.array([1., 1.])/np.sqrt(2.)
        turn = np.array([-axis[1], axis[0]])
        p = np.zeros((1, 2))
        cells[53, 53] = True                 # diagonal corner of the bounding box, outside the rows
        self.assertTrue(frcrops._clear(p, axis, turn, 17.75, 10.15, chm, cells)[0])
        cells[40, 40] = True                 # the road runs into the actual field stand
        self.assertFalse(frcrops._clear(p, axis, turn, 17.75, 10.15, chm, cells)[0])
        summary = frcrops._mask_summary(cells)
        self.assertFalse(frcrops._clear(p, axis, turn, 17.75, 10.15, chm, cells, summary=summary)[0])

    def test_footprint_safety_checks_tiny_holes_and_ignores_only_map_cuts(self):
        from polygon import Path

        shape = Path([[0., -40.], [60., -40.], [60., 40.], [0., 40.]])
        hole = Path([[20., 2.], [21., 2.], [21., 3.], [20., 3.]])
        axis, turn = np.array([1., 0.]), np.array([0., 1.])
        chm = SimpleNamespace(x0=-30., y0=60., dx=1., dy=1.)
        cells = np.zeros((120, 110), bool)
        pts = np.array([[13., 0.], [13., 22.], [49., 28.]])
        exact = frcrops._plantable(pts, shape, [hole], axis, turn, 1., 1., chm, cells)
        np.testing.assert_array_equal(exact, [False, False, False])
        edges = frcrops._boundary(shape, [hole], np.eye(2), (0., -45., 70., 45.))
        clipped = frcrops._plantable(pts, shape, [hole], axis, turn, 1., 1., chm, cells, edges=edges)
        np.testing.assert_array_equal(clipped, [False, True, False])

    def test_broad_field_budget_keeps_smaller_stands_in_each_area(self):
        grass = np.array([(a*18., b*20.) for a in range(8) for b in range(5)])
        p = np.vstack((grass, grass + [300., 0.]))
        scales = np.tile(np.repeat((.75, 1.), (5, 35)), 2)
        with patch.object(frcrops, 'CELL_MAX', 26):
            [chosen] = frcrops._budget([(p, 'broad', 1, np.array([1., 0.]), 0, scales)], {'broad'})
        self.assertEqual(len(chosen[0]), 26)
        near = chosen[0][:, 0] < 240.
        self.assertGreaterEqual(np.count_nonzero(chosen[-1][near] < 1.), 2)
        self.assertGreaterEqual(np.count_nonzero(chosen[-1][~near] < 1.), 2)

    def test_broad_open_field_keeps_its_full_grid(self):
        axis = np.array([1., 0.])
        points = np.array([(i*frcrops.ALONG_M, j*frcrops.ACROSS_M) for i in range(50) for j in range(48)])
        [field] = frcrops._budget([(points, 'broad', 1, axis, 0, np.ones(len(points)))], {'broad'})
        np.testing.assert_array_equal(field[0], points)
        self.assertLess(frcrops.ALONG_M, 2 * frcrops.HALF_ALONG_M)
        self.assertLess(frcrops.ACROSS_M, 2 * frcrops.HALF_ACROSS_M)

    def test_broad_field_keeps_open_cover_and_respects_mapped_obstacles(self):
        crop, grass, built, scrub = (veg.WC[code] for code in ('crop', 'grass', 'built', 'shrub'))
        cover = np.full((3, 9), grass)
        cover[:2, 0] = crop
        cover[1, -1] = built
        cover[2, 0] = scrub
        points = np.array([[0., 0.], [40., 0.], [80., 0.]])
        actual = frcrops._crop_land(points, np.array([1., 0.]), np.array([0., 1.]), 17., 9.,
                                   SimpleNamespace(sample=lambda *_: cover.ravel()))
        np.testing.assert_array_equal(actual, [True, False, False])

    def test_clipped_stands_fit_the_shared_pitch_with_small_overlaps(self):
        for lat in (41.3, 47.40653, 51.5):
            sec = 1. / math.cos(math.radians(lat))
            for nominal in frcrops.HEIGHTS:
                with self.subTest(lat=lat, nominal=nominal):
                    heights = frcrops._stand_heights(nominal, sec, frcrops.CLIPPED_PITCH)
                    self.assertGreaterEqual(len(heights), 3)
                    self.assertEqual(tuple(sorted(heights, reverse=True)), heights)
                    footprint = heights[0] / nominal * sec
                    self.assertLessEqual(footprint * 2. * frcrops.HALF_ALONG_M,
                                         1.06 * frcrops.ALONG_M * frcrops.CLIPPED_PITCH)
                    self.assertLessEqual(footprint * 2. * frcrops.HALF_ACROSS_M,
                                         1.02 * frcrops.ACROSS_M * frcrops.CLIPPED_PITCH)

    def test_fringe_footprint_matches_the_decimetre_scale_sent_to_the_forest(self):
        heights = np.array(frcrops.FRINGE_HEIGHTS, np.float32)
        zeros = np.zeros(len(heights))
        ones = np.ones(len(heights), np.float32)
        frame = geodesy.EnuFrame(43.59, 5.17)
        east, north = np.arange(len(heights))*40., zeros
        lat, lon, _ = frame.enu_to_geodetic(east, north, 0.)
        items = veg.Items(lon, lat, heights, ones, ones.astype(np.uint8), np.array(veg.CROP_GROUPS, np.uint8),
                          zeros.astype(np.float32), zeros.astype(np.float32), ones)
        probes = None

        def ground(lat, lon):
            nonlocal probes
            probes = frame.geodetic_to_enu(lat, lon, 0.)[0]
            return np.zeros_like(lat)

        rows, _ = veg._ground_rows(frame, items, east, north, zeros, ground, False, frame.lat0, frame.lon0)
        sent = np.array([row[6] for row in rows])
        self.assertEqual(tuple(sent), frcrops.FRINGE_HEIGHTS)
        np.testing.assert_allclose(probes.reshape(len(east), 5, 5)[:, -1, 2]-east,
                                   sent/np.array(frcrops.HEIGHTS)*frcrops.HALF_ALONG_M, atol=1e-5)

    def test_tile_keeps_workable_slopes_and_rejects_a_cliff_at_the_stand_edge(self):
        frame = geodesy.EnuFrame(44.12643, 3.03108)
        east = np.array([0., 60., 120., 182.])
        north = np.zeros(len(east))
        lat, lon, _ = frame.enu_to_geodetic(east, north, 0.)
        kinds = np.array([veg.CROP_GROUPS[0]]*3 + [veg.G_SHRUB], np.uint8)
        ones = np.ones(len(east), np.float32)
        zeros = np.zeros_like(ones)
        crops = veg.Items(lon, lat, np.array([.9, .9, .9, 1.], np.float32), ones, ones.astype(np.uint8),
                          kinds, zeros, zeros, ones)

        def ground(la, lo):
            e, n, _ = frame.geodetic_to_enu(la, lo, 0.)
            # First stand is a planar, cultivable slope. The second has a small
            # cliff under its last rows. The third lies wholly on a steep hill.
            return 720. + np.where(e < 35., .12*e + .08*n,
                                   np.where(e < 90., np.where(e > 74., 4.5, 0.), .55*(e-120.)))

        rows, _ = veg._ground_rows(frame, crops, east, north, ground(lat, lon), ground, False, frame.lat0, frame.lon0)
        self.assertEqual([row[0] for row in rows], [veg.CROP_GROUPS[0], veg.G_SHRUB])
        np.testing.assert_allclose(rows[0][8:], np.degrees(np.arctan([.12, .08])), atol=.1)

    def test_tint_preserves_openings_and_other_ground(self):
        kinds = np.full((32, 48), genground.CROP)
        kinds[15, 17:19] = (genground.PAVED, genground.VINEYARD)
        polys = np.full(kinds.shape, 2)
        polys[:, 4:34] = 1
        rgb = np.full((*kinds.shape, 3), 100, np.uint8)
        out = frcrops.tint_ground(rgb, kinds, polys, [1, 0], genground.CROP, 1.0)
        np.testing.assert_array_equal(out[0, 12], (300+frcrops.FIELD_COLOURS[0])//4)
        np.testing.assert_array_equal(out[15, 17:19], rgb[15, 17:19])
        np.testing.assert_array_equal(out[:, :4], rgb[:, :4])
        np.testing.assert_array_equal(out[:, 34:], rgb[:, 34:])
        self.assertLess(out[0, 4, 0], out[0, 7, 0])
        self.assertLess(out[0, 7, 0], out[0, 12, 0])
        self.assertTrue((rgb == 100).all())

        # Neighbouring tiles with their normal render halo agree across the seam.
        cropped = frcrops.tint_ground(rgb[:, 10:38], kinds[:, 10:38], polys[:, 10:38], [1, 0], genground.CROP, 1.0)
        np.testing.assert_array_equal(cropped[:, 5:-5], out[:, 15:33])

    def test_regional_prefers_cereals_north_sunflowers_south(self):
        self.assertEqual(frcrops._kind(2.18, 50.71, .65), 0)
        self.assertEqual(frcrops._kind(-.6, 47.5, .65), 1)
        self.assertEqual(frcrops._kind(3.6, 44.0, .84), 2)


class FrenchStrawTests(unittest.TestCase):
    def setUp(self):
        self.frame = geodesy.EnuFrame(50.71494, 2.17982)
        plots = [self.polygon(-410., -170., -100., 170.), self.polygon(-80., -170., 80., 170.),
                 self.polygon(100., -170., 410., 170.)]
        pond = self.polygon(-300., 18., -214., 88.)
        self.fields = mapgeom.build('land_use', np.array(['wheat', 'maize', 'unknown']),
                                    [(mapgeom.POLYGON, [[plots[0], pond]])]
                                    + [(mapgeom.POLYGON, [[plot]]) for plot in plots[1:]])
        self.fields.attrs.update({'class': np.array(['farmland']*3),
                                  'tags': np.array(['{"crop":"wheat"}', '{"crop":"maize"}', '{}'])})
        extent = self.polygon(-448., -209., 448., 209.)
        self.bounds = (*extent.min(0), *extent.max(0))
        x0, y0 = veg._to3857(*self.bounds[:2])
        x1, y1 = veg._to3857(*self.bounds[2:])
        self.raster = SimpleNamespace(x0=x0, y0=y1, dx=2., dy=2.)
        self.cover = np.zeros((int((y1-y0)/2.)+2, int((x1-x0)/2.)+2))
        self.countries = SimpleNamespace(at=lambda *_: 'FR', codes_at=lambda points: ['FR'] * len(points))

    def polygon(self, x0, y0, x1, y1):
        x = np.array([x0, x1, x1, x0, x0])
        y = np.array([y0, y0, y1, y1, y0])
        lat, lon, _ = self.frame.enu_to_geodetic(x, y, np.zeros(5))
        return np.column_stack((lon, lat))

    def test_cereal_bales_have_sparse_windrows_clear_of_road_holes_and_cell_seams(self):
        west, south, east, north = self.bounds
        _, road_y = veg._to3857(self.frame.lon0, self.frame.lat0)
        blocked = self.cover.astype(bool)
        road_row = int((self.raster.y0-road_y)/self.raster.dy)
        blocked[road_row-5:road_row+6] = True
        harvested = set()
        with (patch('countrybounds.bundled', return_value=self.countries), patch.object(veg, 'FR_BALE_SHARE', 1.),
              patch.object(frcrops, '_kind', return_value=0)):
            bales = veg.bale_items(self.fields, self.raster, blocked, self.bounds, french=True, harvested=harvested)
            split = self.frame.lon0
            left = veg.bale_items(self.fields, self.raster, blocked, (west, south, split, north), french=True)
            right = veg.bale_items(self.fields, self.raster, blocked, (split, south, east, north), french=True)
        self.assertEqual(harvested, {'wheat', 'unknown'})
        x, y, _ = self.frame.geodetic_to_enu(bales.lat, bales.lon, np.zeros(len(bales)))
        self.assertTrue(4 <= len(bales) <= 2*veg.FR_BALE_FIELD_MAX)
        self.assertTrue(np.all(bales.group == veg.G_FR_STRAW))
        self.assertTrue(np.all((x < -110.) | (x > 110.)))
        self.assertTrue(np.all(np.abs(y) > 6.))
        self.assertFalse(np.any((x > -300.) & (x < -214.) & (y > 18.) & (y < 88.)))
        self.assertEqual(np.c_[bales.lon, bales.lat, bales.yaw].tolist(),
                         np.c_[np.r_[left.lon, right.lon], np.r_[left.lat, right.lat], np.r_[left.yaw, right.yaw]].tolist())

    def test_harvested_fields_omit_crops_and_filler_while_other_cereals_keep_their_rows(self):
        self.fields.attrs['tags'][1] = '{}'
        harvested = {'unknown'}
        blocked = self.cover.astype(bool)
        with (patch.object(frcrops.franceroads, 'ON', True), patch('countrybounds.bundled', return_value=self.countries),
              patch.object(frcrops, '_kind', return_value=0)):
            full, _ = frcrops.items(self.fields, self.raster, blocked, self.cover, self.bounds,
                                    veg._empty(), groups=veg.CROP_GROUPS)
            crops, fields = frcrops.items(self.fields, self.raster, blocked, self.cover, self.bounds,
                                         veg._empty(), groups=veg.CROP_GROUPS, harvested=harvested)
        self.assertGreater(len(crops), 0)
        self.assertGreater(len(full), len(crops))
        self.assertEqual(fields, {'maize'})
        e, _, _ = self.frame.geodetic_to_enu(full.lat, full.lon, 0.)
        np.testing.assert_array_equal(np.c_[crops.lon, crops.lat, crops.group],
                                      np.c_[full.lon, full.lat, full.group][e < 80.])
        foliage = veg.farm_foliage(self.fields, self.raster, blocked, self.bounds, skip=fields | harvested)
        self.assertGreater(len(foliage), 0)
        e, _, _ = self.frame.geodetic_to_enu(foliage.lat, foliage.lon, 0.)
        self.assertTrue(np.all(e < -99.))

    def test_more_eligible_fields_are_baled_with_the_same_windrows(self):
        # This ID hashes to 0.578 in the harvest selection; wheat hashes to 0.396.
        self.fields.ids = np.where(self.fields.ids == 'unknown', 'extra-cereal', self.fields.ids)
        before_fields, after_fields = set(), set()
        with (patch('countrybounds.bundled', return_value=self.countries),
              patch.object(frcrops, '_kind', return_value=0)):
            with patch.object(veg, 'FR_BALE_SHARE', .46):
                before = veg.bale_items(self.fields, None, None, self.bounds, french=True, harvested=before_fields)
            after = veg.bale_items(self.fields, None, None, self.bounds, french=True, harvested=after_fields)
        self.assertEqual(before_fields, {'wheat'})
        self.assertEqual(after_fields, {'wheat', 'extra-cereal'})
        self.assertGreater(len(after), len(before))
        self.assertLessEqual(len(after), min(2*veg.FR_BALE_FIELD_MAX, veg.FR_BALE_CELL_MAX))
        self.assertEqual(np.c_[before.lon, before.lat, before.yaw].tolist(),
                         np.c_[after.lon, after.lat, after.yaw][after.lon < self.frame.lon0].tolist())

    def test_border_probes_can_reject_the_actual_bale_footprint(self):
        def border(points):
            # The centre alone would pass, but one corner falls outside France.
            return ['BE' if i % 5 == 1 else 'FR' for i in range(len(points))]

        self.countries.codes_at = border
        with (patch('countrybounds.bundled', return_value=self.countries), patch.object(veg, 'FR_BALE_SHARE', 1.),
              patch.object(frcrops, '_kind', return_value=0)):
            result = veg.bale_items(self.fields, None, None, self.bounds, french=True)
        self.assertEqual(len(result), 0)
