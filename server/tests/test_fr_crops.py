"""Regional modelled crops fit only unlabelled, open mapped fields."""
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

    def test_cap_keeps_compact_patches_in_each_field(self):
        points = np.array([(i, j) for i in range(15) for j in range(15)], dtype=float)
        with patch.object(frcrops, 'CELL_MAX', 50):
            a, b = frcrops._budget([(points, 'first'), (points+50, 'second')])
        self.assertEqual((len(a[0]), len(b[0])), (25, 25))
        self.assertEqual((a[1], b[1]), ('first', 'second'))
        self.assertLessEqual(np.abs(a[0]-7.).max(), 3.)
        np.testing.assert_equal(a[0], b[0]-50.)

    def test_tint_preserves_openings_and_other_ground(self):
        kinds = np.array([[genground.CROP, genground.CROP], [genground.PAVED, genground.VINEYARD]])
        polys = np.array([[1, 2], [1, 1]])
        rgb = np.full((2, 2, 3), 100, np.uint8)
        out = frcrops.tint_ground(rgb, kinds, polys, [1, 0], genground.CROP)
        np.testing.assert_array_equal(out[0, 0], ((300+frcrops.FIELD_COLOURS[0])//4))
        np.testing.assert_array_equal(out.reshape(-1, 3)[1:], rgb.reshape(-1, 3)[1:])
        self.assertTrue((rgb == 100).all())

    def test_regional_prefers_cereals_north_sunflowers_south(self):
        self.assertEqual(frcrops._kind(2.18, 50.71, .65), 0)
        self.assertEqual(frcrops._kind(-.6, 47.5, .65), 1)
        self.assertEqual(frcrops._kind(3.6, 44.0, .84), 2)
