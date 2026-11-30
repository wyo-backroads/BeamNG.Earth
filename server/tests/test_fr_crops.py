"""Regional modelled crops fit only unlabelled, open mapped fields."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import frcrops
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
        with patch.object(frcrops.franceroads, 'ON', True), patch('countrybounds.bundled') as bounds:
            bounds.return_value.at.return_value = 'FR'
            crops, replaced = frcrops.items(f, chm, blocked, cover, (w, s, e, n), veg._empty(),
                                            groups=veg.CROP_GROUPS)
            vines = veg.vineyard_items(f, chm, blocked, (w, s, e, n))
        self.assertEqual(replaced, {'untyped'})
        self.assertGreater(len(crops), 60)
        self.assertGreater(len(vines), 0)
        x, y, _ = frame.geodetic_to_enu(crops.lat, crops.lon, 0.)
        self.assertTrue((x < -20.).all())
        self.assertTrue((abs(y) > 8.).all())
        self.assertTrue(np.isin(crops.group, veg.CROP_GROUPS).all())
        self.assertEqual(veg.vineyard_items(f, chm, blocked, (w, s, e, n)).group.tolist(), vines.group.tolist())

    def test_regional_prefers_cereals_north_sunflowers_south(self):
        self.assertEqual(frcrops._kind(2.18, 50.71, .65), 0)
        self.assertEqual(frcrops._kind(-.6, 47.5, .65), 1)
        self.assertEqual(frcrops._kind(3.6, 44.0, .84), 2)
