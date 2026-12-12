"""Facility ownership in the production building planner, including French tile edges."""
import unittest
from unittest.mock import patch

import numpy as np

import buildings as b
import francehouses
import frservicebuildings as kit
import frservices
import geodesy
import mapgeom as mg
from test_worldprops import box, elev, feats

FRAME = geodesy.EnuFrame(47.5, 2.4)
SITE = dict(kind='services', osm_site='w1', ring=np.array(box(0, 0, 150, 150)),
            icons=('food', 'toilets', 'fuel', 'parking'),
            pois=(('food', 11., 0.), ('toilets', 9., 0.), ('fuel', -12., 0.), ('parking', 11., 16.)))


def tile(rows, bounds=(-80, -80, 80, 80), sites=(SITE,), ground=elev, **kw):
    layers = [feats('buildings', rows, mg.POLYGON, FRAME)]
    with patch.object(francehouses, 'ON', True), patch.object(frservices, 'areas', return_value=sites):
        return b.tile_buildings(FRAME, *bounds, layers * 2, ground, **kw)


class Facilities(unittest.TestCase):
    def test_existing_footprints_own_their_own_amenities(self):
        rows = [('a', box(10, 0, 17, 11), {'class': '', 'height': 5.2}),
                ('b', box(-12, 0, 10, 8), {'class': 'roof'}),
                ('c', box(41, 0, 12, 8), {'class': 'house'}),
                ('d', box(14, -24, 8, 5), {'class': ''})]
        west = tile(rows, (-80, -80, 8, 80))
        east = tile(rows, (8, -80, 80, 80))
        self.assertEqual(len(west) + len(east), 4)
        self.assertFalse(any(s.fr_service for s, *_ in west))
        shops = [item for item in east if item[0].fr_service]
        self.assertEqual(len(shops), 1)
        s = shops[0][0]
        self.assertEqual(s.fr_service.uses, ('food', 'toilets'))
        self.assertEqual(s.roof, 'flat')
        self.assertEqual(s.height, 5.2)
        full, lite, collision = b.build(shops), b.build(shops, lite=True), b.collision_mesh(shops)
        self.assertGreater(len(full[2]), len(lite[2]))
        for mesh in (full, lite, collision):
            self.assertTrue(np.isfinite(mesh[0]).all())
            self.assertAlmostEqual(max(mesh[0][:, 2]), 10.2, places=3)

    def test_rest_areas_do_not_get_invented_shops(self):
        rows = [('a', box(10, 0, 10, 6), {'class': 'toilets'}),
                ('b', box(-20, 0, 20, 8), {'class': 'retail'})]
        rest = dict(SITE, kind='rest_area', icons=('toilets', 'parking'), pois=())
        self.assertEqual([s.fr_service.uses for s, *_ in tile(rows, sites=[rest]) if s.fr_service],
                         [('toilets',)])
        self.assertFalse(any(s.fr_service for s, *_ in tile(rows, sites=[])))
        with patch.object(francehouses, 'ON', True):
            self.assertFalse(kit.sites(geodesy.EnuFrame(40, -80), (0, 0, 100, 100)))

    def test_mapped_brive_shop_from_inventory(self):
        frame = geodesy.EnuFrame(45.16085, 1.44043)
        box_xy = (-20, -30, 30, 10)
        with patch.object(francehouses, 'ON', True):
            areas = kit.sites(frame, box_xy)
            self.assertTrue(kit.cache_parts(frame, box_xy))
        profile = kit._facility(np.array(box(-6., -16., 40., 32.)[:-1]), 'retail', areas, np.zeros(2))
        self.assertIn('food', profile.uses)
        self.assertIn('toilets', profile.uses)
        self.assertNotIn('fuel', profile.uses)
