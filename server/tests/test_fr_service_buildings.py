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
        labels, = kit.add_labels([], shops, (8, -80, 0.))
        letters, road_sign_records = labels
        self.assertTrue(letters.t)
        self.assertFalse(road_sign_records)
        # The parking POI is north, so the letters sit on the north hood.
        np.testing.assert_allclose(np.array(letters.p)[:, 1] - 80., 5.5 + .915, atol=.01)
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


class AirePont(unittest.TestCase):
    sites = [dict(SITE, ring=np.array(box(x, 0, 70, 120)), osm_site=str(x)) for x in (-50., 50.)]
    rows = [('west', box(-27, 0, 18, 14), {'class': 'retail', 'height': 10.5}),
            ('span', box(0, 0, 36, 9), {'class': '', 'height': 12.1}),
            ('east', box(27, 0, 18, 14), {'class': '', 'height': 10.5})]

    def layout(self, rows=None, axes=(-7., 7.), **kwargs):
        roads = feats('roads', [(str(x), [(x, -70), (x, 70)], {'class': 'motorway'})
                               for x in axes], mg.LINE, FRAME)
        kwargs.setdefault('sites', self.sites)
        return tile(rows or self.rows, service_roads=[roads, roads], **kwargs)

    def test_crowned_motorway_clearance_survives_mesh_lod_and_ownership(self):
        def crown(lat, lon):
            x = FRAME.geodetic_to_enu(lat, lon, np.zeros_like(lat))[0]
            return np.where(abs(x) < 3., 7., 5.)

        west = self.layout(bounds=(-80, -80, -3, 80), ground=crown)
        east = self.layout(bounds=(-3, -80, 80, 80), ground=crown)
        self.assertEqual((len(west), len(east)), (1, 2))
        self.assertEqual(sorted(s.fr_service.uses[0] for s, *_ in west + east), ['gallery', 'lobby', 'lobby'])
        span = [item for item in east if item[0].fr_service.uses[0] == 'gallery']
        self.assertEqual(kit.add_labels([], span, (-3, -80, 0.)), [])
        for mesh in (b.build(span), b.build(span, lite=True), b.collision_mesh(span),
                     b._sky_mesh(b._sky_simplify(span, copy=True))[0]):
            self.assertAlmostEqual(mesh[0][:, 2].min(), 13.5, places=3)
            self.assertAlmostEqual(mesh[0][:, 2].max(), 17.1, places=3)
        self.assertEqual(sum(s.min_h > .5 for s, *_ in west + east), 1)

    def test_mapped_height_and_no_false_positives(self):
        spans = [s for s, *_ in self.layout() if s.min_h > .5]
        self.assertEqual(len(spans), 1)
        self.assertAlmostEqual(spans[0].height + spans[0].min_h, 12.1)
        roof = [('toll', self.rows[1][1], {'class': 'roof', 'height': 12.1})]
        for items in (self.layout(axes=(-7.,)), self.layout(sites=self.sites[:1]),
                      self.layout(rows=roof), self.layout(sites=[dict(a, kind='rest_area') for a in self.sites])):
            self.assertFalse(any(s.fr_service and s.fr_service.uses[0] == 'gallery' for s, *_ in items))
