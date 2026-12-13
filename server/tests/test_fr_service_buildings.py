"""Facility ownership in the production building planner, including French tile edges."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import buildings as b
import cdae
import revisit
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

    def test_issis_inventory_roofs_in_exported_shapes(self):
        # Synthetic footprints over the two actual inventory POIs. Include both
        # LODs in one shape so the material remap in buildings.write is tested.
        frame = geodesy.EnuFrame(44.09569, 3.02093)
        rows = [('toilets', box(103., 19., 12., 10.), {'class': ''}),
                ('food', box(145., -43., 23., 10.), {'class': ''})]
        layer = feats('buildings', rows, mg.POLYGON, frame)
        with patch.object(francehouses, 'ON', True):
            items = b.tile_buildings(frame, 60., -70., 175., 45., [layer, layer], elev)
        self.assertCountEqual([spec.fr_service.uses for spec, *_ in items], [('food',), ('toilets',)])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'shops.cdae'
            for sky in (None, False, True):
                models = (b.build_parts(items, with_lod=True) if sky is None else
                          b._sky_mesh(b._sky_simplify(items, copy=True), day=sky))
                b.write(str(path), models)
                data = cdae.decode(cdae.plain(path.read_bytes()))
                self.assertEqual(len(data['meshes']), 2 if sky is None else 1)
                for mesh in data['meshes']:
                    p, uv, tri, mi = cdae.drawn_triangles([mesh])
                    for spec, _, ground in items:
                        top = np.all(np.isclose(p[tri, 2], ground + spec.height), axis=1)
                        self.assertEqual(top.sum(), 2)
                        names = {data['materials'][i]['name'] for i in mi[top]}
                        if sky is None:
                            self.assertEqual(names, {'bne_fr_bld_roof_flat'})
                            np.testing.assert_allclose(uv[tri[top]], p[tri[top], :2] / 4., atol=1e-5)
                        else:
                            self.assertEqual(names, {'bne_fr_bld_marble'})
                            np.testing.assert_allclose(uv[tri[top]], .5)

    def test_mapped_glazing_and_solar_survive_the_facility_fit(self):
        for tag, material in [('glass', 'bne_fr_bld_glasshouse'), ('solar_panels', 'bne_fr_bld_roof_metal')]:
            rows = [('a', box(10, 0, 17, 11), {'class': 'retail', 'roof_shape': 'flat', 'roof_material': tag})]
            for sites in ([], [SITE]):
                items = tile(rows, sites=sites)
                (spec, _, ground), = items
                self.assertEqual(bool(spec.fr_service), bool(sites))
                for lite in (False, True):
                    p, _, tri, mi, mats, _ = b.build(items, lite=lite)
                    top = np.all(np.isclose(p[tri, 2], ground + spec.height), axis=1)
                    self.assertIn(material, {mats[i] for i in mi[top]})

    def test_legacy_service_mesh_cache_misses(self):
        with patch.object(kit, 'sites', return_value=[SITE]):
            parts = kit.cache_parts(FRAME, (-80, -80, 80, 80))
        with tempfile.TemporaryDirectory() as directory, patch.object(revisit, 'ON', True):
            old = revisit.key('roads', 'fr-aire-buildings-v2', frservices.facility_version())
            self.assertTrue(revisit.store(directory, 'roads', old, {'roof': b'old'}))
            self.assertIsNotNone(revisit.load(directory, 'roads', old))
            self.assertIsNone(revisit.load(directory, 'roads', revisit.key('roads', *parts)))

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
