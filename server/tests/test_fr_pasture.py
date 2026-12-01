"""Cow sprites stay within mapped grass pasture and the streaming budget."""

import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from xml.etree import ElementTree

import numpy as np

import frpasture
import geodesy
import mapgeom
import vegetation as v


class FrenchPastureTest(unittest.TestCase):
    def test_herd_uses_grass_pasture_only_and_is_stable(self):
        frame = geodesy.EnuFrame(50.71494, 2.17982)

        def ring(w, s, e, n):
            x = np.array([w, e, e, w, w])
            y = np.array([s, s, n, n, s])
            lat, lon, _ = frame.enu_to_geodetic(x, y, 0.)
            return np.column_stack((lon, lat))

        fields = mapgeom.build('land_use', np.array(['test-grazing', 'test-crop']), [
            (mapgeom.POLYGON, [[ring(-180., -98., -15., 98.)]]),
            (mapgeom.POLYGON, [[ring(12., -98., 180., 98.)]])])
        fields.attrs['class'] = np.array(['pasture', 'farmland'])
        area = ring(-215., -135., 215., 135.)
        lo, hi = area.min(axis=0), area.max(axis=0)
        bounds = (*lo, *hi)
        x0, y0 = v._to3857(*lo)
        x1, y1 = v._to3857(*hi)
        chm = SimpleNamespace(x0=x0, y0=y1, dx=2., dy=2.)
        empty = np.zeros((int((y1-y0)/2.)+2, int((x1-x0)/2.)+2), bool)
        grass = SimpleNamespace(sample=lambda lon, lat: np.full_like(lat, v.WC['grass']))
        crop = SimpleNamespace(sample=lambda lon, lat: np.full_like(lat, v.WC['crop']))

        def build(cover, blocked=empty, canopy=empty):
            return frpasture.items(fields, chm, blocked, canopy, cover, bounds, v._empty(), group=45)

        with patch.object(frpasture.frcrops.franceroads, 'ON', True), patch('countrybounds.bundled') as countries:
            countries.return_value.at.return_value = 'FR'
            herd = build(grass)
            self.assertGreaterEqual(len(herd), 2)
            self.assertLessEqual(len(herd), 6)
            self.assertEqual(len(build(crop)), 0)
            self.assertEqual(len(build(grass, blocked=~empty)), 0)
            self.assertEqual(len(build(grass, canopy=empty+2.)), 0)
            np.testing.assert_array_equal(build(grass).lon, herd.lon)
            x, _, _ = frame.geodetic_to_enu(herd.lat, herd.lon, 0.)
            self.assertTrue((x < -15.).all())
            self.assertTrue((herd.group == 45).all())
            countries.return_value.at.return_value = 'BE'
            self.assertEqual(len(build(grass)), 0)

    def test_sprite_is_one_upright_double_sided_plane_with_no_collision_mesh(self):
        root = Path(__file__).resolve().parents[2]
        asset = root/'mod/beamng_earth/levels/beamng_earth/art/shapes/beamngEarth/fr_farm_animals/bne_fr_cow.dae'
        model = ElementTree.parse(asset)
        ns = {'dae': 'http://www.collada.org/2005/11/COLLADASchema'}
        self.assertEqual(sum(int(p.get('count')) for p in model.findall('.//dae:triangles', ns)), 2)
        positions = model.find('.//dae:float_array[@id="bne_fr_cow2-g-p-a"]', ns)
        self.assertIsNotNone(positions)
        points = np.fromstring(positions.text, sep=' ').reshape(-1, 3)
        np.testing.assert_array_equal(points, [(-1.45, 0., -.07), (1.45, 0., -.07),
                                               (1.45, 0., 1.43), (-1.45, 0., 1.43)])
        self.assertFalse(any(node.get('name', '').startswith('Colmesh') for node in model.findall('.//dae:node', ns)))
        material = json.loads(asset.with_name('main.materials.json').read_text())['bne_fr_cow']
        self.assertTrue(material['doubleSided'])
        self.assertTrue(material['alphaTest'])
