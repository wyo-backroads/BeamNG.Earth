import json
import types
import unittest
from unittest.mock import Mock

import numpy as np

import frparkingzones
import furniture
import geodesy
import mapgeom
import signmesh


class ParkingZoneTest(unittest.TestCase):
    def test_mapped_signs_reuse_infrastructure_and_only_honor_proven_restrictions(self):
        frame = geodesy.EnuFrame(47.2, -1.5)
        tagged = [
            {'traffic_sign': 'FR:B6b1;FR:M4f[3,5t]', 'direction': 'forward'},
            {'traffic_sign:backward': 'FR:B6b1'},
            {'traffic_sign': 'FR:B6b1,FR:M4f', 'direction': 'forward'},
            {'traffic_sign': 'FR:B6b1'},
            {'traffic_sign': 'FR:B6a1', 'direction': 'forward'},
            {'traffic_sign': 'FR:B6b1;FR:M4e', 'direction': 'forward'},
        ]
        east, north = np.array([25., 45., 60., 80., 100., 110.]), np.array([115., 125., 115., 120., 115., 115.])
        lat, lon, _ = frame.enu_to_geodetic(east, north, 0.)
        ids = np.array([f'n{i}' for i in range(len(tagged))])
        offsets = np.arange(len(tagged)+1)
        features = mapgeom.Features(
            layer='infrastructure', ids=ids, kind=np.full(len(ids), mapgeom.POINT, np.uint8),
            part_off=offsets, ring_off=offsets, coord_off=offsets, lonlat=np.c_[lon, lat], own=np.ones(len(ids), bool),
            attrs={'class': np.full(len(ids), 'traffic_sign'), 'tags': np.array([json.dumps(t) for t in tagged])},
        )
        md = types.SimpleNamespace(cell=Mock(return_value=types.SimpleNamespace(layers={'infrastructure': features})))
        mapped = []
        furniture.signals_for(md, frame, ['one'], parking_zones_out=mapped)
        self.assertEqual(md.cell.call_count, 1)
        self.assertEqual([(ident, direction, weight) for ident, _, direction, weight in mapped],
                         [('n0', 1, '3,5 t'), ('n1', -1, ''), ('n3', 0, '')])
        self.assertEqual(frparkingzones.mapped(frame, [features, features]), mapped)

        spec = types.SimpleNamespace(kind='paved', cls='tertiary', link=False, width=7., oneway=False, dir=0)
        road = ('approach', spec, np.array([[0., 120., 1.], [140., 120., 1.]]), -1.5)
        args = dict(way_ids={}, ground=lambda x, y: x*0. + .75, obstacles=None, decks=(), guardrails=(),
                    country_at=lambda *_: 'FR', sites=[], mapped_sites=mapped)
        mesh = signmesh.Mesh()
        result = frparkingzones.add(frame, [road], (0., 0., 140., 256.), mesh, **args)
        a, b = result
        self.assertEqual((a['name'], b['name']), ('Stationnement interdit 3,5 t', 'Stationnement interdit'))
        self.assertEqual((a['code'], b['code']), ('B6b1', 'B6b1'))
        np.testing.assert_allclose(a['pos'], [25., 115., .75], atol=.01)
        np.testing.assert_allclose(b['pos'], [45., 125., .75], atol=.01)
        self.assertEqual(frparkingzones.add(frame, [road], (0., 120., 140., 256.), signmesh.Mesh(), **args), [b])

    def test_zone_sign_uses_ground_and_one_tile_on_the_entering_side(self):
        frame = geodesy.EnuFrame(50.95, 1.90)
        lat, lon, _ = frame.enu_to_geodetic(np.array([75., 50.]), np.array([115., 120.]), 0.)
        sites = [('photo', (lat[0], lon[0]), 7, (lat[1], lon[1]), '3,5 t')]
        spec = types.SimpleNamespace(kind='paved', width=7., oneway=True, dir=1)
        road = ('approach', spec, np.array([[0., 120., 1.], [140., 120., 1.]]), 1.90)
        args = dict(way_ids={'approach': 7}, ground=lambda x, y: x*0. + .75,
                    obstacles=None, decks=(), guardrails=(), sites=sites)
        mesh = signmesh.Mesh((0., 0., 0.))
        matched, = frparkingzones.add(frame, [road], (0., 0., 140., 116.), mesh, **args)
        self.assertEqual(matched['kind'], 'no-parking-zone')
        np.testing.assert_allclose(matched['pos'], (75., 115., .75), atol=.01)
        self.assertIn(signmesh.print_ink(signmesh.RED), mesh.tm)
        self.assertIn(signmesh.print_ink(signmesh.BLUE), mesh.tm)
        self.assertIn(signmesh.print_ink(signmesh.GLYPH), mesh.tm)

        other_tile = signmesh.Mesh((0., 0., 0.))
        self.assertEqual(frparkingzones.add(frame, [road], (0., 116., 140., 256.), other_tile, **args), [])
        self.assertFalse(other_tile.t)
        spec.dir = -1
        self.assertEqual(frparkingzones.add(frame, [road], (0., 0., 140., 256.), other_tile, **args), [])
