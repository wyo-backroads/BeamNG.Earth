import json
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import frairportways as airport
import geodesy
import mapgeom
import poleprofiles
import roads
import signmesh
import signplacement
from test_roads import rules


FRANCE = lambda *_: 'FR'
BOX = (-150., -150., 150., 150.)
BORDEAUX = geodesy.EnuFrame(44.83304, -.696924)


def at_geo(frame, coords):
    xy = [frame.geodetic_to_enu(lat, lon, 0.)[:2] for lat, lon in coords]
    return np.c_[xy, np.full(len(coords), 18.)]


def road(xyz, **kwargs):
    return [('road', roads.Spec(7., 'paved', True, 'tertiary', oneway=True, dir=1, kmh=50)._replace(**kwargs),
             np.asarray(xyz, dtype=float), None)]


def sources(tags, **attrs):
    return {'road': (SimpleNamespace(attrs={'tags': [json.dumps(tags)], **attrs}), 0, None)}


def add(frame, source_roads, way=None, **kwargs):
    mesh = signmesh.Mesh((0., 0., 0.))
    result = airport.add(frame, source_roads, kwargs.pop('box', BOX), mesh, way_ids={'road': way},
                         country_at=kwargs.pop('country_at', FRANCE), **kwargs)
    return result, mesh


class AirportWayfindingTest(unittest.TestCase):
    def test_reviewed_bordeaux_road_yields_airport_and_parking_legend(self):
        # Actual approximate centerline, with the matching OSM way id and its mapped direction.
        coords = [(44.833411, -.695690), (44.833040, -.696924), (44.832964, -.697925)]
        site = road(at_geo(BORDEAUX, coords))
        [record], mesh = add(BORDEAUX, site, 171785735)
        self.assertEqual((record['airport'], record['direction'], record['source']), ('BOD', 'ahead', 'osm'))
        self.assertEqual(record['labels'], ['AÉROGARE', 'P0  P1  P2'])
        self.assertEqual(record['roles'], ['terminal', 'parking'])
        self.assertTrue(mesh.t and np.isfinite(mesh.p).all())
        self.assertIn(signmesh.BLUE, mesh.tm)
        self.assertTrue(signplacement.pavement([(3.5, site[0][2])]).clear(record['pos'][:2], 1.3))
        self.assertFalse(add(BORDEAUX, site, 171785736)[0])
        self.assertFalse(add(BORDEAUX, road(site[0][2][::-1]), 171785735)[0])

    def test_production_finisher_publishes_reviewed_airport_sign(self):
        latitude, longitude, _ = BORDEAUX.enu_to_geodetic(-100., -100., 0.)
        frame = geodesy.EnuFrame(latitude, longitude)
        lonlat = np.array([[-.695690, 44.833411], [-.696924, 44.833040], [-.697925, 44.832964]])
        features = mapgeom.build('roads', np.array(['airport-access']), [[mapgeom.LINE, [[lonlat]]]])
        features.attrs.update({'class': np.array(['tertiary']), 'subtype': np.array(['road']),
                               'src_record': np.array(['w171785735']), 'name': np.array(['Rue René Cassin'])})
        features.rules.update(oneway=rules([(0, 1.)], 'float'))
        signs, jobs, props = [], [], []
        with patch.dict(os.environ, {'BNE_EU_ROAD_DETAILS': 'on'}):
            roads.build_tile(frame, 0, 0, [features], lambda la, lo: np.zeros_like(la),
                             walks=[], signs=signs, roadside_jobs=jobs, props=props, country='FR',
                             pole_profile=poleprofiles.FR_KIT)
            self.assertFalse(any(r['kind'] == 'fr-airport-wayfinding' for _, rows in signs for r in rows))
            for finish in jobs:
                finish([])
        [made] = [r for mesh, rows in signs if mesh.t for r in rows if r['kind'] == 'fr-airport-wayfinding']
        self.assertEqual((made['airport'], made['way']), ('BOD', 171785735))

    def test_live_plain_destinations_indicate_which_end_of_the_road_to_follow(self):
        site = road([[-100, 4, 18.], [110, 4, 18.]], oneway=False)
        [record], _ = add(BORDEAUX, site, sources=sources({'destination:backward': 'Arrivées;Parking P4'}))
        self.assertEqual(record['roles'], ['arrivals', 'parking'])
        self.assertEqual(record['into'], [-1., -0.])
        self.assertGreater(record['pos'][1], 4.)
        # Lane-only or lane-pattern data cannot silently become a single shared arrow.
        self.assertFalse(add(BORDEAUX, site, sources=sources({'destination:lanes:forward': 'Terminal 2|Parking P4'}))[0])
        self.assertFalse(add(BORDEAUX, site, sources=sources({'destination:forward': 'Terminal 2|Parking P4'}))[0])
        self.assertFalse(add(BORDEAUX, site, sources=sources({'destination:forward': 'Parking de la mairie'}))[0])
        self.assertFalse(add(BORDEAUX, site, sources=sources({'destination:forward': 'Terminal 2', 'access': 'no'}))[0])
        self.assertFalse(add(geodesy.EnuFrame(45., 3.), site,
                             sources=sources({'destination:forward': 'Terminal 2'}))[0])

    def test_airport_name_is_identification_without_inferred_turn(self):
        site = road([[-100, 2, 18.], [100, 2, 18.]], cls='service')
        [record], _ = add(BORDEAUX, site, sources=sources({'name': "Voie de l’Aéroport"}))
        self.assertEqual(record['roles'], ['identity'])
        self.assertIsNone(record['direction'])
        self.assertEqual(record['labels'], ['Bordeaux–Mérignac'])
        self.assertFalse(add(BORDEAUX, site, sources=sources({'name': "Voie de l’Aéroport", 'service': 'parking_aisle'}))[0])

    def test_terrain_obstructions_and_tile_ownership_apply_before_drawing(self):
        site = road([[-80, 0, 18.], [130, 0, 18.]])
        src = sources({'destination': 'Terminal 3;Dépose Minute'})
        [record], _ = add(BORDEAUX, site, sources=src)
        self.assertLess(record['pos'][1], 0.)
        own_left = (-150., -150., 150., 0.)
        own_right = (-150., 0., 150., 150.)
        self.assertEqual(add(BORDEAUX, site, sources=src, box=own_left)[0], [record])
        self.assertEqual(add(BORDEAUX, site, sources=src, box=own_right)[0], [])
        wall = signplacement.Context([[(-90., -10.), (100., -10.), (100., -4.), (-90., -4.)]])
        self.assertFalse(add(BORDEAUX, site, sources=src, obstacles=wall)[0])
        self.assertFalse(add(BORDEAUX, site, sources=src, ground=lambda x, y: np.full_like(x, 22.))[0])
        self.assertFalse(add(BORDEAUX, site, sources=src, country_at=lambda *_: 'DE')[0])
