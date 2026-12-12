"""French local services use the accessible street, one post and a single tile owner."""
import unittest
from unittest.mock import patch

import numpy as np

import frruralservices as services
import geodesy
import mapdata
import mapgeom
import roads
import signmesh

FRAME = geodesy.EnuFrame(47., 2.)
BOX = (-120., -110., 120., 110.)


def road(fid, coords, cls='residential', direction=0, z=0.):
    spec = roads.Spec(6., 'paved', True, cls, bool(direction), dir=direction, kmh=30)
    return fid, spec, np.c_[coords, np.full(len(coords), z)], 2.


def destinations(*rows):
    geometry = []
    for position, *_ in rows:
        lat, lon, _ = FRAME.enu_to_geodetic(*position, 0.)
        geometry.append((mapgeom.POINT, [[np.array([[lon, lat]])]]))
    f = mapgeom.build('places', np.array([f'p{i}' for i in range(len(rows))]), geometry)
    for i, key in enumerate(('name', 'basic_category', 'tags', 'operating_status'), 1):
        f.attrs[key] = np.array([r[i] for r in rows])
    with patch('euguardrails.enabled', return_value=True):
        return mapdata.slim_places(f)


class TownServicesTest(unittest.TestCase):
    def setUp(self):
        self.main = road('in', [(-140., 0.), (0., 0.), (130., 0.)], 'secondary')
        self.north = road('turn', [(0., 0.), (0., 60.)], direction=1)
        self.continue_north = road('further', [(0., 60.), (0., 97.)])
        self.south = road('right', [(0., 0.), (0., -80.)])
        self.roads = [self.main, self.north, self.continue_north, self.south]
        self.places = destinations(
            ((0., 97.), 'Église Saint-Jean', 'church', '{}', ''),
            ((4., 95.), 'Eglise Saint-Jean', 'church', '{}', ''),
            ((3., 79.), '', '', '{"amenity":"townhall","name:fr":"Mairie"}', ''),
            ((0., -79.), 'Salle des Fêtes', 'community_center', '{}', ''),
            ((1., -76.), 'École fermée', 'school', '{}', 'permanently_closed'),
            ((2., -73.), 'Parking privé', 'parking', '{"access":"private"}', ''),
            ((2., -75.), '', 'shop', '{}', ''))

    def add(self, box=BOX, country='FR', **kw):
        return services.add(FRAME, self.roads, box, signmesh.Mesh(), places=(self.places,),
                            country_at=lambda *_: country, **kw)

    def test_slim_places_competing_turns_and_shared_pole(self):
        self.assertTrue(services.needs_sources(self.roads, BOX))
        self.assertFalse(self.places.attrs)
        with patch.object(signmesh.Mesh, 'box', autospec=True) as pole:
            signs = self.add()
        self.assertEqual(len(signs), 2)
        self.assertEqual(pole.call_count, 2)
        for sign in signs:
            self.assertEqual(sign['kind'], 'fr-town-service')
            self.assertEqual(len(sign['panels']), 3)
            north, south = ('left', 'right') if sign['pos'][0] < 0. else ('right', 'left')
            self.assertEqual({row['names'][0]: row['turn'] for row in sign['panels']},
                             {'Église Saint-Jean': north, 'Mairie': north, 'Salle des Fêtes': south})

    def test_tile_ownership_and_existing_panel(self):
        whole = self.add()
        split = self.add((-120., -110., 0., 110.)) + self.add((0., -110., 120., 110.))
        self.assertEqual(len(whole), 2)
        self.assertCountEqual(whole, split)
        existing = [{'kind': 'direction', 'pos': [-9., -4., 0.], 'panels': [{'names': ['Mairie']}]}]
        filtered = self.add(records=existing)
        self.assertEqual(len(filtered), 2)
        for sign in filtered:
            self.assertNotIn('Mairie', sign['name'])

    def test_no_unreachable_amenities_or_roundabout_stacks(self):
        self.assertFalse(self.add(country='BE'))
        self.assertFalse(self.add(roundabouts={'turn': 1}))
        self.roads[1] = road('turn', [(0., 0.), (0., 60.)], direction=-1)
        self.assertFalse(self.add())
        self.roads[1] = road('turn', [(0., 0.), (0., 60.)], z=6.)
        self.assertFalse(self.add())

    def test_service_driveways_and_solo_tertiary_do_not_request_town_context(self):
        drive = road('drive', [(0., 0.), (0., 78.)], 'service')
        self.assertFalse(services.needs_sources([self.main, drive], BOX))
        self.assertFalse(services.needs_sources([road('D12', [(0., 0.), (90., 40.)], 'tertiary')], BOX))

    def test_no_turn_via_trunk_or_motorway_ramp(self):
        self.places = destinations(((0., 140.), 'École des Arts', 'school', '{}', ''),
                                   ((0., 162.), 'Cimetière du Sud', 'cemetery', '{}', ''))
        fid, spec, line, lon = road('expressway', [(0., 60.), (0., 182.)], 'trunk')
        for connection in (spec, spec._replace(cls='secondary', link=True)):
            self.roads = [self.main, self.north, (fid, connection, line, lon)]
            self.assertFalse(self.add())

    def test_polygon_frontage_and_named_destinations_only(self):
        ring = np.array([(9., 33.), (155., 33.), (155., 95.), (9., 95.), (9., 33.)])
        lat, lon, _ = FRAME.enu_to_geodetic(*ring.T, 0.)
        land = mapgeom.build('land_use', np.array(['plage']), [(mapgeom.POLYGON, [[np.c_[lon, lat]]])])
        land.attrs.update(tags=np.array(['{"natural": "beach", "name": "Plage du Port"}']))
        self.places = destinations(((0., -79.), 'Église', 'place_of_worship', '{}', ''),
                                   ((0., 82.), '', 'beach', '{}', ''),
                                   ((0., 65.), 'Stationnement', 'parking', '{"capacity":"4"}', ''))
        signs = self.add(land_use=(land,))
        self.assertEqual(len(signs), 2)
        for sign in signs:
            self.assertEqual({row['names'][0] for row in sign['panels']}, {'Église', 'Plage du Port'})

    def test_route_follows_curve_instead_of_destination_bearing(self):
        self.roads = [self.main, self.north, road('curve', [(0., 60.), (76., 60.), (76., -75.)])]
        self.places = destinations(((76., -74.), 'École des Arts', 'school', '{}', ''),
                                   ((76., -52.), 'Cimetière du Sud', 'cemetery', '{}', ''))
        signs = self.add()
        self.assertEqual(len(signs), 2)
        for sign in signs:
            turn = 'left' if sign['pos'][0] < 0. else 'right'
            self.assertEqual({row['turn'] for row in sign['panels']}, {turn})
