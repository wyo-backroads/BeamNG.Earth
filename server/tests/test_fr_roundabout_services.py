"""City-service arrows follow real directed access paths."""
import json
import unittest
from unittest.mock import patch

import numpy as np

import euguardrails
import frlocaldirections
import frroadmesh
import frroundaboutservices as services
import geodesy
import mapdata
import mapgeom
import roads
import signmesh


class RoundaboutServicesTest(unittest.TestCase):
    def setUp(self):
        self.frame = geodesy.EnuFrame(47.31, -1.54)
        self.ring = [(-25., 0.), (0., -25.), (25., 0.), (0., 25.), (-25., 0.)]
        self.roads = [
            self.road('ring', self.ring),
            self.road('north', [(0., 25.), (0., 60.), (0., 68.)]),
            self.road('east', [(25., 0.), (95., 0.), (95., 105.)]),
            self.road('connector', [(95., 105.), (14., 105.)]),
            self.road('south', [(0., -25.), (0., -100.)]),
        ]
        self.graph = frlocaldirections.RoadGraph(self.roads, {}, {'ring': 1})
        arms = self.graph.arms(np.array([-25., 0.]), .3)
        self.ring_path, closed = frlocaldirections._ring_path(self.graph, next(a for a in arms if a.sense == 1))
        self.assertTrue(closed)

    @staticmethod
    def road(ident, points):
        spec = roads.Spec(6., 'paved', True, 'secondary', True, dir=1)
        return ident, spec, np.c_[points, np.zeros(len(points))], -1.54

    def places(self, rows):
        xy = np.asarray([xy for _, _, xy, _ in rows])
        la, lo, _ = self.frame.enu_to_geodetic(*xy.T, 0.)
        places = mapgeom.build('places', np.array([key for key, *_ in rows]),
                               [(mapgeom.POINT, [[np.array([[lon, lat]])]]) for lat, lon in zip(la, lo)])
        places.attrs['name'] = np.array([name for _, name, _, _ in rows])
        places.attrs['tags'] = np.array([json.dumps(tags) for _, _, _, tags in rows])
        return places

    def supplement(self, places, known=()):
        return services.supplement(self.frame, self.graph, [(self.ring_path, list(known))],
                                   (-115., -115., 115., 115.), lambda *_: True,
                                   lambda arm: arm.spec.urban, lambda: ((), (places,)))[0][1]

    def test_named_facility_follows_directed_connector_instead_of_its_bearing(self):
        places = self.places([
            ('park', 'Unnamed place', (13., 113.), {'amenity': 'parking', 'capacity': '80',
                                                  'name:fr': 'Parking des Halles', 'name:eu': 'Merkatu Zaharra'}),
            ('private', 'Clinique', (2., 50.), {'amenity': 'hospital', 'access': 'private'}),
            ('tiny', 'Halte minute', (2., -65.), {'amenity': 'parking', 'capacity': '6'}),
        ])
        with patch.object(euguardrails, 'enabled', return_value=True):
            places = mapdata.slim_places(places)
        [(arm, panel)] = self.supplement(places)
        self.assertEqual(self.graph.ids[arm.part], 'east')
        self.assertEqual(panel['names'], ('des Halles', 'Merkatu Zaharra'))
        self.assertEqual(panel['symbol'], 'parking')

    def test_mapped_label_takes_precedence_on_the_whole_circle(self):
        labels = self.places([('park', 'Parking des Halles', (13., 113.), {'amenity': 'parking'})])
        north = next(arm for arm in frlocaldirections._ring_legs(self.graph, self.ring_path)
                     if self.graph.ids[arm.part] == 'north')
        mapped = {'names': ['Parking des Halles'], 'source': 'relation'}
        self.assertEqual(self.supplement(labels, [(north, mapped)]), [(north, mapped)])

    def test_rural_roundabout_does_not_load_extra_places(self):
        def sources():
            self.fail('Rural roundabouts should not load city-service data')

        found = services.supplement(self.frame, self.graph, [(self.ring_path, [])],
                                    (-115., -115., 115., 115.), lambda *_: True, lambda _: False, sources)
        self.assertEqual(found, [(self.ring_path, [])])

    def test_multilingual_service_panel_is_one_arrow_face(self):
        panel = {'names': ['Tourist office', 'Turismo bulegoa', 'Ofici de torisme'], 'turn': 'right',
                 'source': 'reviewed', 'local': True, 'stack_rows': True, 'symbol': 'information'}
        layout = frroadmesh.local_layout([panel])
        self.assertEqual(len(layout[0]), 1)
        self.assertEqual(layout[0][0][1], panel['names'])
        mesh = signmesh.Mesh()
        frroadmesh.local_direction(mesh, (0., 0., 0.), np.array([0., 1.]), layout)
        self.assertTrue(np.isfinite(mesh.p).all())
        self.assertIn(signmesh.print_ink(signmesh.BLUE), mesh.tm)
