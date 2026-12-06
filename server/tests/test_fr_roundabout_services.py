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

    def test_city_services_follow_access_roads_and_fit_on_exit_arrows(self):
        places = self.places([
            ('airport', 'Aérogare des Rives', (94., 69.), {'aeroway': 'terminal'}),
            ('cathedral', 'Cathédrale Saint-Pierre', (13., 113.), {'amenity': 'place_of_worship'}),
            ('library', 'Médiathèque des Tilleuls', (49., 2.), {'amenity': 'library'}),
            ('centre', 'Centre-ville', (2., 62.), {'place': 'city_centre'}),
            ('hospital', 'Hôpital des Rives', (3., 51.), {'amenity': 'hospital'}),
            ('harbour', 'Port des Rives', (2., -77.), {'class': 'harbour'}),
            ('private', 'Bibliothèque du personnel', (1., -49.), {'amenity': 'library', 'access': 'employees'}),
            ('runway', 'Piste principale', (2., -60.), {'aeroway': 'runway', 'class': 'airport'}),
        ])
        with patch.object(euguardrails, 'enabled', return_value=True):
            slim = mapdata.slim_places(places)
        supported = self.supplement(slim)
        self.assertEqual({p['names'][0]: (self.graph.ids[a.part], p['symbol']) for a, p in supported}, {
            'Aérogare des Rives': ('east', 'airport'),
            'Cathédrale Saint-Pierre': ('east', 'monument'),
            'Médiathèque des Tilleuls': ('east', None),
            'Centre-ville': ('north', None),
            'Hôpital des Rives': ('north', 'hospital'),
            'Port des Rives': ('south', None),
        })
        mesh = signmesh.Mesh()
        with patch.object(frroadmesh, 'pictogram', wraps=frroadmesh.pictogram) as pictograms:
            records = frlocaldirections.add(self.frame, self.roads, (-115., -115., 115., 115.), lambda *_: True, mesh,
                                           data=[], roundabouts={'ring': 1}, city_service_sources=lambda: ((slim,),))
        exits = [record for record in records if record['kind'] == 'direction-exit']
        east, = [record for record in exits if record['id'].startswith('exit/east/')]
        self.assertEqual({name for row in east['panels'] for name in row['names']},
                         {'Aérogare des Rives', 'Cathédrale Saint-Pierre', 'Médiathèque des Tilleuls'})
        self.assertEqual({call.args[1] for call in pictograms.call_args_list}, {'airport', 'hospital', 'monument'})

    def test_airport_areas_and_military_airfields_do_not_supply_public_access(self):
        xy = np.array([(35., 5.), (65., 5.), (65., -5.), (35., -5.), (35., 5.)])
        la, lo, _ = self.frame.enu_to_geodetic(*xy.T, 0.)
        area = mapgeom.build('land_use', np.array(['airport-area']),
                             [(mapgeom.POLYGON, [[np.c_[lo, la]]])])
        area.attrs['tags'] = np.array([json.dumps({'aeroway': 'aerodrome', 'name': 'Aéroport des Rives'})])
        points = self.places([
            ('military', 'Base aérienne des Rives', (49., 2.), {'aeroway': 'aerodrome', 'operator:type': 'military'}),
            ('public', 'Aéroport des Rives', (2., -61.), {}),
        ])
        points.attrs['basic_category'] = np.array(['airport', 'airport'])
        rows = services.supplement(self.frame, self.graph, [(self.ring_path, [])], (-115., -115., 115., 115.),
                                   lambda *_: True, lambda a: a.spec.urban, lambda: ((area,), (points,)))[0][1]
        (arm, panel), = rows
        self.assertEqual((self.graph.ids[arm.part], panel['names'], panel['symbol']),
                         ('south', ('Aéroport des Rives',), 'airport'))

    def test_rural_roundabout_does_not_load_extra_places(self):
        def sources():
            self.fail('Rural roundabouts should not load city-service data')

        found = services.supplement(self.frame, self.graph, [(self.ring_path, [])],
                                    (-115., -115., 115., 115.), lambda *_: True, lambda _: False, sources)
        self.assertEqual(found, [(self.ring_path, [])])

    def test_intermediate_roundabout_signs_a_reachable_service_but_quiet_circle_skips_lookup(self):
        places = self.places([('library', 'Médiathèque du Parc', (1., 41.), {'amenity': 'library'})])
        for cls in ('tertiary', 'residential'):
            with self.subTest(cls=cls):
                rows = [(key, spec._replace(cls=cls), line * .5, lon) for key, spec, line, lon in self.roads]
                graph = frlocaldirections.RoadGraph(rows, {}, {'ring': 1})
                at = np.array([-12.5, 0.])
                entry = next(a for a in graph.arms(at, .3) if a.ring and a.sense == 1)
                path, closed = frlocaldirections._ring_path(graph, entry)
                self.assertTrue(closed)

                def sources():
                    self.assertEqual(cls, 'tertiary')
                    return ((places,),)

                (_, panels), = services.supplement(self.frame, graph, [(path, [])], (-65., -65., 65., 65.),
                                                   lambda *_: True, lambda arm: arm.spec.urban, sources)
                if cls == 'residential':
                    self.assertEqual(panels, [])
                else:
                    (outlet, panel), = panels
                    self.assertEqual(graph.ids[outlet.part], 'north')
                    self.assertEqual(panel['names'], ('Médiathèque du Parc',))

    def test_advance_board_tile_sees_same_services_even_if_it_owns_no_exits(self):
        museum = self.places([('museum', 'Musée du Canal', (54., 2.), {'tourism': 'museum'})])
        rows = [(key, spec._replace(oneway=False) if key == 'north' else spec, line, lon)
                for key, spec, line, lon in self.roads]
        graph = frlocaldirections.RoadGraph(rows, {}, {'ring': 1})
        at = np.array([-25., 0.])
        entry = next(a for a in graph.arms(at, .3) if a.ring and a.sense == 1)
        path, closed = frlocaldirections._ring_path(graph, entry)
        self.assertTrue(closed)

        def signs(box):
            (_, panels), = services.supplement(self.frame, graph, [(path, [])], box, lambda *_: True,
                                               lambda arm: arm.spec.urban, lambda: ((museum,),))
            return [(graph.ids[outlet.part], panel['names']) for outlet, panel in panels]

        expected = [('east', ('Musée du Canal',))]
        self.assertEqual(signs((-25., 0., 25., 60.)), expected)
        self.assertEqual(signs((-25., 95., 25., 185.)), expected)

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
