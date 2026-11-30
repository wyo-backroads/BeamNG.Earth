"""Estimated confirmations need directed road access and defer to measured boards."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import euguardrails
import frdistanceboards as distances
import geodesy
import signroads
from tools import build_fr_distanceboards as builder


FRAME = geodesy.EnuFrame(46., 4.)


def ll(x, y=0.):
    lat, lon, _ = FRAME.enu_to_geodetic(x, y, 0.)
    return [float(lon), float(lat)]


def flat(lat, lon):
    return np.zeros_like(lat)


def route_ll(x, y=0.):
    return 4. + x / (111320. * np.cos(np.radians(46.))), 46. + y / 111132.


def network():
    ids = np.arange(1, 10, dtype=np.int64)
    points = np.asarray([route_ll(0.), route_ll(90000.), route_ll(180000.), route_ll(243000.),
                         route_ll(243400., 1000.), route_ll(0., 21.), route_ll(243000., 21.),
                         route_ll(80000., 2100.), route_ll(120000., 2100.)])
    highway = {'highway': 'motorway', 'oneway': 'yes', 'ref': 'A 26'}
    main = [(100, ids[:2], highway),
            (101, ids[1:3], dict(highway, destination='Saint-Étienne;Reims;Sarrebourg')),
            (102, ids[2:4], dict(highway, destination='Saint-Étienne;Reims;Sarrebourg')),
            (103, ids[5:7], dict(highway, oneway='-1', **{'destination:backward': 'Calais'})),
            (104, ids[7:9], dict(highway, ref='A 4'))]
    links = [(201, ids[3:5], {'highway': 'motorway_link', 'destination': 'Saint-Étienne'})]
    places = [dict(id=uid, name=name, place='city', lon=lon, lat=lat) for uid, name, (lon, lat) in
              [(1, 'Saint-Étienne', points[4]), (2, 'Reims', route_ll(120000., 50.)), (3, 'Sarrebourg', points[8])]]
    return main, links, (ids, points[:, 0], points[:, 1]), places


class DistanceBoardTest(unittest.TestCase):
    def test_samples_follow_same_directed_road_and_require_real_destination_access(self):
        countries = SimpleNamespace(codes_at=lambda points: ['FR'] * len(points))
        rows = builder.build(*network(), countries, {})
        self.assertEqual(len(rows), 3)
        self.assertEqual([r['main_ids'] for r in rows], [[100], [101], [102]])
        self.assertEqual([r['label']['names'] for r in rows], [['Saint-Étienne']] * 3)
        self.assertEqual([r['label']['distances'] for r in rows], [['164'], ['84'], ['4']])
        self.assertEqual([r['label']['routes'] for r in rows], [['A26']] * 3)
        first, second, third = rows
        for a, b in ((first, second), (second, third)):
            self.assertAlmostEqual(builder.metres(np.array(a['point']), np.array(b['point'])), 80000., delta=.2)

        measured = {100: [np.array(first['point'])]}
        self.assertEqual(builder.build(*network(), countries, measured), rows[1:])

    def test_route_break_waits_a_full_interval(self):
        ids = np.arange(1, 7, dtype=np.int64)
        points = np.asarray([route_ll(x) for x in (0., 125000., 125010., 200000., 200010., 281000.)])
        tags = {'highway': 'motorway', 'oneway': 'yes', 'ref': 'A 26', 'destination': 'Reims'}
        main = [(way, ids[start:start+2], tags) for way, start in ((100, 0), (101, 2), (102, 4))]
        _, _, ways, _ = builder.network(main, [], (ids, points[:, 0], points[:, 1]))
        stations = list(builder.potential_stations(ways, {}))
        self.assertEqual([s['way'] for s in stations], [100, 102])
        self.assertGreater(builder.metres(stations[1]['point'], points[4]), 79999.)

    def test_exact_rendered_road_and_measured_confirmation_have_priority(self):
        corridor = [('osm:w100:0', signroads.Spec(11., 'motorway', True, 1),
                     np.array([[-500., 0., 0.], [500., 0., 0.]]), 11.)]
        context = SimpleNamespace(pavements=lambda *args: corridor)
        label = dict(ref='', names=['Saint-Étienne'], routes=['A26'], distances=['20'],
                     colour='blue', fr_estimated_distances=True)
        row = dict(id=-1, point=ll(0.), approach=[ll(-50.), ll(50.)], main_ids=[100], label=label, **{'class': 'motorway'})
        measured = dict(id=-2, through=dict(row, point=ll(50.),
                        label=dict(label, fr_estimated_distances=False)))
        opposite = dict(id=-3, through=dict(measured['through'], approach=row['approach'][::-1]))
        box = (-128., -64., 128., 64.)
        with (patch.object(distances, '_load', return_value=('fixture', distances.Index([row]))),
              patch.object(euguardrails, 'country_at', return_value='FR')):
            def place(objects=(), occupied=(), tile=box):
                return distances.place(FRAME, objects, context, tile, flat, (), False, occupied)

            sign, = place()
            self.assertEqual(sign['kind'], 'confirmation')
            self.assertLess(sign['centre'][1], 0.)
            self.assertEqual(place([measured]), [])
            self.assertEqual(place([opposite]), [sign])
            self.assertEqual(place(occupied=[sign]), [])
            low = (-128., -64., 128., -2.)
            high = (-128., -2., 128., 64.)
            self.assertEqual(place(tile=low) + place(tile=high), [sign])
            corridor[0] = ('osm:w999:0', *corridor[0][1:])
            self.assertEqual(place(), [sign])  # the immutable map can predate the OSM way split
            nearby = corridor[0]
            corridor.append(('osm:w998:0', nearby[1], nearby[2] + [0., 1., 0.], nearby[3]))
            self.assertEqual(place(), [])
            corridor.pop()
            corridor[0] = (nearby[0], nearby[1], nearby[2] + [0., 3., 0.], nearby[3])
            self.assertEqual(place(), [])


if __name__ == '__main__':
    unittest.main()
