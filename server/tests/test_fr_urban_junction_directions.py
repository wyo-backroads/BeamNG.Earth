"""Ordinary French town junctions can sign a verified downstream destination."""
import unittest

import numpy as np

import frlocaldirections
import geodesy
import roads
import signmesh


class FrenchUrbanDirectionsTest(unittest.TestCase):
    def test_paved_t_junction_signs_the_confirmed_turn_in_town(self):
        frame = geodesy.EnuFrame(43.49, -1.48)
        box = (0., 0., 256., 256.)
        spec = roads.Spec(7., 'paved', True, 'secondary', True, dir=1, kmh=50)
        geometry = [
            ('approach', spec, np.array([(10., 90., 0.), (90., 90., 0.)]), frame.lon0),
            ('left', spec, np.array([(90., 90., 0.), (90., 200., 0.)]), frame.lon0),
            ('ahead', spec, np.array([(90., 90., 0.), (220., 90., 0.)]), frame.lon0),
        ]
        lat, lon, _ = frame.enu_to_geodetic(90., 150., 0.)
        sign = dict(lat=float(lat), lon=float(lon), way=2, name='Anglet', kind='begin',
                    direction='forward', bearing=0., ref='D 810')

        def place(entry):
            return frlocaldirections.add(
                frame, geometry, box, lambda *_: True, signmesh.Mesh(),
                way_ids={'approach': 1, 'left': 2, 'ahead': 3}, data=[], town_entries=[entry],
                urban_fn=lambda lat, _: np.ones_like(lat, dtype=bool),
            )

        board, = place(sign)
        self.assertEqual(board['kind'], 'direction')
        self.assertEqual(board['panels'][0]['turn'], 'left')
        self.assertEqual(board['panels'][0]['names'], ['ANGLET'])
        self.assertEqual(board['route'], 'D 810')
        self.assertEqual(place(dict(sign, direction='backward')), [])
        self.assertEqual(place(dict(sign, way=99)), [])
