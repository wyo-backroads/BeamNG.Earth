"""French mapped fingerposts fit all retained legends pointing down an outlet."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import directionsigns
import euguardrails
import geodesy
import signmesh


class MappedDirectionWidthsTest(unittest.TestCase):
    def test_matched_outlet_width_is_shared_across_relations_and_both_faces(self):
        frame = geodesy.EnuFrame(48.8, 7.8)

        def lonlat(x, y):
            lat, lon, _ = frame.enu_to_geodetic(x, y, 0.)
            return float(lon), float(lat)

        lon, lat = lonlat(0., 9.)

        def relation(ident, direction, labels, **attrs):
            return dict(id=ident, lon=lon, lat=lat, origin=lonlat(0., 0.), towards=lonlat(50.*direction, 0.),
                        labels=labels, **attrs)

        long_name = 'Aire-sur-la-Lys'
        signs = [relation('short-east', 1, ['Aire'], ref='D 343'),
                 relation('short-west', -1, ['Lys']),
                 relation('long-east', 1, [long_name, 'Fruges', 'Discard a longer unplaced legend'], colour='green')]
        source = SimpleNamespace(nearby=lambda *_: signs)
        spec = SimpleNamespace(cls='secondary', link=False, width=6.)
        roads = [('local', spec, np.array([[-70., 0., 0.], [70., 0., 0.]]), 7.8)]

        for detail, top, step, half in ((True, 2.55, .46, .196), (False, 2.5, .38, .161)):
            with self.subTest(detail=detail), patch.object(euguardrails, 'enabled', return_value=detail):
                mesh = signmesh.Mesh()
                with patch.object(mesh, 'direction', wraps=mesh.direction) as draw:
                    posts, records = directionsigns.add(frame, roads, (-100., -100., 100., 100.),
                                                        lambda *_: True, mesh, data=source)
                self.assertEqual(len(posts), 1)
                self.assertEqual([record['id'] for record in records], ['short-east', 'short-west', 'long-east'])
                self.assertEqual(records[-1]['name'], 'Aire-sur-la-Lys; Fruges')
                east_width = signmesh.direction_width(['Aire', long_name, 'Fruges'])
                west_width = signmesh.direction_width(['Lys'])
                self.assertGreater(east_width, west_width)
                self.assertEqual([call.kwargs['width'] for call in draw.call_args_list],
                                 [east_width, east_width, west_width, west_width, east_width, east_width])
                points = np.asarray(mesh.p)
                for i, width in enumerate((east_width, west_width, east_width, east_width)):
                    row = points[abs(points[:, 2] - (top - i*step)) <= half]
                    self.assertAlmostEqual(float(np.ptp(row[:, 0])), width, places=5)
