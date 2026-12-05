"""French AB2 needs a mapped warning or a real side-road control."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import frprioritywarning as ab2
import frregulatorysigns as regulatory
import geodesy
import mapgeom
import signmesh


FRAME = geodesy.EnuFrame(44.589, 6.081)
BOX = (-240., -60., 240., 60.)


def _road(fid, cls, points, *, oneway=False, z=0., urban=False):
    spec = SimpleNamespace(cls=cls, kind='paved', width=8., oneway=oneway, dir=1 if oneway else 0,
                           link=False, urban=urban)
    return fid, spec, np.c_[points, np.full(len(points), z)], 6.08


WEST = _road('west', 'primary', [(-220., 0.), (0., 0.)])
EAST = _road('east', 'primary', [(0., 0.), (220., 0.)])
SIDE = _road('north', 'secondary', [(0., 0.), (0., 94.)])
STOP = ab2.Site('n1', (0., 9.), 'stop', -1)
T = (WEST, EAST, SIDE)


def place(roads=T, sites=(STOP,), box=BOX, **kw):
    mesh = signmesh.Mesh()
    country = kw.pop('country', lambda *_: 'FR')
    signals = kw.pop('signals', np.empty((0, 2)))
    found = ab2.add(FRAME, roads, box, country, mesh, mapped_sites=sites, signals=signals, **kw)
    return found, mesh


class PointPriorityTest(unittest.TestCase):
    def test_stopped_side_arm_fits_one_warning_each_verified_through_direction(self):
        signs, mesh = place()
        self.assertEqual(len(signs), 2)
        self.assertEqual({s['code'] for s in signs}, {'AB2'})
        self.assertEqual({s['distance_to_entry_m'] for s in signs}, {150})
        self.assertEqual({tuple(s['into']) for s in signs}, {(-1., 0.), (1., 0.)})
        self.assertEqual({(round(s['pos'][0]), round(s['pos'][1])) for s in signs}, {(-150, -6), (150, 6)})
        self.assertTrue({signmesh.WHITE, signmesh.RED, signmesh.print_ink(signmesh.BLACK)} <= set(mesh.tm))
        self.assertTrue(np.isfinite(mesh.p).all())

    def test_entire_through_priority_must_be_proven(self):
        south = _road('south', 'secondary', [(0., 0.), (0., -90.)])
        main_stop = ab2.Site('n2', (-8., 0.), 'yield')
        all_way = ab2.Site('n3', (0., 7.), 'stop', -1, all_way=True)
        reverse = ab2.Site('n4', (0., 9.), 'stop', 1)
        overpass = _road('north', 'secondary', [(0., 0.), (0., 90.)], z=5.)
        for paths, sites in ((T, ()), (T, (STOP, main_stop)), (T, (all_way,)), (T, (reverse,)),
                             ((*T, south), (STOP,)), ((WEST, EAST, overpass), (STOP,))):
            self.assertEqual(place(paths, sites)[0], [], (paths[-1][0], sites))
        self.assertEqual(place(signals=np.array([[1., 1.]]))[0], [])
        self.assertEqual(place(roundabouts={'north'})[0], [])
        self.assertEqual(place(country=lambda *_: 'BE')[0], [])

    def test_side_road_resampling_near_its_endpoint_stays_one_approach(self):
        side = _road('north', 'secondary', [(0., 0.), (0., 0.85), (0., 94.)])
        yield_site = ab2.Site('n12858526424', (0., 9.), 'yield', -1)
        signs, _ = place((WEST, EAST, side), sites=(yield_site,))
        self.assertEqual({tuple(s['into']) for s in signs}, {(-1., 0.), (1., 0.)})
        self.assertEqual({s['source'] for s in signs}, {'side-road-controls'})

    def test_scoped_explicit_nodes_and_signed_road_context(self):
        lat, lon, _ = FRAME.enu_to_geodetic(-148., -6., 0.)
        source = mapgeom.build('infrastructure', np.array(['sign']), [(mapgeom.POINT, [[np.array([[lon, lat]])]])])
        source.attrs.update({'class': np.array(['traffic_sign']), 'src_record': np.array(['n20@2']),
                             'tags': np.array(['{"traffic_sign":"FR:AB2;M1[150 m]","direction":"270"}'])})
        known, = ab2.mapped(FRAME, [source, source])
        self.assertEqual((known.ident, known.kind, known.bearing), ('n20', 'warning', 270.))
        signs, _ = place(sites=(known, STOP))
        self.assertEqual({(s['source'], tuple(s['into'])) for s in signs},
                         {('mapped', (1., 0.)), ('side-road-controls', (-1., 0.))})
        self.assertTrue(ab2.has_controls([known], BOX))
        self.assertEqual(place(sites=(known,), country=lambda *_: None)[0], [])

    def test_bundled_ab2_suppresses_only_its_own_inferred_approach(self):
        site = regulatory.Site('n21', (-148., -6.), (regulatory.Face('AB2'),), side=1)
        with patch.object(regulatory, 'nearby', return_value=[site]):
            anchors = regulatory.priority_anchors(FRAME, BOX, T, {})
        [point, travel], = anchors
        self.assertEqual(tuple(point), (-148., 0.))
        self.assertEqual(tuple(travel), (1., 0.))
        signs, _ = place(mapped_anchors=anchors, render_explicit=False)
        [inferred] = signs
        self.assertEqual(inferred['into'], [-1., 0.])
        self.assertEqual(inferred['source'], 'side-road-controls')

    def test_tile_border_has_one_owner_and_occupied_board_uses_a_safe_station(self):
        full, _ = place()
        west = (-240., -60., -148., 60.)
        east = (-148., -60., 240., 60.)
        self.assertEqual(place(box=west)[0]+place(box=east)[0], full)
        relocated, _ = place(occupied=(full[0]['pos'],))
        self.assertEqual(sorted(s['distance_to_entry_m'] for s in relocated), [140, 150])
        permanent = ab2.Site('n5', (-110., -6.), 'permanent')
        single, = place(sites=(STOP, permanent))[0]
        self.assertEqual(single['into'], [-1., 0.])


if __name__ == '__main__':
    unittest.main()
