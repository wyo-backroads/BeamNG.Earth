"""Millau's photographed sign faces follow their own directed A75 approaches."""

from types import SimpleNamespace
from unittest import TestCase, mock

import numpy as np

import euguardrails
import exitsigns
import frmillau_signs
import frscenery
import frservices
import geodesy
import signmesh
import signroads


FRAME = geodesy.EnuFrame(44.066, 3.0255)
BOX = (-200., -200., 200., 200.)
MAIN = signroads.Spec(10., 'motorway', True, 1)


def flat(lat, lon):
    return np.zeros_like(lat)


class MillauDetailSignsTest(TestCase):
    def setUp(self):
        country = mock.patch.object(euguardrails, 'country_at', return_value='FR')
        country.start()
        self.addCleanup(country.stop)
        self.sites = {r['kind']: r for r in frscenery.records(FRAME, BOX)
                      if r['kind'] in frmillau_signs.KINDS}
        north = exitsigns._xy(FRAME, self.sites[frmillau_signs.SERVICE]['approach'])
        south = exitsigns._xy(FRAME, self.sites[frmillau_signs.LARZAC]['approach'])
        self.roads = signroads.Pavements([
            ('osm:w4296811:north', MAIN, np.column_stack((north, np.zeros(len(north)))), MAIN.width),
            ('osm:w472304180:south', MAIN, np.column_stack((south, np.zeros(len(south)))), MAIN.width),
        ])
        self.context = SimpleNamespace(pavements=lambda *_: self.roads)

    def test_catalogued_faces_own_the_right_shoulder_of_each_direction_once(self):
        nearby = list(self.sites.values())
        whole = frscenery.placements(FRAME, self.context, BOX, flat, sites=nearby)
        self.assertEqual({p['kind'] for p in whole}, frmillau_signs.KINDS)
        station = {p['kind']: p for p in whole}
        north = station[frmillau_signs.SERVICE]
        south = station[frmillau_signs.LARZAC]
        self.assertGreater(north['travel'][1], .95)
        self.assertLess(south['travel'][1], -.90)
        self.assertGreater(north['centre'][0], north['road_point'][0])
        self.assertLess(south['centre'][0], south['road_point'][0])
        self.assertEqual(north['distance_m'], 3000)
        self.assertGreater(north['road_point'][1], south['road_point'][1])
        split = (BOX[:2] + (0., BOX[3]), (0., BOX[1]) + BOX[2:])
        separated = [p['id'] for box in split
                     for p in frscenery.placements(FRAME, self.context, box, flat, sites=nearby)]
        self.assertCountEqual(separated, [p['id'] for p in whole])

    def test_boards_do_not_snap_to_reversed_road_rows(self):
        reversed_roads = signroads.Pavements([(fid, spec._replace(dir=-1), line, width)
                                             for fid, spec, line, width in self.roads])
        ctx = SimpleNamespace(pavements=lambda *_: reversed_roads)
        self.assertEqual(frscenery.placements(FRAME, ctx, BOX, flat, sites=list(self.sites.values())), [])

    def test_production_mesh_draws_the_five_confirmed_tiles_and_original_green_art(self):
        whole = frscenery.placements(FRAME, self.context, BOX, flat, sites=list(self.sites.values()))
        by_kind = {sign['kind']: sign for sign in whole}
        with mock.patch.object(signmesh.Mesh, 'text', autospec=True, side_effect=signmesh.Mesh.text) as labels, \
                mock.patch.object(frservices, '_plate_icon', wraps=frservices._plate_icon) as tiles:
            _, triangles, _, palette, used = frscenery.mesh(whole, (0., 0., 0.))
        self.assertGreater(len(triangles), 300)
        self.assertTrue({'bne_fr_highway_green', 'bne_fr_sign_ink_scenic_cream', 'bne_sign_blue'}
                        <= set(np.asarray(palette)[used]))
        texts = {call.args[1] for call in labels.call_args_list}
        self.assertTrue({'Aire du viaduc de Millau', '3 km', 'le Larzac'} <= texts)
        self.assertEqual(tuple(call.args[1] for call in tiles.call_args_list), frmillau_signs.AMENITIES)
        for sign in by_kind.values():
            self.assertTrue(np.all(sign['bases'] < sign['bottom']))
