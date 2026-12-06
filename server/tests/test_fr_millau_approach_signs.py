import unittest
from unittest.mock import patch

import numpy as np

import exitsigns
import frmillauapproachsigns as paired
import frregulatory
import frregulatorymesh
import frscenery
import frscenery_signs as art
import geodesy
import signmesh
import signroads


def terrain(lat, lon):
    return np.full_like(lat, 680.)


class Carriageways:
    def __init__(self, site, separation):
        _, _, _, direction, ways = site
        travel = np.asarray(direction)
        right = np.array([travel[1], -travel[0]])
        line = np.column_stack((np.array([-80., 80.])[:, None] * travel, np.zeros(2)))
        own = signroads.Spec(10.4, 'motorway', True, 1, False, 110, 0, (), 10.1, 2, .6, 'paved', 0.)
        self.rows = [(f'osm:w{ways[0]}:A75', own, line, own.width),
                     ('osm:w4296810:A75-other', own._replace(dir=-1), line-np.r_[separation*right, 0.], own.width)]

    def pavements(self, frame, points, left_hand):
        return self.rows


class MillauApproachSignsTest(unittest.TestCase):
    def setUp(self):
        self.site = paired.STATIONS[2]
        self.frame = geodesy.EnuFrame(*self.site[2][::-1])
        self.box = (-35., -35., 35., 35.)

    def test_b33_pair_is_owned_once_and_uses_the_end_of_110_face(self):
        context = Carriageways(self.site, 14.)
        with patch('euguardrails.country_at', return_value='FR'), patch.object(paired, 'STATIONS', (self.site,)):
            pair, = paired.placements(self.frame, self.box, context, terrain)
        self.assertEqual([s['side'] for s in pair], [1, -1])
        self.assertTrue(all(s['kind'] == 'end_speed' and s['kmh'] == 110 for s in pair))
        self.assertEqual(len(paired.owned(self.box, [pair])), 2)
        x = (pair[0]['centre'][0]+pair[1]['centre'][0])/2.
        boxes = [(-35., -35., x, 35.), (x, -35., 35., 35.)]
        self.assertEqual(sorted(len(paired.owned(box, [pair])) for box in boxes), [0, 2])
        with patch.object(frregulatorymesh, 'draw', wraps=frregulatorymesh.draw) as draw:
            mesh = frregulatory.mesh(pair, (0., 0., 0.))
        self.assertIsNotNone(mesh)
        self.assertEqual([(call.args[1], call.kwargs['speed']) for call in draw.call_args_list],
                         [('B33', 110), ('B33', 110)])

    def test_narrow_median_keeps_the_outer_face_and_claims_only_the_signed_direction(self):
        with patch('euguardrails.country_at', return_value='FR'), patch.object(paired, 'STATIONS', (self.site,)):
            pair, = paired.placements(self.frame, self.box, Carriageways(self.site, 10.7), terrain)
        outer, = pair
        direction, at = outer['travel'], outer['road_point']
        native = np.zeros((4, 12))
        native[:, 2:4] = [direction, -direction, direction, direction]
        native[:, 4] = [130, 130, 110, 90]
        native[:, 6:8] = [at, at, at - 100.*direction, at]
        results = paired.native(native, [pair])
        np.testing.assert_allclose(results, native[1:])

    def test_bridgehead_catalogue_replaces_only_the_exact_tarn_board(self):
        frame = geodesy.EnuFrame(44.080, 3.022)
        rows = frscenery.records(frame, (-600., -2200., 600., 2200.))
        millau = [s for s in rows if s['id'].startswith('a75-millau')]
        self.assertEqual(sum(s['kind'] == 'emergency_shoulder' for s in millau), 4)
        self.assertEqual(sum(s.get('detail') == 'millau' for s in millau), 2)
        old = next(s for s in rows if s['id'] == 'river-w30951059-w4296812')
        other = dict(old, id='another', source=[{'feature': 'w13'}])
        self.assertEqual(frscenery._river_priority(frame, [old, other]), {'another'})

    def test_art_contains_the_original_inscriptions_three_waves_and_the_video_plate(self):
        mesh = signmesh.Mesh()
        with (patch.object(art, '_millau_legend', wraps=art._millau_legend) as lettering,
              patch.object(art, '_waves', wraps=art._waves) as water):
            self.assertTrue(art.draw(mesh, 'viaduct', (0, 0, 0), (0, 1), legend='Viaduc de Millau', detail='millau'))
            self.assertTrue(art.draw(mesh, 'emergency_shoulder', (0, 30, 0), (0, 1)))
        self.assertEqual([call.args[1] for call in lettering.call_args_list],
                         ['Viaduc de Millau', 'longueur : 2,5 km', 'Le Tarn', *art.MILLAU_VIDEO, *art.MILLAU_NOTICE])
        self.assertEqual(len(water.call_args.args[3]), 3)
        self.assertGreater(len(mesh.t), 0)
