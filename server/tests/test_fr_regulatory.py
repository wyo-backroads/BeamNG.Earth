"""French exit-arrow and bridge plates follow the directed road they apply to."""
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, mock

import numpy as np

import frregulatory as rules
import frroadmesh
import geodesy
import mapgeom
import signmesh
import signroads
import signstream


FRAME = geodesy.EnuFrame(44.8, 4.31)
BOX = (-175., -85., 113., 55.)
MAIN = signroads.Spec(10., 'motorway', True, 1, lanes=2)
LINK = MAIN._replace(width=5.4, link=True, lanes=1)


def flat(lat, lon):
    return np.zeros_like(lat)


def pavement(ident, spec, points):
    return ident, spec, np.column_stack((points, np.zeros(len(points)))), spec.width


def feature(path):
    lat, lon, _ = FRAME.enu_to_geodetic(path[:, 0], path[:, 1], 0.)
    geom = mapgeom.build('roads', np.asarray(['ramp']), [(mapgeom.LINE, [[np.column_stack((lon, lat))]])])
    geom.rules['subclass'] = mapgeom.RuleTable(np.array([0], np.int32), np.array(['link']),
                                             np.array([0.]), np.array([1.]))
    geom.rules['max_speed_kmh'] = mapgeom.RuleTable(np.array([0], np.int32), np.array([70.]),
                                                  np.array([0.]), np.array([1.]))
    return geom


class FrenchRegulatoryTest(TestCase):
    def test_unlabelled_exit_keeps_its_speed_and_flags_its_own_bridge(self):
        drive = np.array([(20., 0.), (51., -9.), (90., -38.), (160., -40.)])
        roads = signroads.Pavements([pavement('main', MAIN, [(-210., 0.), (215., 0.)]),
                                    pavement('ramp', LINK, drive[:3])])
        context = SimpleNamespace(pavements=lambda *_: roads)
        bridge = {'n': drive[2:], 'w': LINK.width, 'deck': True, 'bridge_road': LINK, 'bridge_id': 'ramp'}
        with (mock.patch.object(signroads, 'cell_specs', return_value=[LINK]),
              mock.patch('euguardrails.country_at', return_value='FR')):
            feats = feature(drive)
            signs = rules.placements(FRAME, context, feats, BOX, flat, (bridge,))
            normal = rules.placements(FRAME, context, feats, BOX, flat)
            tiles = (BOX[0], BOX[1], -30., BOX[3]), (-30., BOX[1], BOX[2], BOX[3])
            split = [sign for tile in tiles for sign in rules.placements(FRAME, context, feats, tile, flat, (bridge,))]
        self.assertEqual([s['kind'] for s in normal], ['exit_speed'])
        arrow, limit, deck_limit = signs
        self.assertEqual((arrow['kind'], arrow['kmh'], arrow['side']), ('exit_speed', 70, 1))
        self.assertEqual((limit['kind'], deck_limit['kind']), ('exit_weight', 'weight'))
        self.assertLess(arrow['road_point'][0], 20.)
        self.assertLess(deck_limit['road_point'][1], 0.)
        self.assertCountEqual([(s['kind'], s['centre']) for s in split], [(s['kind'], s['centre']) for s in signs])

    def test_bridge_does_not_apply_to_a_parallel_road_under_it(self):
        spec = MAIN._replace(oneway=False, dir=0, cls='secondary')
        below = pavement('below', spec, [(-150., 3.), (175., 3.)])
        span = {'n': np.array([[0., 0.], [65., 0.]]), 'w': 8., 'deck': True, 'bridge_road': spec, 'bridge_id': 'deck'}
        context = SimpleNamespace(pavements=lambda *_: signroads.Pavements([below]))
        self.assertEqual(rules.placements(FRAME, context, None, BOX, flat, (span,)), [])

    def test_a_joined_osm_speed_takes_precedence_over_the_ramp_estimate(self):
        path = np.array([(0., 0.), (35., -1.), (70., -8.)])
        feats = feature(path)
        del feats.rules['max_speed_kmh']
        feats.attrs['osm_maxspeed'] = np.array([50.])
        self.assertEqual(rules._ramp_speed(feats, 0, LINK, path), 50)

    def test_mesh_prints_both_weight_tabs_and_speed_reminders(self):
        mesh = signmesh.Mesh()
        with mock.patch.object(frroadmesh, 'lettering', wraps=frroadmesh.lettering) as printed:
            for i, kind in enumerate(('exit_speed', 'weight', 'exit_weight', 'rappel')):
                rules.draw_sign(mesh, dict(kind=kind, centre=(i*10., 0., 0.), travel=(0., 1.), bottom=2.3,
                                           kmh=110, side=-1))
        self.assertEqual([call.args[1] for call in printed.call_args_list], ['110', '3,5 t', '3,5 t', '110', 'RAPPEL'])
        data = (np.asarray(mesh.p), np.asarray(mesh.t), np.asarray(mesh.uv), signmesh.MATERIALS, np.asarray(mesh.tm))
        with TemporaryDirectory() as tmp:
            self.assertEqual(signstream.write_tile(tmp, '/qa', 1, 0, 0, (data,))[1], 1)
