"""French B14 and RAPPEL divider replicas keep their original directed shoulders."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import frregulatory
import frspeedmedian
import frspeedsurvey
import geodesy
import mapgeom
import signroads
import speedsigns


FRAME = geodesy.EnuFrame(48.2, 1.5)
BOX = (0., 0., 128., 128.)


def flat(lat, lon):
    return np.zeros_like(lat)


def highway(y, *, fid='a16-east', width=14., direction=1, cls='motorway', link=False):
    return fid, signroads.Spec(width, cls, True, direction, link, kmh=110.), np.array(
        [[-200., y, 0.], [200., y, 0.]]), width


def speed(y, *, rank=7, x=10., kind=0):
    return [x, y-10., 1., 0., 90., 3., x, y, 0., kind, 110., rank]


class FrenchMedianSpeedTest(unittest.TestCase):
    def setUp(self):
        country = patch('euguardrails.country_at', return_value='FR')
        self.addCleanup(country.stop)
        country.start()

    def _place(self, rows, signs, rappels=(), decks=()):
        context = SimpleNamespace(pavements=lambda *_: signroads.Pavements(rows))
        return frspeedmedian.placements(FRAME, BOX, context, flat, np.asarray(signs).reshape(-1, 12), rappels, decks)

    def test_narrow_divider_bracket_keeps_both_speed_plates_directional(self):
        roads = [highway(20.), highway(36., fid='a16-west', direction=-1)]
        repeat = dict(kind='rappel', centre=[87., 9., 0.], travel=np.array([1., 0.]), kmh=90,
                      road_point=np.array([87., 20.]), road_id='a16-east')
        rappel, initial = self._place(roads, [speed(20.)], [repeat])
        self.assertEqual([(s['kind'], s['kmh'], s['side']) for s in (initial, rappel)],
                         [('speed', 90, -1), ('rappel', 90, -1)])
        for sign in (initial, rappel):
            self.assertAlmostEqual(sign['centre'][0] % 1., .14, places=4)
            self.assertGreater(sign['centre'][1], 27.7)
            self.assertLess(sign['centre'][1], 28.)
            self.assertAlmostEqual(sign['centre'][1] - sign['post_offset'], 28. - .57, places=4)
            self.assertGreater(sign['post_offset'], .2)
            np.testing.assert_array_equal(sign['travel'], [1., 0.])
        mesh = frregulatory.mesh((initial, rappel), (0., 0., 0.))
        self.assertGreater(len(mesh[1]), 200)
        self.assertEqual(mesh[0].shape[1], 3)

    def test_ramps_and_blocked_crossovers_keep_only_ordinary_signs(self):
        main = highway(20.)
        opposite = highway(38., fid='a16-west', direction=-1)
        ramp = highway(6., fid='a16-ramp', width=7., link=True)
        self.assertFalse(self._place([main, opposite, ramp], [speed(6.)]))
        for kind in (1, 2, 3):
            copy, = self._place([main, opposite], [speed(20., kind=kind)])
            self.assertEqual((copy['kind'], copy['kmh']), ('speed', 90))
        blocked = ('crossing', signroads.Spec(4., 'primary', False, 0), np.array([[10., 16., 0.], [10., 42., 0.]]), 4.)
        self.assertFalse(self._place([main, opposite, blocked], [speed(20.)]))
        self.assertFalse(self._place([main, highway(32., fid='a16-west', direction=-1)], [speed(20.)]))
        deck = dict(deck=True, n=np.array([[10., -50., 8.], [10., 100., 8.]]), w=6.)
        self.assertFalse(self._place([main, opposite], [speed(20.)], decks=[deck]))

    def test_production_mesh_emits_the_replica_once_with_its_shoulder(self):
        directed = [highway(250.), highway(266., fid='a16-west', direction=-1)]
        context = SimpleNamespace(pavements=lambda *_: signroads.Pavements(directed))
        # The left post crosses the tile boundary. The shoulder owns the pair.
        native = np.asarray([speed(250.)])
        with (patch.object(speedsigns, 'place', side_effect=(native, np.empty((0, 12)))),
              patch('frrappel.version', return_value=None),
              patch.object(frregulatory, 'draw_sign', wraps=frregulatory.draw_sign) as draw):
            owner = speedsigns.build_tile(FRAME, 0, 0, flat, context, mph=False, french=True)
            neighbor = speedsigns.build_tile(FRAME, 0, 1, flat, context, mph=False, french=True)
        self.assertIsNone(neighbor)
        self.assertEqual(draw.call_count, 1)
        self.assertGreater(draw.call_args.args[1]['centre'][1], 256.)
        self.assertLess(owner[0][:, 1].min(), 241.)
        self.assertGreater(owner[0][:, 1].max(), 256.)

    def test_millau_survey_duplicates_produce_one_shoulder_and_one_median_face(self):
        frame = geodesy.EnuFrame(44.0683, 3.02484)
        main = ('a75-north', signroads.Spec(10.4, 'motorway', True, 1, kmh=110.),
                np.array([[-3., -200., 0.], [-3., 200., 0.]]), 10.4)
        opposite = ('a75-south', signroads.Spec(10.4, 'motorway', True, -1, kmh=130.),
                    np.array([[-16., -200., 0.], [-16., 200., 0.]]), 10.4)
        context = SimpleNamespace(pavements=lambda *_: signroads.Pavements([main, opposite]))
        feats = mapgeom.empty('roads')
        feats.rules['max_speed_kmh'] = None
        rows = np.array([(440685, 30248, -110), (440685, 30249, -110)], dtype=frspeedsurvey.ROW)

        def build(tx):
            return speedsigns.build_tile(frame, tx, 0, flat, context, mph=False, french=True, source_roads=feats)

        with (patch.object(speedsigns, 'place', return_value=np.empty((0, 12))),
              patch('frrappel.version', return_value=None),
              patch.object(frspeedsurvey, 'records', return_value=rows),
              patch.object(frspeedsurvey, '_verified_speed', return_value=True),
              patch.object(frregulatory, 'draw_sign', wraps=frregulatory.draw_sign) as draw):
            self.assertIsNone(build(-1))
            self.assertIsNotNone(build(0))
            shoulder, median = (call.args[1] for call in draw.call_args_list)
            self.assertEqual([(face['kind'], face['kmh']) for face in (shoulder, median)], [('rappel', 110)] * 2)
            np.testing.assert_array_equal(shoulder['travel'], median['travel'])
            self.assertGreater(shoulder['centre'][0], 0.)
            self.assertLess(median['centre'][0], 0.)
            draw.reset_mock()
            with patch.object(frspeedsurvey, 'REVIEWED_MEDIAN_REPEATS', ()):
                self.assertIsNotNone(build(0))
                self.assertEqual(draw.call_count, 1)

    def test_paired_overtaking_stack_reuses_both_regulatory_faces(self):
        roads = [highway(20.), highway(36., fid='a16-west', direction=-1)]
        context = SimpleNamespace(pavements=lambda *_: signroads.Pavements(roads))
        native = np.asarray([speed(20.)])
        stack = dict(kind='overtaking', centre=[10., 10., 0.], bottom=1.5, travel=[1., 0.], kmh=90,
                     road_point=np.array([10., 20.]), road_id='a16-east')
        hardware = frregulatory.mesh([stack], (0., 0., 0.))
        with (patch.object(speedsigns, 'place', return_value=native), patch('frrappel.version', return_value=None),
              patch('frovertaking.combine', return_value=(native[:0], hardware, [stack])),
              patch.object(frregulatory, 'draw_sign', wraps=frregulatory.draw_sign) as draw):
            mesh = speedsigns.build_tile(FRAME, 0, 0, flat, context, mph=False, french=True)
        self.assertEqual(draw.call_count, 1)
        replica = draw.call_args.args[1]
        self.assertEqual((replica['kind'], replica['kmh']), ('overtaking', 90))
        self.assertGreater(replica['centre'][1], 27.)
        self.assertGreater(len(mesh[1]), 2*len(hardware[1]))
