import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import frrewardlights
import furniture
import geodesy
import mapgeom
import roads


FRAME = geodesy.EnuFrame(46., 5.)
BOUNDS = (-100., -36., 100., 36.)
TRACK = np.array([[-110., 0., 100.], [0., 0., 100.], [110., 0., 100.]])


def route(line=TRACK, kmh=30):
    return ('road', roads.Spec(cls='residential', urban=True, width=6., kind='paved', kmh=kmh), line, 5.)


def ground(xy):
    return np.full(len(xy), 100.)


def nodes():
    def pt(x, y):
        la, lo, _ = FRAME.enu_to_geodetic(x, y, 0.)
        return mapgeom.POINT, [[np.array([[lo, la]])]]

    f = mapgeom.build('infrastructure', np.array(['a', 'b', 'c']), [pt(0., 0.), pt(34., 11.), pt(45., 11.)])
    f.attrs['class'] = np.array(['traffic_signals', 'traffic_signals', 'traffic_sign'])
    f.attrs['subtype'] = np.array(['transportation'] * 3)
    f.attrs['tags'] = np.array([json.dumps({'traffic_signals': 'speed_control', 'traffic_signals:direction': 'forward'}),
                               json.dumps({'highway': 'traffic_signals'}), json.dumps({'traffic_sign': 'FR:R22v'})])
    return f


class FrenchRewardLightsTest(unittest.TestCase):
    def test_explicit_signal_types_are_separate_from_the_normal_intersection_controller(self):
        f = nodes()
        selected = frrewardlights.mapped(FRAME, [f, f])
        self.assertEqual([s.ident for s in selected], ['a', 'c'])
        np.testing.assert_allclose(furniture.mapped_signals(FRAME, [f], standalone_reward=True), [[34., 11.]], atol=.01)

    def test_matching_direction_speed_and_ownership(self):
        site = frrewardlights.Site('n1', (0., 0.), 'forward', None)
        rows, warning = frrewardlights.build(FRAME, BOUNDS, [site], [route()], ground=ground)
        (row,) = rows
        self.assertEqual((row[0], row[4], row[6]), ('n1:1', 0., 30))
        np.testing.assert_allclose(row[1:4], [0., -1.5, 100.])
        np.testing.assert_allclose(row[7:10], [0., -3.73, 100.])
        self.assertGreater(len(warning.t), 0)
        a, a_sign = frrewardlights.build(FRAME, (-100., -36., -15., 36.), [site], [route()], ground=ground)
        b, b_sign = frrewardlights.build(FRAME, (-15., -36., 100., 36.), [site], [route()], ground=ground)
        self.assertEqual(a + b, rows)
        self.assertIsNotNone(a_sign)
        self.assertIsNone(b_sign)

    def test_avoids_junctions_crossings_and_ambiguous_directions(self):
        values = [frrewardlights.Site('n1', (0., 0.), 'forward', 50)]
        cross_street = ('side', route()[1], np.array([[0., -60., 100.], [0., 60., 100.]]), 5.)
        self.assertEqual(frrewardlights.build(FRAME, BOUNDS, values, [route(), cross_street], ground=ground), ([], None))
        self.assertEqual(frrewardlights.build(FRAME, BOUNDS, values, [route()], ground=ground,
                                              crossing_points=[(-12., 0.)]), ([], None))
        self.assertEqual(frrewardlights.build(FRAME, BOUNDS, [frrewardlights.Site('n2', (0., 0.), '', 50)],
                                              [route()], ground=ground), ([], None))

    def test_road_tile_serializes_reward_rows_only_when_present(self):
        row = ['n1:1', 0., -1.5, 100., 0., 1.43, 30, 0., -3.73, 100.]
        with TemporaryDirectory() as tmp:
            path, _ = roads.write_tile(tmp, '/world', 1, 0, 0, [], reward_lights=[row])
            output = Path(tmp) / Path(path).name
            self.assertEqual(json.loads(output.read_text())['rewardLights'], [row])
            roads.write_tile(tmp, '/world', 1, 0, 0, [])
            self.assertNotIn('rewardLights', json.loads(output.read_text()))


if __name__ == '__main__':
    unittest.main()
