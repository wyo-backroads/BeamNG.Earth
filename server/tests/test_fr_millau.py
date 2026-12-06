import collections
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import frmillau
import geotiles


FRAME = geotiles.WorldFrame(44.08, 3.023)
MOTORWAY = SimpleNamespace(cls='motorway', width=10.49)
GERS = ('227e5200-de35-438b-8e72-00c530aa60a1~lanes000000000-990684628.1',
        '62d20ba1-3841-4b19-b14a-8f509b62ad40~lanes000000000-989107446.2')


def bridge(gers=GERS, offset=-.6):
    x, y, _ = FRAME.geodetic_to_enu(*frmillau.ABUTMENTS.T, 0.)
    north, south = np.c_[x, y]
    delta = south - north
    length = float(np.linalg.norm(delta))
    along = delta / length
    across = np.array([-along[1], along[0]])
    s = np.linspace(0., frmillau.LENGTH, 415)
    half_arc = np.arcsin(length / (2 * frmillau.CURVE_RADIUS))
    theta = (2 * s / frmillau.LENGTH - 1.) * half_arc
    mid = (north + south) / 2
    curve = (mid + np.sin(theta)[:, None] * frmillau.CURVE_RADIUS * along
             + (np.cos(half_arc) - np.cos(theta))[:, None] * frmillau.CURVE_RADIUS * across)
    z = 596. + s * .03025
    return [(gers[0], MOTORWAY, curve - across * 6.8, z, 3.023),
            (gers[1], MOTORWAY, (curve + across * 6.8)[::-1], (z + offset)[::-1], 3.023)]


def ground(xy):
    # High outliers from the game DSM must not end the pier shafts prematurely.
    return np.full(len(xy), 660.)


def face_signatures(mesh):
    signatures = collections.Counter()
    for material, (p, t, _uv) in mesh:
        for tri in p[t]:
            signatures[material, tuple(sorted(map(tuple, tri.round(6))))] += 1
    return signatures


class MillauViaductTest(unittest.TestCase):
    def test_seven_supports_and_single_central_fan_for_each_way_pair(self):
        model = frmillau.plan(FRAME, frmillau.bounds(FRAME), bridge(), ground)
        self.assertIsNotNone(model)
        with (patch('frmillau._pier', wraps=frmillau._pier) as pier,
              patch('frmillau._pylon', wraps=frmillau._pylon) as pylon,
              patch('frmillau._stay', wraps=frmillau._stay) as stay):
            geometry = list(model.geometry())
        self.assertEqual(pier.call_count, 7)
        self.assertEqual(pylon.call_count, 7)
        self.assertEqual(stay.call_count, 7 * 2 * 11)
        self.assertEqual(set(m for m, _ in geometry), {frmillau.CONCRETE, frmillau.WHITE_STEEL})
        for _, (p, t, uv) in geometry:
            self.assertTrue(np.isfinite(p).all())
            self.assertEqual(uv.shape, (len(p), 2))
            self.assertTrue(np.isfinite(uv).all())
            self.assertGreaterEqual(int(t.min()), 0)
            self.assertLess(int(t.max()), len(p))
            normals = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
            self.assertGreater(float(np.linalg.norm(normals, axis=1).min()), .01)
        for station, call in zip(frmillau.PIER_STATIONS, pylon.call_args_list):
            self.assertAlmostEqual(model.axis.station(call.args[0][:2]), station, places=4)
        for station, call in zip(frmillau.PIER_STATIONS, stay.call_args_list[::22]):
            p, foot = call.args
            self.assertAlmostEqual(model.axis.station(foot[:2]), station - frmillau.CABLE_LANDINGS[0], places=4)
            self.assertGreater(p[2], foot[2])

    def test_tile_partition_has_identical_seams_and_no_duplicate_faces(self):
        model = frmillau.plan(FRAME, frmillau.bounds(FRAME), bridge(), ground)
        total = face_signatures(model.geometry())
        split_y = model._sample(frmillau.PIER_STATIONS[3])[0][1]
        north = face_signatures(model.geometry(lambda x, y: y >= split_y))
        south = face_signatures(model.geometry(lambda x, y: y < split_y))
        self.assertEqual(total, north + south)
        self.assertFalse(north.keys() & south.keys())

    def test_support_removal_requires_a_complete_validated_pair(self):
        box = frmillau.bounds(FRAME)
        one, other = bridge()
        first = frmillau.plan(FRAME, box, [one], ground)
        self.assertIsNone(first)
        short = frmillau.plan(FRAME, box, [one, (*other[:2], other[2][:25], other[3][:25], other[4])], ground)
        self.assertIsNone(short)
        outside = ((box[2] + 100., box[1], box[2] + 200., box[3]))
        self.assertIsNone(frmillau.plan(FRAME, outside, bridge(), ground))
        self.assertEqual(frmillau.cache_parts(FRAME, outside), ())
        self.assertTrue(frmillau.cache_parts(FRAME, box))

        sibling = (*one[:2], one[2][-3:] + [50., -400.], one[3][-3:], 3.023)
        model = frmillau.plan(FRAME, box, [sibling, one, other], ground)
        self.assertIsNotNone(model)
        self.assertTrue(model.replaces_chunk(one[0], one[2]))
        self.assertFalse(model.replaces_chunk(sibling[0], sibling[2]))
        self.assertFalse(model.replaces_chunk('unrelated', one[2]))
        p, _ = model._sample(1000.)
        self.assertFalse(model.keep_pier((*p[:2], 1., 0., p[2] - 2., 555., 2.)))
        self.assertTrue(model.keep_pier((*p[:2], 1., 0., p[2] - 20., 555., 2.)))
        self.assertTrue(model.keep_beam((p - [0., 0., 220.], p - [0., 0., 220.], 1., 1.)))

    def test_steel_roof_follows_both_decks_and_foundations_reach_ground(self):
        model = frmillau.plan(FRAME, frmillau.bounds(FRAME), bridge(offset=-5.), ground)
        stations = frmillau.PIER_STATIONS
        p, tangent = model._sample_tangent(stations)
        _, heights = model._sample(stations)
        rings = frmillau._box_girder(p, tangent, heights)
        np.testing.assert_allclose(rings[:, (0, 5), 2], heights[:, (0, 0)] - .35)
        np.testing.assert_allclose(rings[:, (3, 4), 2], heights[:, (1, 1)] - .35)
        np.testing.assert_allclose(rings[:, 1, 2], p[:, 2] - frmillau.DECK_DEPTH)
        low = float(p[1, 2] - frmillau.DECK_DEPTH - frmillau.PIER_HEIGHTS[1])
        p2, _, _ = next(frmillau._pier(p[1], tangent[1], ground, frmillau.PIER_HEIGHTS[1]))
        self.assertLess(p2[:, 2].min(), low)
        p2, _, _ = next(frmillau._pier(p[1], tangent[1], lambda xy: np.linspace(low - 10., low + 10., len(xy)),
                                     frmillau.PIER_HEIGHTS[1]))
        self.assertAlmostEqual(p2[:, 2].min(), low - 11.5)


if __name__ == '__main__':
    unittest.main()
