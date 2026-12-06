import collections
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import buildings
import frmillau
import geotiles
import mapgeom
import roads


FRAME = geotiles.WorldFrame(44.08, 3.023)
GERS = ('227e5200-de35-438b-8e72-00c530aa60a1~lanes000000000-990684628.1',
        '62d20ba1-3841-4b19-b14a-8f509b62ad40~lanes000000000-989107446.2')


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
        model = frmillau.canonical(FRAME, frmillau.bounds(FRAME))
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
        model = frmillau.canonical(FRAME, frmillau.bounds(FRAME))
        total = face_signatures(model.geometry())
        split_y = model._sample(frmillau.PIER_STATIONS[3])[0][1]
        north = face_signatures(model.geometry(lambda x, y: y >= split_y))
        south = face_signatures(model.geometry(lambda x, y: y < split_y))
        self.assertEqual(total, north + south)
        self.assertFalse(north.keys() & south.keys())

    def test_legacy_removal_is_restricted_to_this_bridge(self):
        box = frmillau.bounds(FRAME)
        outside = (box[2] + 500., box[1], box[2] + 600., box[3])
        self.assertIsNone(frmillau.canonical(FRAME, outside))
        self.assertEqual(frmillau.cache_parts(FRAME, outside), ())
        self.assertTrue(frmillau.cache_parts(FRAME, box))
        antipode = geotiles.WorldFrame(-44.080, -176.978)
        self.assertIsNone(frmillau.canonical(antipode, (-2000., -2000., 2000., 2000.)))

        model = frmillau.canonical(FRAME, box)
        one = model.decks()[0][2]
        sibling = one[-3:] + [50., -400., 0.]
        self.assertEqual(tuple(map(frmillau.source_feature, GERS)), frmillau.FEATURE_IDS)
        self.assertTrue(model.replaces_chunk(GERS[0], one))
        self.assertFalse(model.replaces_chunk(GERS[0], sibling))
        self.assertFalse(model.replaces_chunk('unrelated', one))
        p, _ = model._sample(1000.)
        self.assertFalse(model.keep_pier((*p[:2], 1., 0., p[2] - 2., 555., 2.)))
        self.assertFalse(model.keep_pier((*p[:2], 1., 0., p[2] - 20., 555., 2.)))
        self.assertTrue(model.keep_pier((*p[:2], 1., 0., p[2] - 40., 555., 2.)))
        self.assertTrue(model.keep_beam((p - [0., 0., 220.], p - [0., 0., 220.], 1., 1.)))

    def test_support_footprints_do_not_add_building_piers_over_the_landmark(self):
        box = frmillau.bounds(FRAME)
        model = frmillau.canonical(FRAME, box)
        supports, _ = model._sample(frmillau.PIER_STATIONS)
        near_support = supports[0, :2] + [45., 0.]
        centres = np.vstack((supports[:, :2], near_support))
        corners = np.array([[-4., -4.], [4., -4.], [4., 4.], [-4., 4.], [-4., -4.]])
        rings = []
        for centre in centres:
            lonlat = np.c_[FRAME.enu_to_geodetic(*(centre + corners).T, 0.)[:2]][:, ::-1]
            rings.append((mapgeom.POLYGON, [[lonlat]]))
        buildings_layer = mapgeom.build('buildings', np.array([f'building-{i}' for i in range(len(centres))]), rings)
        buildings_layer.attrs.update(
            src_record=np.array([f'{way}@6' for way in sorted(frmillau.PYLON_WAYS)] + ['w239183208@6']),
            src_dataset=np.full(len(centres), 'OpenStreetMap'),
            **{'class': np.full(len(centres), 'bridge_structure')},
            facade_material=np.full(len(centres), 'concrete'),
            height=np.full(len(centres), 90.),
            min_height=np.full(len(centres), np.nan),
        )
        terrain = lambda lat, lon: np.full(np.shape(lat), 500.)
        # Both the near asset and the skyline index use the same ordinary building entry point.
        for min_size in (None, (60., 0.)):
            items = buildings.tile_buildings(FRAME, *box, [buildings_layer], terrain, min_size=min_size)
            self.assertEqual(len(items), 1)
            centre = np.asarray(items[0][0].ring)[:, :2].mean(0) + box[:2]
            np.testing.assert_allclose(centre, near_support, atol=.02)

    def test_recorded_bridge_draws_both_drivable_spans_without_map_cells(self):
        model = frmillau.canonical(FRAME, frmillau.bounds(FRAME))
        paths = model.decks()
        self.assertEqual(tuple(path[0] for path in paths), frmillau.FEATURE_IDS)
        intervals = ((0., 128.), (400., 528.), (1170., 1298.), (1800., 1928.), (2332., 2460.))
        for s, e in intervals:
            with self.subTest(interval=(s, e)):
                ends, _ = model._sample(np.array([s, e]))
                limits = (*tuple(ends[:, :2].min(0) - [30., 2.]), *tuple(ends[:, :2].max(0) + [30., 2.]))
                chunks = roads._deck_chunks(paths, limits)
                seen = {c['fid'] for c in chunks if c.get('deck') and not c.get('ctx')}
                self.assertEqual(seen, set(frmillau.FEATURE_IDS))
        self.assertEqual(set(dict(model.geometry())), {frmillau.CONCRETE, frmillau.WHITE_STEEL})

    def test_recorded_abutments_use_the_same_points_in_near_and_far_frames(self):
        origin = geotiles.WorldFrame(*frmillau.PROFILE_ANCHOR)
        far = frmillau.canonical(origin, frmillau.bounds(origin))
        near = frmillau.canonical(FRAME, frmillau.bounds(FRAME))
        for far_path, near_path, expected in zip(far.decks(), near.decks(), ((589.5, 672.), (669., 590.))):
            self.assertTrue(frmillau.is_span(far_path[0], far_path[2][100:108], origin))
            self.assertFalse(frmillau.is_span('unrelated', far_path[2], origin))
            self.assertFalse(frmillau.is_span(far_path[0], far_path[2][-1:] + [0., -3000., 0.], origin))
            np.testing.assert_allclose(geotiles.world_to_geodetic(origin, far_path[2][[0, -1]])[2], expected, atol=.001)
            np.testing.assert_allclose(geotiles.world_map(origin, FRAME, far_path[2]), near_path[2], atol=1e-5)

    def test_ground_approaches_meet_both_decks_in_the_grader_vertical_datum(self):
        frame = geotiles.WorldFrame(44.21, 3.11)
        model = frmillau.canonical(frame, frmillau.bounds(frame))
        lift = .04
        plans, tips, floors = [], [], []
        for fid, _, xyz, _ in model.decks():
            for end, inside in ((0, 4), (-1, -5)):
                p = xyz[end]
                d = p[:2] - xyz[inside, :2]
                d /= np.linalg.norm(d)
                run = np.arange(0., 241., 2.)
                xy = p[:2] + run[:, None]*d
                altitude = float(geotiles.world_to_geodetic(frame, p[None])[2][0])
                self.assertGreater(abs(altitude - p[2]), 5.)
                z = altitude - 5. + .02*run
                i = end
                if end == -1:
                    xy, z = xy[::-1].copy(), z[::-1].copy()
                plans.append((fid + '~lanes123-456', SimpleNamespace(xy=xy, z=z.copy())))
                tips.append((i, altitude - lift))
                floors.append(z[-1-i])
        wrong_way = SimpleNamespace(xy=np.flip(plans[0][1].xy, axis=0) * 0., z=plans[0][1].z.copy())
        before = wrong_way.z.copy()
        plans.append(('unrelated', wrong_way))
        self.assertEqual(frmillau.pin_approaches(frame, plans, lift), 4)
        for (_, plan), (tip, target), far in zip(plans, tips, floors):
            self.assertAlmostEqual(plan.z[tip], target)
            self.assertAlmostEqual(plan.z[-1-tip], far)
            self.assertLess(float(np.max(np.abs(np.diff(plan.z) / 2.))), .085)
        np.testing.assert_array_equal(wrong_way.z, before)

    def test_steel_roof_follows_both_decks_and_foundations_reach_ground(self):
        model = frmillau.canonical(FRAME, frmillau.bounds(FRAME))
        stations = frmillau.PIER_STATIONS
        p, tangent = model._sample_tangent(stations)
        _, heights = model._sample(stations)
        heights[:, 1] = heights[:, 0] - 5.
        rings = frmillau._box_girder(p, tangent, heights)
        np.testing.assert_allclose(rings[:, (0, 5), 2], heights[:, (0, 0)] - .35)
        np.testing.assert_allclose(rings[:, (3, 4), 2], heights[:, (1, 1)] - .35)
        np.testing.assert_allclose(rings[:, 1, 2], heights.mean(axis=1) - frmillau.DECK_DEPTH)
        low = float(p[1, 2] - frmillau.DECK_DEPTH - frmillau.PIER_HEIGHTS[1])
        p2, _, _ = next(frmillau._pier(p[1], tangent[1], ground, frmillau.PIER_HEIGHTS[1]))
        self.assertLess(p2[:, 2].min(), low)
        p2, _, _ = next(frmillau._pier(p[1], tangent[1], lambda xy: np.linspace(low - 10., low + 10., len(xy)),
                                     frmillau.PIER_HEIGHTS[1]))
        self.assertAlmostEqual(p2[:, 2].min(), low - 11.5)


if __name__ == '__main__':
    unittest.main()
