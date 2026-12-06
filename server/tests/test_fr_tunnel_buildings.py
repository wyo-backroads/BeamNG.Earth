"""French roadside building footprints through tunnel mouths or above covered bores."""

import unittest

import numpy as np

from test_buildings import bld, Feats, rect
import geodesy


class FrenchTunnelBuildingTest(unittest.TestCase):
    box = (-48., -48., 464., 464.)

    def footprints(self, frame, rows):
        rings = []
        for x, y in rows:
            ring = rect(x, y, 10., 12.)
            e, n = np.vstack((ring, ring[0])).T
            lat, lon, _ = frame.enu_to_geodetic(e, n)
            rings.append(np.column_stack((lon, lat)))
        return rings

    def test_reviewed_chamoise_shells_omitted_at_every_tier_and_from_collision(self):
        frame = geodesy.EnuFrame(46.12719, 5.57697)
        rings = self.footprints(frame, [(12., -16.), (61., -40.), (92., 24.)])
        footprints = Feats(["north", "south", "neighbor"], rings,
                           src_record=["w265158638@1", "w357235998@1", "w5187345@2"],
                           height=[18., 18., 18.])
        adjacent = Feats(["neighbor"], rings[2:], src_record=["w5187345@2"], height=[18.])

        def ground(lat, lon):
            return np.full(np.shape(lat), 10.)

        for opts in ({}, {"variety": False}, {"min_size": (15., 500.), "variety": False}):
            with self.subTest(options=opts):
                actual = bld.tile_buildings(frame, *self.box, [footprints], ground, **opts)
                expected = bld.tile_buildings(frame, *self.box, [adjacent], ground, **opts)
                self.assertEqual(len(actual), 1)
                np.testing.assert_equal(bld.collision_mesh(actual)[0], bld.collision_mesh(expected)[0])
                np.testing.assert_equal(actual[0][0].ring, expected[0][0].ring)

    def test_french_portal_filter_keeps_supported_and_tagged_footprints(self):
        for lat, lon in ((45.75, 4.82), (46.2, 6.15)):
            frame = geodesy.EnuFrame(lat, lon)
            rings = self.footprints(frame, [(20., -6.), (60., -6.), (22., 12.), (8., -6.), (195., -6.)])
            controls = ["unsupported", "on_roof", "roadside", "named", "far_interior"]
            footprints = Feats(controls, rings, height=[10.] * len(rings),
                               name=["", "", "", "Technical room", ""])

            def ground(lat, lon):
                e, _, _ = frame.geodetic_to_enu(lat, lon, np.zeros(np.shape(lat)))
                return np.where((e > 34.) & (e < 350.), 11., 0.)

            line = np.array([(0., 0.), (400., 0.)], np.float64) - self.box[:2]
            bores = bld.RoadLines([line])
            bores.main_bores.append(line)
            expected = {float(x) for x in (20., 60., 22., 8., 195.)}
            if lat == 45.75:
                expected.remove(20.)
            for kwargs in ({"tunnels_xy": bores}, {"variety": False, "portal_bores": bores.main_bores}):
                with self.subTest(place=(lat, lon), options=kwargs.keys()):
                    items = bld.tile_buildings(frame, *self.box, [footprints], ground, **kwargs)
                    west_edges = {round(float(s.ring[:, 0].min()) + self.box[0]) for s, _, _ in items}
                    self.assertEqual(west_edges, expected)


if __name__ == "__main__":
    unittest.main()
