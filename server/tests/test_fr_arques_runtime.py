import unittest
from unittest.mock import patch

import numpy as np

import buildings
import fences
import frarques
import frarquesmodel
import geodesy
import mapgeom


def rectangle(hx, hy, x=0., y=0.):
    return np.array([[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]]) + (x, y)


class ArquesRuntimeTest(unittest.TestCase):
    def setUp(self):
        flag = patch.object(buildings.francehouses, 'ON', True)
        flag.start()
        self.addCleanup(flag.stop)

    def layer(self, frame, outlines, refs, *, layer='buildings', **columns):
        polygons = []
        for outline in outlines:
            rings = []
            for ring in outline:
                wrapped = np.vstack((ring, ring[0]))
                lat, lon, _ = frame.enu_to_geodetic(*wrapped.T, 0.)
                rings.append(np.column_stack((lon, lat)))
            polygons.append((mapgeom.POLYGON, [rings]))
        features = mapgeom.build(layer, np.array([f'arques_{i}' for i in range(len(refs))]), polygons)
        features.attrs.update({k: np.asarray(v) for k, v in columns.items()})
        features.attrs['src_record'] = np.asarray(refs)
        return features

    def build(self, frame, bounds, layers, parts=(), **kwargs):
        def slope(lat, lon):
            return 65. + 15000. * (lat - frame.lat0)

        return buildings.tile_buildings(frame, *bounds, layers, slope, part_layers=parts,
                                        structures=({}, []), **kwargs)

    def test_church_keeps_one_owner_and_a_chancel_facing_axis(self):
        site = frarques.CHURCH
        frame = geodesy.EnuFrame(*site.centre)
        u = np.asarray(site.heading)
        v = (-u[1], u[0])
        ring = rectangle(30., 10.) @ np.array([u, v])
        f = self.layer(frame, [[ring], [rectangle(4., 5., x=-39.)]], [site.ref+'@7', 'w1@2'],
                       height=[14.6, 8.], **{'class': ['church', 'house']})
        parts = self.layer(frame, [[ring]], ['w2@1'], layer='building_parts',
                           building_id=['arques_0'], height=[14.6], min_height=[0.])
        left = self.build(frame, (-65., -45., -3., 45.), [f], [parts])
        right = self.build(frame, (-3., -45., 60., 45.), [f, f], [parts])
        (item,) = right
        self.assertEqual(len(left), 1)
        self.assertIsNone(left[0][0].fr_arques)
        spec = item[0]
        self.assertEqual(spec.fr_arques.kind, 'church')
        self.assertGreater(np.dot(u, spec.fr_arques.along), .99)
        self.assertAlmostEqual(np.dot(spec.fr_arques.along, spec.fr_arques.across), 0.)
        self.assertEqual(spec.fr_arques.walls, ())

    def test_castle_keeps_open_courtyards_and_samples_the_slope(self):
        site = frarques.CASTLE
        frame = geodesy.EnuFrame(*site.centre)
        bounds = (-125., -120., 125., 120.)
        clipped = self.layer(frame, [[rectangle(24., 24., x=-20., y=30.)]], [site.ref+'@10'], height=[28.])
        near, = self.build(frame, bounds, [clipped])
        far, = self.build(frame, bounds, [], variety=False, min_size=(17., 40.))
        for spec, gmin, gmax in (near, far):
            plan = spec.fr_arques
            self.assertEqual(plan.kind, 'castle')
            self.assertEqual(len(plan.walls), 14)
            self.assertEqual([len(w) for w in plan.walls], [len(z) for z in plan.wall_grade])
            self.assertTrue(all(np.isfinite(z).all() for z in plan.wall_grade))
            self.assertGreater(max(np.ptp(z) for z in plan.wall_grade), 3.)
            self.assertGreater(gmax - gmin, 5.)
            self.assertEqual(len(spec.gring), len(spec.ring))
            self.assertGreater(len(spec.ring), 100)
            self.assertEqual(len(buildings._sky_simplify([(spec, gmin, gmax)], copy=True)[0][0].ring), len(spec.ring))
        np.testing.assert_array_equal(near[0].ring, far[0].ring)
        vertices, _, triangles = buildings.build([near])[:3]
        a, b, c = vertices[triangles][:, :, :2].transpose(1, 0, 2)
        courts = [wall for wall in near[0].fr_arques.walls if abs(buildings._area2(wall)) > 1400.]
        self.assertEqual(len(courts), 2)
        for court in courts:
            point = court.mean(axis=0)
            vectors = ((b-a, point-a), (c-b, point-b), (a-c, point-c))
            sides = np.array([u[:, 0]*v[:, 1] - u[:, 1]*v[:, 0] for u, v in vectors])
            cover = np.all(sides > 1.e-5, axis=0) | np.all(sides < -1.e-5, axis=0)
            self.assertFalse(cover.any())

    def test_stripped_building_row_is_replaced_but_nearby_buildings_remain(self):
        site = frarques.CHURCH
        frame = geodesy.EnuFrame(*site.centre)
        bounds = (-65., -45., 65., 45.)
        surveyed = frarques._footprints()[site.kind][0]
        reverse = np.column_stack(frame.geodetic_to_enu(*surveyed[:-1].T, 0.)[:2])[::-1]
        layer = self.layer(frame, [[reverse], [rectangle(4., 3., x=12., y=13.)]], ['', 'w1@2'],
                           **{'class': ['', 'house']})
        placement, = frarques.placements(frame, bounds, [layer], frozenset())
        self.assertEqual(placement.replaced, {(id(layer), 0)})
        items = self.build(frame, bounds, [layer])
        self.assertEqual(len(items), 2)
        self.assertEqual(sum(item[0].fr_arques is not None for item in items), 1)

    def test_church_reuses_footprint_sections_across_detail_and_ground_changes(self):
        site = frarques.CHURCH
        frame = geodesy.EnuFrame(*site.centre)
        u = np.asarray(site.heading)
        ring = rectangle(30., 10.) @ np.array([u, (-u[1], u[0])])
        outlines = self.layer(frame, [[ring]], [site.ref+'@7'], height=[14.6], **{'class': ['church']})
        (item,) = self.build(frame, (-65., -45., 60., 45.), [outlines])
        shell, mounts = frarquesmodel._church_shell, frarquesmodel._church_mounts
        for cache in (shell, mounts):
            cache.cache_clear()
            self.addCleanup(cache.cache_clear)

        near = buildings.build([item])
        distant = buildings.pack_meshes([item], style='sky')
        skyline = buildings._sky_mesh(buildings._sky_simplify([item], copy=True), day=True)
        collision = buildings.collision_mesh([item])
        self.assertEqual(shell.cache_info().misses, 1)
        self.assertEqual(mounts.cache_info().misses, 1)
        self.assertEqual(shell.cache_info().hits, 3)
        self.assertGreater(len(near[2]), len(distant[0][2]))
        np.testing.assert_array_equal(distant[0][2], skyline[0][2])
        self.assertGreater(len(distant[0][2]), len(collision[2]))

        spec, bottom, top = item
        spec.gring = spec.gring + 5.
        raised = buildings.build([(spec, bottom+5., top+5.)])
        self.assertEqual(shell.cache_info().misses, 1)
        np.testing.assert_allclose(raised[0] - near[0], np.broadcast_to((0., 0., 5.), near[0].shape))
        np.testing.assert_array_equal(raised[2], near[2])

    def test_mapped_boundary_walls_remain_with_independent_wall_streaming(self):
        frame = geodesy.EnuFrame(*frarques.CASTLE.centre)
        limits = (-140., -90., 140., 90.)
        walls = self.layer(frame, [[rectangle(6., 6.)], [rectangle(6., 6., x=20.)]],
                           ['w615357075@6', 'wOTHER@1'], layer='infrastructure', **{'class': ['wall', 'wall']})

        def flat(lat, lon):
            return np.zeros_like(lat)

        with patch.object(fences, 'STONE_ON', True):
            french = fences.stone_walls(frame, lambda _k: walls, limits, flat, country='FR')
            self.assertEqual(len(french), 2)
            with patch.object(buildings.francehouses, 'ON', False):
                self.assertEqual(len(fences.stone_walls(frame, lambda _k: walls, limits, flat, country='FR')), 2)
