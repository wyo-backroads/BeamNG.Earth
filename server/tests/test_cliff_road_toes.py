"""Extending an existing face into a supported road cutting, through export."""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cdae
import cliffcuts as cuts
import cliffrocks as cr
import cliffsettings as cs
import cliffstrips
import fast
import geodesy
import roads


class RoadToes(unittest.TestCase):
    def setUp(self):
        self.frame = geodesy.EnuFrame(45., 2.)
        self.line = np.array([[0., -180.], [0., 180.]])
        self.wall = dict(base=self.line + [5., 0.], top=np.array([204., 205.]),
                         foot=np.array([199., 199.]), back_top=np.array([205., 206.]))
        self.road = [('route', SimpleNamespace(width=6., cls='secondary', urban=False),
                      np.column_stack((self.line, np.zeros(2))), 0)]
        self.segments = roads._Segs({'route': (self.line, 3.)})

    def clearance(self):
        guard = cuts.RoadClearance(self.segments, lambda p: np.full(len(p), 200.))
        guard.include_wall_solids([self.wall])
        return guard

    def test_road_headroom_and_wall_back_top(self):
        guard = self.clearance()
        p = np.array([[0., 5.], [7., 5.], [7., 5.], [7., 5.], [9., 5.]])
        lo = np.array([205., 201., 206., 207., 203.])
        np.testing.assert_array_equal(guard.blocked(p, lo, lo + 1., cuts.SHOULDER_M),
                                      [True, True, True, False, False])
        guard.high.fill(np.nan)
        self.assertTrue(guard.blocked(p[:1], [1000.], [1100.], cuts.SHOULDER_M)[0])

    def test_walk_requires_support_and_never_seeds_steep_ground(self):
        h = np.tile(np.arange(25)*6., (11, 1))
        seed = np.zeros((10, 24), bool)
        allowed = np.ones_like(seed)
        classes = np.full(h.shape, 10, np.uint8)
        def walk(raw, drawn):
            return fast._ef.cliff_road_toes(seed, seed, raw, drawn, classes, allowed, 3., 4.)[0]
        self.assertFalse(walk(h, h).any())
        seed[:, 13] = True
        self.assertTrue(walk(h, h-15.)[:, 10].all())
        for raw in (np.zeros_like(h), h-3., 120.-h, h*np.nan):
            self.assertFalse(walk(raw, h).any())
        for cls in (0, 40, 50, 80):
            classes[:, 11] = cls
            self.assertFalse(walk(h, h)[:, :12].any())
        classes.fill(10)
        allowed[:, 11] = False
        self.assertFalse(walk(h, h)[:, :12].any())

    def test_contact_lift_respects_wall_in_tile_and_after_anchor_move(self):
        import geotiles
        origin = np.array([10., 3., 0.])
        p = np.array([[-6.,-8.,197.],[6.,-8.,209.],[6.,8.,209.],[-6.,8.,197.]])
        t = np.array([[0,1,2],[0,2,3]])
        rock = cr.Mesh(p, t, np.zeros((4,2)), np.tile([90,85,80,255], (4,1)).astype(np.uint8))
        def flat(xy):
            return np.full(len(xy), 203.)
        def project(patches, surface):
            parts = cliffstrips.project_parts(patches, surface)
            return np.concatenate([s.positions[s.tris] for s, _ in parts])
        patches = cliffstrips.prepare(rock, flat)
        unprotected = project(patches, flat)
        guard = self.clearance()
        cliffstrips.attach_walls(patches, guard.wall_segments, origin[:2])
        first = patches[0]['walls'].copy()
        bound = guard.wall_segments[0,0]+guard.wall_segments[0,4]
        self.assertLess(unprotected[:,:,0].min()+origin[0], bound)
        direct = project(patches, flat)
        self.assertGreater(direct[:,:,0].min()+origin[0], bound)
        self.assertLess(len(direct), len(unprotected))
        target = geodesy.EnuFrame(45.001, 2.002)
        moved = cliffstrips.map_patches(patches, self.frame, target, origin)
        np.testing.assert_array_equal(first, patches[0]['walls'])
        z = geotiles.world_map(self.frame, target, np.array([[10.,3.,203.]]))[0,2]
        projected = project(moved, lambda xy: np.full(len(xy), z))
        local = geotiles.world_map(target, self.frame, projected.reshape(-1,3))
        self.assertGreater(local[:,0].min(), bound)
        self.assertLess(local[:,0].min(), 10.)

    def test_highway_end_is_seeded_and_not_grading_only(self):
        x, y = np.meshgrid(np.arange(0., 52., 4.), np.arange(-40., 96., 4.))
        h = 200. + 1.2*np.clip(x-8., 0., 16.)
        classes = np.where(y >= 0., 50, 30).astype(np.uint8)
        xy = np.stack((x[:-1, :-1]+2., y[:-1, :-1]+2.), axis=2)
        domain = (xy[:, :, 0] > 8.) & (xy[:, :, 0] < 20.)
        seed = domain & (xy[:, :, 1] < 0.)
        labels = x < 24.
        def run(source, initial=seed, allowed=domain, segments=self.segments):
            return cuts.highway_ends(initial, allowed, source, h, classes, labels, xy, segments, 4., 4.)
        # A measured, unobstructed corridor still has a finite walk budget.
        # Last seed y=-2. The cell at y=78 is 80 m away, y=82 is beyond it.
        supported = run(h+2.)
        np.testing.assert_array_equal(supported[:, 3], xy[:, 3, 1] <= 78.)
        self.assertFalse(run(h+2., initial=np.zeros_like(seed)).any())
        for source in (h-2., h, h+8., np.full_like(h, 230.), h*np.nan):
            np.testing.assert_array_equal(run(source), seed)
        opposite = roads._Segs({'other': (self.line+[25., 0.], 3.)})
        np.testing.assert_array_equal(run(h+2., segments=opposite), seed)
        ring = np.array([[8., 16.], [18., 16.], [18., 20.], [8., 20.]])
        wall = (np.array([[4., 18.], [22., 18.]]), 2.)
        for blocked in (cr.structure_mask(xy, [ring], []), cr.structure_mask(xy, [], [wall])):
            recovered = run(h+2., allowed=domain & ~blocked)
            self.assertFalse(recovered[blocked].any())
            self.assertFalse(recovered[-1].any())

    def classes(self, lat, lon):
        return np.full(lat.shape, 60, np.uint8), True

    def urban(self, lat, lon):
        return np.zeros(lat.shape, bool)

    def build(self, settings, box, *, direct=True, rings=(), masonry=()):
        def heights(lat, lon):
            x, _, _ = self.frame.geodetic_to_enu(lat, lon, 0.)
            return 200. + np.clip(x-6., 0., 25.)*2.4
        a = {}
        with patch('surface._roads_list_enu', return_value=self.road), \
             patch.object(cr, '_french_cliff_tile', return_value=True):
            m = cr.build(self.frame, box, heights, self, source_elev=heights, source_spacing=1.,
                         source_valid=lambda x, y: np.full((len(y), len(x)), direct),
                         building_rings=rings, retaining_walls=[self.wall], bank_walls=masonry,
                         audit=a, settings=settings, features=(True, False, False))
        return a, m

    def test_final_faces_reach_wall_and_respect_protected_volumes(self):
        box = (-12., -24., 40., 24.)
        for settings in (cs.CliffSettings(True, False), cs.CliffSettings(False, True), cs.CliffSettings(True, True)):
            with self.subTest(settings=settings):
                a, rock = self.build(settings, box)
                self.assertTrue((a['toe'] & a['protected']).any())
                self.assertFalse((a['toe'] & a['fixed']).any())
                self.assertEqual(a['after_clip'], len(rock.tris))
                with tempfile.TemporaryDirectory() as folder:
                    path = Path(folder) / 'toe.cdae'
                    cr.write(str(path), next(cr.stream_parts(rock)))
                    shape = cdae.decode(path.read_bytes())
                    data = cdae.mesh_arrays(shape['meshes'][0])
                p = data['verts'] + [*box[:2], 0.]
                t = data['indices'].reshape(-1, 3)
                self.assertLess(p[:, 0].min(), 10.)
                self.assertGreater(p[:, 0].min(), 6.)
                self.assertEqual(len(cuts.clear_triangles(p, t, self.segments, self.clearance())), len(t))
        settings = cs.CliffSettings(True, True)
        for kw in (dict(direct=False), dict(rings=[np.array([[5.,-80.],[10.,-80.],[10.,80.],[5.,80.]])]),
                   dict(masonry=[(self.line+[8., 0.], 2.5)])):
            a, rock = self.build(settings, box, **kw)
            self.assertGreater(rock.positions[:, 0].min()+box[0], 11.)
        self.assertEqual(self.build(cs.CliffSettings(), box), ({}, None))

    def test_centreline_search_keeps_partial_seed_but_mesh_clears_headroom(self):
        # This bank intersects the expanded coarse search radius. Its high
        # corner clears the pavement guard while still below truck height.
        # The uphill part of the cell is clear of the shoulder in plan.
        def heights(lat, lon):
            x, _, _ = self.frame.geodetic_to_enu(lat, lon, 0.)
            return 200. + np.clip(x-5., 0., 22.)*1.1

        box = (-12., -24., 40., 24.)
        audit = {}
        with patch('surface._roads_list_enu', return_value=self.road), \
             patch.object(cr, '_french_cliff_tile', return_value=True):
            rock = cr.build(self.frame, box, heights, self, source_elev=heights,
                            source_spacing=1., building_rings=(), audit=audit,
                            settings=cs.CliffSettings(False, True), features=(True, False, False))
        x, y = np.moveaxis(audit['centers'], -1, 0)
        partial = (x > 6.) & (x < 8.) & (abs(y) < 12.)
        self.assertTrue(partial.any())
        self.assertFalse(audit['cut_blocked'][partial].any())
        self.assertTrue((audit['cuts'] & ~audit['toe'])[partial].all())
        p = rock.positions + [*box[:2], 0.]
        self.assertLess(p[:, 0].min(), 8.)
        guard = cuts.RoadClearance(self.segments, lambda xy: np.full(len(xy), 200.))
        guard.include_wall_solids([])
        self.assertEqual(len(cuts.clear_triangles(p, rock.tris, self.segments, guard)), len(rock.tris))

    def test_shared_wall_top_across_tiles_in_either_order(self):
        split = 1.25
        boxes = ((0., -12., 33., split), (0., split, 33., 15.))
        settings = cs.CliffSettings(True, True, 'low')
        def boundary(box):
            a, mesh = self.build(settings, box)
            self.assertTrue(a['toe'].any())
            along = np.abs(mesh.positions[:, 1] + box[1] - split) < 1.e-5
            return np.unique(np.column_stack((mesh.positions[along][:, [0, 2]],
                                              mesh.uvs[along], mesh.normals[along])), axis=0)
        south, north = map(boundary, boxes)
        self.assertGreater(len(south), 10)
        self.assertLess(south[:, 0].min(), 11.)
        np.testing.assert_allclose(south, north, atol=1.e-5)
        for box, expected in reversed(tuple(zip(boxes, (south, north)))):
            np.testing.assert_array_equal(boundary(box), expected)


if __name__ == '__main__':
    unittest.main()
