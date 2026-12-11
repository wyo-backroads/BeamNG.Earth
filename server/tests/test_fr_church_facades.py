"""French church joinery and the fit of close-range masonry."""
import unittest

import numpy as np

import buildings as b
import frchurchfacades as fc
import frchurches
import polygon
import shells


class FrenchChurchFacadeTest(unittest.TestCase):
    def setUp(self):
        self.mesh = b.Mesh()
        self.looks = b._Looks(.4)
        self.stone = self.looks[f'{b.STONE}|0']
        self.trim = self.looks[b.custom_look(b.STONE, (.94, .93, .88))]
        self.shade = self.looks[b.custom_look(b.STONE, (.19, .17, .15))]
        self.wood = self.looks[b.custom_look('bne_fr_house_wood', (.39, .29, .22))]
        self.glass = self.looks[b.custom_look('bne_fr_house_glass', (.32, .37, .39))]
        self.metal = self.looks[b.custom_look('bne_fr_house_metal', (.21, .21, .22))]
        self.ring = np.array([(0., 0.), (8., 0.), (8., 6.), (0., 6.)])

    def wall(self, detail, opening, side=0):
        fc.wall(self.mesh, self.ring[side], self.ring[(side+1) % 4], -2., lambda p: 5., self.stone,
                self.trim, self.shade, self.ring, [opening], detail=detail)

    def geometry(self):
        vertices, _, faces, materials, colours = self.mesh.arrays()
        area = np.cross(vertices[faces[:, 1]]-vertices[faces[:, 0]], vertices[faces[:, 2]]-vertices[faces[:, 0]])
        self.assertTrue(np.isfinite(vertices).all())
        self.assertTrue((np.linalg.norm(area, axis=1) > 1e-7).all())
        return vertices[faces], materials, colours[faces[:, 0]]

    def test_failed_aperture_triangulation_keeps_wall_closed(self):
        from unittest.mock import patch

        detail = fc.Detail('window', 0., self.glass, self.trim, pointed=True)
        with patch.object(fc.fast._ef, 'triangulate_holes', return_value=(np.empty((0, 2)), np.empty((0, 3), int))):
            self.wall(detail, (4., 1.25, 1.4, 3.2, .5))
        tris, mats, _ = self.geometry()
        self.assertTrue((mats == self.stone[0]).all())
        self.assertEqual(len(tris), 2)

    def test_door_has_dressed_stone_and_inset_timber_leaves(self):
        detail = fc.Detail('door', 0., self.wood, self.metal, self.shade, dressed=True, pointed=True)
        self.wall(detail, (4., 1.94, .04, 1.62, .65))
        tris, mats, colors = self.geometry()
        leaves = tris[mats == self.wood[0]]
        self.assertEqual(len(leaves), 5)
        self.assertTrue(np.allclose(leaves[:, :, 1], detail.depth))
        self.assertTrue((tris[:, :, 1] >= 0.).all())
        self.assertAlmostEqual(leaves[:, :, 2].min(), .04)
        self.assertTrue((colors == self.shade[1]).all(axis=1).any())
        self.assertLess(len(tris), 124)

    def test_window_uses_existing_glass_and_stays_inside_thin_wall(self):
        self.ring[2:, 1] = .095
        detail = fc.Detail('window', 0., self.glass, self.metal, self.trim, dressed=True)
        self.wall(detail, (4., 1.14, 1.65, 2.95, .51))
        tris, mats, _ = self.geometry()
        glass = tris[mats == self.glass[0]]
        self.assertEqual(len(glass), 5)
        self.assertTrue(np.allclose(glass[:, :, 1], .062))
        self.assertTrue((tris[:, :, 1] >= 0.).all())
        self.assertLess(len(tris), 124)

    def test_glazed_lancet_can_share_door_centreline_at_higher_elevation(self):
        front = fc.Detail('door', 0., self.wood, self.metal, self.trim, pointed=True)
        glass = fc.Detail('window', 0., self.glass, self.trim, pointed=True, depth=.24)
        upper = (4., .95, 2.58, 3.68, .44, glass)
        entry = (4., 1.85, .04, 1.62, .65)
        encroaching = (4., 1.05, 2.31, 3.28, .51,
                       fc.Detail('window', 0., self.shade, self.trim, pointed=True))
        fc.wall(self.mesh, self.ring[0], self.ring[1], -2., lambda p: 5., self.stone, self.trim,
                self.shade, self.ring, [upper, entry, encroaching], detail=front)
        tris, mats, colors = self.geometry()
        door = tris[mats == self.wood[0]]
        lancet = tris[mats == self.glass[0]]
        self.assertEqual(len(door), 5)
        self.assertEqual(len(lancet), 5)
        self.assertLess(door[:, :, 2].max()+fc.MASONRY_GAP_M, lancet[:, :, 2].min())
        self.assertAlmostEqual(lancet[:, :, 1].max(), glass.depth)
        self.assertFalse((colors == self.shade[1]).all(axis=1).any())

    def test_central_rose_and_arch_scale_with_the_available_facade(self):
        for kind, relief in (('rose', 'cathedral'), ('window', 'nave')):
            widths = []
            for span, eave in ((8., 8.), (20., 20.)):
                with self.subTest(kind=kind, span=span):
                    self.mesh = b.Mesh()
                    ring = np.array([(0., 0.), (span, 0.), (span, 6.), (0., 6.)])
                    door = fc.Detail('door', 0., self.wood, self.metal, pointed=True, relief=relief)
                    central = fc.Detail(kind, 0., self.glass, self.trim, pointed=True, relief=relief, depth=.28)
                    side = fc.Detail('window', 0., self.shade, self.trim, pointed=True, relief=relief)
                    fc.wall(self.mesh, ring[0], ring[1], -2., lambda _: eave, self.stone, self.trim, self.shade, ring,
                            [(span*.5, 1.94, .04, 2., .65, door), (span*.17, 1., eave*.45, eave*.67, .5, side),
                             (span*.83, 1., eave*.45, eave*.67, .5, side)],
                            detail=central, central_glass=central)
                    tris, mats, _ = self.geometry()
                    glass = tris[mats == self.glass[0]]
                    self.assertEqual(len(glass), 24 if kind == 'rose' else 5)
                    self.assertTrue(np.allclose(glass[:, :, 1], central.depth))
                    left, right = glass[:, :, 0].min(), glass[:, :, 0].max()
                    widths.append(right-left)
                    self.assertAlmostEqual((right+left)*.5, span*.5)
                    self.assertGreater(left, span*.17+.50)
                    self.assertLess(right, span*.83-.50)
                    sill, top = glass[:, :, 2].min(), glass[:, :, 2].max()
                    self.assertGreater(sill, 2.65+fc.MASONRY_GAP_M)
                    self.assertLess(top, eave-fc.MASONRY_GAP_M)
                    centre = np.array([(span*.5, (sill+top)*.5)])
                    facade = tris[np.isclose(tris[:, :, 1], 0.).all(axis=1)]
                    self.assertFalse(any(polygon.contains_points(t[:, (0, 2)], centre)[0] for t in facade))
            self.assertGreater(widths[1], widths[0]*1.65)

    def test_matched_belfry_reveals_form_open_arch_without_back_panels(self):
        self.ring[2:, 1] = .46
        detail = fc.Detail('open_belfry', None, self.shade, self.wood, depth=.23)
        for side in (0, 2):
            self.wall(detail, (4., 1.65, 1.8, 3.12, .61), side=side)
        tris, _, colors = self.geometry()
        self.assertFalse((colors == self.shade[1]).all(axis=1).any())
        midpoint = tris[(np.isclose(tris[:, :, 1], .23)).any(axis=1)]
        self.assertEqual(len(midpoint), 28)
        for x in (3.175, 4., 4.825):
            self.assertTrue((np.isclose(midpoint[:, :, 0], x) & np.isclose(midpoint[:, :, 1], .23)).any())

    def test_closed_belfry_balances_recessed_void_and_louvres(self):
        detail = fc.Detail('belfry', None, self.shade, self.wood, depth=.23)
        self.wall(detail, (4., 1.28, 1.8, 3.12, .5))
        tris, mats, colors = self.geometry()
        self.assertTrue((colors == self.shade[1]).all(axis=1).any())
        louvres = tris[mats == self.wood[0]]
        self.assertEqual(len(louvres), 32)
        self.assertGreater(louvres[:, :, 1].min(), 0.)
        self.assertAlmostEqual(louvres[:, :, 1].max(), detail.depth)

    def test_level_four_attaches_a_capped_stepped_buttress_between_windows(self):
        ring = np.array([(0., 0.), (14., 0.), (14., 6.), (0., 6.)])
        detail = fc.Detail('window', 0., self.glass, self.metal, self.trim, dressed=True, pointed=True,
                           depth=.28, relief='nave')
        fc.wall(self.mesh, ring[0], ring[1], -2., lambda _: 8., self.stone, self.trim, self.shade, ring,
                [(4., 1.35, 2.4, 4.6, .69), (10., 1.35, 2.4, 4.6, .69)], detail=detail)
        tris, mats, _ = self.geometry()
        self.assertAlmostEqual(float(tris[:, :, 1].min()), -.42)
        self.assertAlmostEqual(float(tris[:, :, 1].max()), .28)
        self.assertGreater((mats == self.metal[0]).sum(), 45)
        buttress = tris[(tris[:, :, 1] < -1e-6).any(axis=1)]
        self.assertEqual(len(buttress), 22)
        self.assertLess(np.abs(buttress[:, :, 0]-7.).max(), .40)
        self.assertLess(buttress[:, :, 2].min(), 0.)
        cap = buttress[(buttress[:, :, 2] > 5.44).all(axis=1)]
        self.assertEqual(len(cap), 2)
        self.assertTrue((np.ptp(cap[:, :, 1], axis=1) > .40).all())
        self.assertTrue((np.cross(cap[:, 1]-cap[:, 0], cap[:, 2]-cap[:, 0])[:, 2] > 0.).all())
        self.assertLess(len(tris), 570)

    def test_buttress_leaves_clearance_from_an_adjacent_footprint_wall(self):
        ring = np.array([(0., 0.), (14., 0.), (14., 6.), (-2., 6.),
                         (-2., -3.), (10., -3.), (10., -.44), (0., -.44)])
        detail = fc.Detail('window', 0., self.glass, self.metal, self.trim, dressed=True, pointed=True,
                           depth=.28, relief='cathedral')
        fc.wall(self.mesh, ring[0], ring[1], -2., lambda _: 8., self.stone, self.trim, self.shade, ring,
                [(4., 1.35, 2.4, 4.6, .69), (10., 1.35, 2.4, 4.6, .69)], detail=detail)
        tris, mats, _ = self.geometry()
        self.assertGreater((mats == self.metal[0]).sum(), 45)
        self.assertTrue((tris[:, :, 1] >= 0.).all())

    def test_level_four_thin_wall_uses_the_same_shallow_joinery(self):
        self.ring[2:, 1] = .095
        data = []
        for relief in ('', 'nave'):
            with self.subTest(relief=relief):
                self.mesh = b.Mesh()
                detail = fc.Detail('window', 0., self.glass, self.metal, self.trim, dressed=True,
                                   depth=.28, relief=relief)
                self.wall(detail, (4., 1.14, 1.65, 2.95, .51))
                data.append(self.geometry()[0])
        np.testing.assert_array_equal(*data)

    def test_detailed_church_shell_closes_only_on_horizontal_bases(self):
        ring = np.array([(0., 0.), (28., 0.), (28., 15.), (0., 15.)])
        for profile in ('north', 'toulouse'):
            with self.subTest(profile=profile):
                spec = b.Spec(ring=ring, cls='church', seed=.4, height=8., fr_church=profile)
                geom = b.Mesh()
                self.assertTrue(frchurches.draw(geom, spec, 2., 4., self.looks))
                verts, uv, tris, mats, colors = geom.arrays()
                closed_verts, closed_tris, _, _ = shells.close(verts, tris, mats, (uv, colors), skirt=False)
                caps = closed_verts[closed_tris[len(tris):]]
                self.assertLess(len(caps), 65)
                self.assertTrue((np.ptp(caps[:, :, 2], axis=1) < 1e-6).all())

    def test_buttresses_do_not_extend_lite_or_collision_meshes(self):
        ring = np.array([(0., 0.), (28., 0.), (28., 15.), (0., 15.)])
        spec = b.Spec(ring=ring, cls='church', seed=.4, height=8., fr_church='north')
        for flags in ({}, {'lite': True}, {'collision': True}):
            with self.subTest(flags=flags):
                geom = b.Mesh()
                self.assertTrue(frchurches.draw(geom, spec, 0., 0., self.looks, **flags))
                verts = geom.arrays()[0]
                self.assertAlmostEqual(verts[:, 1].min(), 0. if flags else -.42)
