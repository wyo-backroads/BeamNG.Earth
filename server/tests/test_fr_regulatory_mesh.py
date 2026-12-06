"""Native French regulatory palettes, symbols and board geometry."""
import unittest

import numpy as np

import frregulatorymesh as fr
import shells
import signmesh as sm


def _paint_at(mesh, x, z):
    """Front-most paint at a point in the normalized unit-radius plate."""
    p = np.asarray(mesh.p)[np.asarray(mesh.t)]
    face = np.isclose(p[:, :, 1], p[:, :1, 1]).all(axis=1)
    plane = p[:, :, (0, 2)]
    a = np.roll(plane, -1, axis=1)-plane
    b = np.array([x, z])-plane
    inside = np.all(a[:, :, 0]*b[:, :, 1]-a[:, :, 1]*b[:, :, 0] >= -1e-9, axis=1)
    hits = np.flatnonzero(face & inside)
    return mesh.tm[hits[np.argmin(p[hits, 0, 1])]]


class RegulatoryMeshTest(unittest.TestCase):
    def build(self, code, size=2., centre_z=0., speed=30):
        mesh = sm.Mesh()
        self.assertTrue(fr.draw(mesh, code, size=size, centre_z=centre_z, speed=speed))
        return mesh

    def test_every_code_has_closed_body_and_front_facing_art(self):
        for code in sorted(fr.CODES):
            with self.subTest(code=code):
                mesh = self.build(code, size=.65, centre_z=2.32)
                p, t, mats = np.array(mesh.p), np.array(mesh.t), np.array(mesh.tm)
                self.assertAlmostEqual(np.ptp(p[:, 0]), .65)
                self.assertAlmostEqual(np.ptp(p[:, 2]), .65)
                self.assertLess(len(t), 400)
                normals = np.cross(p[t[:, 1]]-p[t[:, 0]], p[t[:, 2]]-p[t[:, 0]])
                self.assertTrue((np.linalg.norm(normals, axis=1) > 1e-10).all())
                ink = np.array([sm.printed_material(sm.MATERIALS[i]) for i in mats])
                self.assertTrue((normals[mats != sm.METAL, 1] < 0.).all())
                self.assertEqual(shells.open_loops(p, t[~ink]), [])

    def test_priority_and_parking_regimes_keep_distinct_faces(self):
        for code, point, color in (
            ('AB6', (.24, .24), sm.YELLOW), ('AB7', (.24, .24), sm.BLACK),
            ('AB7', (-.24, .24), sm.YELLOW), ('B0', (0., 0.), sm.WHITE),
            ('B6A1', (-.30, .30), sm.RED), ('B6A1', (.30, .30), sm.BLUE),
            ('B6D', (-.30, .30), sm.RED), ('B6D', (.30, .30), sm.RED),
            ('B6D', (0., .41), sm.BLUE), ('B31', (.30, .30), sm.BLACK),
        ):
            with self.subTest(code=code, point=point):
                self.assertEqual(_paint_at(self.build(code), *point), color)

    def test_cycleway_end_and_prohibition_have_distinct_paint_and_shapes(self):
        end = self.build('C114')
        restriction = self.build('B9B')
        self.assertEqual(_paint_at(end, .65, .65), sm.print_ink(sm.RED))
        self.assertEqual(_paint_at(end, -.85, .85), sm.BLUE)
        self.assertEqual(_paint_at(restriction, 0., .87), sm.RED)
        self.assertIn(sm.print_ink(sm.WHITE), end.tm)
        self.assertIn(sm.print_ink(sm.BLACK), restriction.tm)
        self.assertNotIn(sm.BLUE, restriction.tm)

    def test_b7b_adds_a_moped_to_car_and_motorcycle_restriction(self):
        black = sm.print_ink(sm.BLACK)
        variants = []
        for code in ('B7A', 'B7B'):
            mesh = self.build(code)
            p = np.asarray(mesh.p)[np.asarray(mesh.t)[np.array(mesh.tm) == black]]
            center = p.mean(axis=1)
            self.assertTrue((center[:, 0] > .18).any())
            self.assertTrue((center[:, 2] > .35).any())
            self.assertIn(sm.print_ink(sm.RED), mesh.tm)
            variants.append(p)
        self.assertGreater(len(variants[1]), len(variants[0])+30)

    def test_minimum_speed_faces_need_explicit_valid_numbers(self):
        for code in fr.SPEED_CODES:
            mesh = sm.Mesh()
            for invalid in (None, 'none', True, 0, 34.5, float('nan'), float('inf')):
                self.assertFalse(fr.draw(mesh, code, speed=invalid))
            self.assertEqual(mesh.t, [])
            self.assertNotEqual(self.build(code, speed='30').uv, self.build(code, speed=50).uv)
        self.assertEqual(fr.dimensions('AB6', .71), (.71, .71))
        self.assertIsNone(fr.dimensions('invalid'))

    def test_end_of_posted_limit_uses_black_digits_and_stripe(self):
        board = self.build('B33', speed=60)
        black = sm.print_ink(sm.BLACK)
        self.assertIn(sm.print_ink(sm.GLYPH), board.tm)
        self.assertEqual(_paint_at(board, .50, .50), black)
        self.assertEqual(_paint_at(board, -.50, .50), sm.WHITE)
        self.assertNotIn(sm.RED, board.tm)

    def test_alternate_parking_dates_and_turn_symbols_are_distinct(self):
        white = sm.print_ink(sm.GLYPH_WHITE)
        first, second, zone = (self.build(code) for code in ('B6A2', 'B6A3', 'B6B2'))
        self.assertIn(white, first.tm)
        self.assertIn(white, second.tm)
        self.assertEqual(zone.tm.count(white), first.tm.count(white)+second.tm.count(white))
        self.assertNotEqual(first.uv, second.uv)
        left, right, uturn = [self.build(code) for code in ('B2A', 'B2B', 'B2C')]
        for sign in (left, right, uturn):
            self.assertIn(sm.print_ink(sm.RED), sign.tm)
            self.assertIn(sm.print_ink(sm.BLACK), sign.tm)
        self.assertFalse(np.allclose(np.asarray(left.p), np.asarray(right.p)))

    def test_mandatory_direction_faces_keep_right_left_and_fork_distinct(self):
        white = sm.print_ink(sm.WHITE)
        for code, on_arrow, off_arrow in (
            ('B21-1', (.61, 0.), (0., .47)), ('B21-2', (-.61, 0.), (0., .47)),
            ('B21A1', (.46, -.46), (-.46, -.46)), ('B21A2', (-.46, -.46), (.46, -.46)),
            ('B21B', (0., .58), (.58, 0.)), ('B21C1', (.56, .19), (-.56, .19)),
            ('B21C2', (-.56, .19), (.56, .19)), ('B21D1', (-.145, .64), (-.55, .022)),
            ('B21D2', (.145, .64), (.55, .022)), ('B21E', (.62, .151), (0., .64)),
        ):
            with self.subTest(code=code):
                mesh = self.build(code)
                self.assertEqual(_paint_at(mesh, *on_arrow), white)
                self.assertEqual(_paint_at(mesh, *off_arrow), sm.BLUE)

    def test_b15_opposing_arrows_and_b34_faces_do_not_confuse_priority(self):
        mesh = self.build('B15')
        black, red = sm.print_ink(sm.BLACK), sm.print_ink(sm.RED)
        self.assertEqual(_paint_at(mesh, -.282, -.56), black)
        self.assertEqual(_paint_at(mesh, .282, .56), red)
        self.assertEqual(_paint_at(mesh, -.282, .49), black)
        for code in ('B34', 'B34A'):
            mesh = self.build(code)
            self.assertEqual(_paint_at(mesh, .46, .46), black)
            self.assertNotIn(red, mesh.tm)
            self.assertNotIn(sm.RED, mesh.tm)

    def test_chain_requirement_and_end_sign_share_a_white_tyre(self):
        chains, end = self.build('B26'), self.build('B44')
        white, red = sm.print_ink(sm.WHITE), sm.print_ink(sm.RED)
        for plate in (chains, end):
            self.assertEqual(_paint_at(plate, .49, 0.), white)
            self.assertEqual(_paint_at(plate, -.42, 0.), white)
            self.assertEqual(_paint_at(plate, .175, 0.), sm.BLUE)
        self.assertEqual(_paint_at(chains, .15, .15), sm.BLUE)
        self.assertEqual(_paint_at(end, .15, .15), red)
