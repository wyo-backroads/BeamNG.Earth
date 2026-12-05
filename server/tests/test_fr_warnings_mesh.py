"""French warning and information plates contribute valid shared-material faces."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import json
import xml.etree.ElementTree as ET

import numpy as np

import cdae
import frroadmesh
import frwarningart
import frwarningsmesh as signs
import signmesh as sm


def vertices(mesh, material):
    used = {i for triangle, ink in zip(mesh.t, mesh.tm) if ink == material for i in triangle}
    return np.array([mesh.p[i] for i in sorted(used)])


class FrenchWarningMeshTest(TestCase):
    def test_french_controls_share_procedural_face_materials_with_static_props(self):
        shapes = Path(__file__).resolve().parents[2] / 'mod/beamng_earth/levels/beamng_earth/art/shapes/beamngEarth'
        palette = json.loads((shapes / 'regional_signs/main.materials.json').read_text())
        for group, build, legend in (
            ('fr_traffic/bne_fr_giveway', lambda m: signs.draw_yield(m, .90, 2.06), None),
            ('fr_traffic/bne_fr_giveway_m9c', lambda m: signs.draw_yield(m, .90, 2.06, plaque=True), sm.GLYPH),
            ('europe_stops/bne_eu_stop_fr', lambda m: signs.draw_stop(m, .812, 2.10), sm.GLYPH_WHITE),
        ):
            with self.subTest(prop=group):
                mesh = sm.Mesh()
                build(mesh)
                art = {sm.MATERIALS[i] for i in mesh.tm}
                model = ET.parse(shapes / (group + '.dae'))
                materials = {item.attrib['name'] for item in model.findall('.//{*}material')}
                self.assertTrue(art <= materials)
                for material in (sm.WHITE, sm.RED):
                    self.assertEqual(palette[sm.MATERIALS[material]]['Stages'][0]['retroreflectivity'], .8)
                expected = sm.print_ink(legend) if legend is not None else None
                inks = {i for i in mesh.tm if sm.printed_material(sm.MATERIALS[i])}
                self.assertEqual(inks, {expected} if expected is not None else set())
                if expected is not None:
                    self.assertTrue((vertices(mesh, expected)[:, 1] < frroadmesh.BOARD_FACE_Y).all())
                    stage = palette[sm.MATERIALS[expected]]['Stages'][0]
                    self.assertEqual(stage.get('retroreflectivity', 0.), .8 if legend == sm.GLYPH_WHITE else 0.)

    def test_each_plate_fits_and_writes_through_the_regional_cdae_path(self):
        mesh = sm.Mesh()
        for i, code in enumerate(sorted(signs.CODES)):
            with self.subTest(code=code):
                width, height = signs.dimensions(code, size=.90)
                start = len(mesh.p)
                mesh.transform((float(i) * 2, 0., 0.), (0., 1.))
                self.assertTrue(signs.draw(mesh, code.lower(), size=.90, centre_z=2.30, speed=70))
                points = np.array(mesh.p[start:]) - (float(i) * 2, 0., 2.30)
                self.assertTrue(np.isfinite(points).all())
                self.assertLessEqual(np.max(np.abs(points[:, 0])), width / 2 + 1e-9)
                self.assertLessEqual(np.max(np.abs(points[:, 2])), height / 2 + 1e-9)
        with TemporaryDirectory() as tmp:
            path = Path(tmp, 'signs.cdae')
            self.assertTrue(mesh.write(path))
            materials = {material['name'] for material in cdae.read(path)['materials']}
        self.assertTrue({'bne_sign_blue', 'bne_sign_metal', 'bne_sign_red', 'bne_sign_white',
                         'bne_fr_sign_ink_black', 'bne_fr_sign_ink_green'} <= materials)

    def test_warning_pictograms_stay_inside_the_white_panel(self):
        inner = signs._triangle_rings()[-1]
        for code in signs.TRIANGLES:
            with self.subTest(code=code):
                mesh = sm.Mesh()
                signs.draw(mesh, code, size=1., centre_z=0.)
                printed = {i for triangle, material in zip(mesh.t, mesh.tm)
                           if sm.printed_material(sm.MATERIALS[material]) for i in triangle}
                self.assertTrue(printed)
                for i in printed:
                    x, y, z = mesh.p[i]
                    self.assertLess(y, frroadmesh.BOARD_FACE_Y)
                    for (a, b), (c, d) in zip(inner, np.roll(inner, -1, axis=0)):
                        self.assertGreaterEqual((c - a) * (z - b) - (d - b) * (x - a), -1e-9)

    def test_bends_and_priority_crosses_are_centered_with_reliable_border_clearance(self):
        inner = signs._triangle_rings()[-1]
        edges = np.roll(inner, -1, axis=0) - inner
        edge_lengths = np.sqrt((edges*edges).sum(1))
        for code in sorted(frwarningart.BENDS | {'AB1', 'AB2'}):
            with self.subTest(code=code):
                mesh = sm.Mesh()
                signs.draw(mesh, code, size=.90, centre_z=1.8)
                points = vertices(mesh, sm.print_ink(sm.BLACK))[:, (0, 2)]
                points = (points-(0., 1.8))/.90
                delta = points[:, None, :] - inner
                clearance = (edges[:, 0]*delta[:, :, 1] - edges[:, 1]*delta[:, :, 0])/edge_lengths
                self.assertGreater(clearance.min(), .024)
                self.assertAlmostEqual(points[:, 0].min(), -points[:, 0].max())
        for right, left in (('A1A', 'A1B'), ('A1C', 'A1D')):
            mirrored = [(-x, z) for x, z in reversed(frwarningart.outline(right))]
            np.testing.assert_array_equal(mirrored, frwarningart.outline(left))
        self.assertGreater(max(z for _, z in frwarningart.outline('AB2')),
                           max(z for _, z in frwarningart.outline('AB1')) + .10)

    def test_pedestrian_zone_has_two_white_figures_inside_a_blue_square(self):
        self.assertEqual(signs.dimensions('B54', size=.70), (.70, .70))
        mesh = sm.Mesh()
        self.assertTrue(signs.draw(mesh, 'B54', size=.70, centre_z=0.))
        self.assertEqual(set(mesh.tm), {sm.BLUE, sm.WHITE, sm.METAL, sm.print_ink(sm.WHITE)})
        figures = vertices(mesh, sm.print_ink(sm.WHITE))
        self.assertTrue((figures[:, 1] < frroadmesh.BOARD_FACE_Y).all())
        self.assertLess(np.max(np.abs(figures[:, (0, 2)])), .70 / 2 - .038)
        adult = figures[figures[:, 0] < 0.]
        child = figures[figures[:, 0] > 0.]
        self.assertGreater(len(adult), 10)
        self.assertGreater(len(child), 10)
        self.assertGreater(np.ptp(adult[:, 2]), np.ptp(child[:, 2]))

    def test_lamps_are_coloured_top_to_bottom_and_two_way_arrows_are_black(self):
        lights = sm.Mesh()
        signs.draw(lights, 'A17', size=1., centre_z=0.)
        red, orange, green = [vertices(lights, sm.print_ink(ink)) for ink in (sm.RED, sm.YELLOW, sm.GREEN)]
        self.assertGreater(red[:, 2].min(), orange[:, 2].max())
        self.assertGreater(orange[:, 2].min(), green[:, 2].max())
        self.assertLess(red[0, 1], vertices(lights, sm.print_ink(sm.BLACK))[0, 1])

        opposing = sm.Mesh()
        signs.draw(opposing, 'A18', size=1., centre_z=0.)
        self.assertNotIn(sm.print_ink(sm.RED), opposing.tm)
        tips = [np.array([opposing.p[i] for i in triangle]) for triangle, material in zip(opposing.t, opposing.tm)
                if material == sm.print_ink(sm.BLACK)]
        self.assertEqual(len(tips), 6)
        left, right = tips[2], tips[5]
        self.assertLess(left[np.argsort(left[:, 0])[1], 2], left[:, 2].mean())
        self.assertGreater(right[np.argsort(right[:, 0])[1], 2], right[:, 2].mean())

    def test_recommended_speed_needs_a_valid_legend_and_ends_with_a_red_overprint(self):
        for code, speed in (('A24', 50), ('C4A', None), ('C4A', 70.5), ('C4B', 200), ('C4B', 'unknown')):
            with self.subTest(code=code, speed=speed):
                mesh = sm.Mesh()
                self.assertFalse(signs.draw(mesh, code, speed=speed))
                self.assertFalse(mesh.p)
        for code in ('C4A', 'C4B'):
            mesh = sm.Mesh()
            with patch.object(frroadmesh, 'lettering', wraps=frroadmesh.lettering) as lettering:
                self.assertTrue(signs.draw(mesh, code, speed='70'))
            self.assertEqual(lettering.call_args.args[1], '70')
            red = vertices(mesh, sm.print_ink(sm.RED))
            if code == 'C4B':
                white = vertices(mesh, sm.print_ink(sm.GLYPH_WHITE))
                self.assertLess(red[0, 1], white[0, 1])
            else:
                self.assertEqual(len(red), 0)

    def test_equipment_zone_faces_have_distinct_text_border_and_exit_mark(self):
        self.assertEqual(signs.dimensions('B58', size=.60), (.60, .60*signs.WINTER_ZONE_RATIO))
        for code, text, border in (('B58', 'ZONE', sm.RED), ('B59', 'FIN DE ZONE', sm.BLACK)):
            with self.subTest(code=code):
                mesh = sm.Mesh()
                with patch.object(frroadmesh, 'lettering', wraps=frroadmesh.lettering) as lettering:
                    self.assertTrue(signs.draw(mesh, code, size=1., centre_z=0.))
                self.assertEqual(lettering.call_args.args[1], text)
                self.assertIn(sm.WINTER_GREY_INK, mesh.tm)
                self.assertIn(border, mesh.tm)
                self.assertLess(len(mesh.t), 400)
                black = vertices(mesh, sm.print_ink(sm.BLACK))
                self.assertEqual(np.min(black[:, 1]) < frroadmesh.LETTERING_Y-.018, code == 'B59')
