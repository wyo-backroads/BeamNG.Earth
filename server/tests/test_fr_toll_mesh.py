"""French toll meshes keep the surveyed traffic openings clear."""
from concurrent.futures import CancelledError
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

import numpy as np

import buildings
import fast
import frroadmesh
import frtolls
import revisit
import roadrecovery
import signmesh


class FrenchTollMeshTests(unittest.TestCase):
    def test_failed_optional_art_rolls_back_and_keeps_the_canopy_booth_and_other_lane(self):
        centre, travel = (5., 20., 2.), (.6, .8)
        lanes = (frtolls.Lane(-3.2, 6.4, options=('card',)), frtolls.Lane(3.2, 6.4, options=('arrow',)))
        pads = (frtolls.Pad(0., 0., 2., 6., 1.3, divider=True),)
        feet = (frtolls.Foot(-7.5, 0., 2.), frtolls.Foot(7.5, 0., 2.))
        expected, actual = signmesh.Mesh(), signmesh.Mesh()
        for mesh in (expected, actual):
            mesh.box(signmesh.METAL, (0., 0., 0.), (.15, .15, .15))
        with mock.patch.object(frtolls, '_island_beacon', return_value=False):
            self.assertTrue(frtolls.draw(expected, centre, travel, (replace(lanes[0], options=()), lanes[1]),
                                         pads, supports=feet))

        def fail_after(draw):
            def build(*args, **kwargs):
                draw(*args, **kwargs)
                raise ValueError('incomplete artwork')
            return build

        sign = frtolls._sign

        def lane_sign(mesh, colors, lane):
            return (fail_after(sign) if lane == lanes[0] else sign)(mesh, colors, lane)

        with (revisit.scope() as state, roadrecovery.scope('test') as omitted,
              self.assertLogs('earthd.roads', level='WARNING'),
              mock.patch.object(frtolls, '_island_beacon', side_effect=fail_after(frtolls._island_beacon)),
              mock.patch.object(frtolls, '_name_plate', side_effect=fail_after(frtolls._name_plate)),
              mock.patch.object(frtolls, '_sign', side_effect=lane_sign)):
            self.assertTrue(frtolls.draw(actual, centre, travel, lanes, pads, supports=feet, name='PÉAGE'))

        self.assertEqual(omitted, ['toll island beacon', 'toll canopy nameplates', 'toll canopy lane sign'])
        self.assertFalse(state.complete)
        for buffer in ('p', 'uv', 't', 'tm', 'offset', 'axes'):
            np.testing.assert_array_equal(getattr(actual, buffer), getattr(expected, buffer))
        self.assertEqual(actual.materials, expected.materials)
        self.assertIn(actual.materials.index(frtolls.TOLL_MATERIALS['glass']), actual.tm)
        self.assertIn(actual.materials.index(frtolls.TOLL_MATERIALS['roof']), actual.tm)
        self.assertIn(actual.materials.index(frtolls.TOLL_MATERIALS['green']), actual.tm)

    def test_optional_mesh_transaction_reraises_cancellation_and_native_failure(self):
        for error, scoped in ((CancelledError('cancelled'), True), (fast.NativeMissing('native'), True),
                              (ValueError('unscoped'), False)):
            with self.subTest(error=error):
                mesh = signmesh.Mesh()
                offset, axes = mesh.offset, mesh.axes

                def fail(mesh):
                    frtolls._palette(mesh)
                    mesh.transform((3., 4., 5.), (1., 0.))
                    mesh.box(signmesh.METAL, (0., 0., 0.), (.15, .15, .15))
                    raise error

                with self.assertRaises(type(error)):
                    if scoped:
                        with roadrecovery.scope('test') as omitted:
                            frtolls.mesh_detail('toll canopy module', mesh, fail)
                    else:
                        frtolls.mesh_detail('toll canopy module', mesh, fail)
                if scoped:
                    self.assertEqual(omitted, [])
                self.assertEqual((mesh.p, mesh.uv, mesh.t, mesh.tm), ([], [], [], []))
                self.assertFalse(hasattr(mesh, 'materials'))
                self.assertIs(mesh.offset, offset)
                self.assertIs(mesh.axes, axes)

    def test_canopy_and_booth_keep_both_senses_open(self):
        lanes = (frtolls.Lane(-4.2, 3.15, -1, ('telepeage', 'arrow'), -4.38),
                 frtolls.Lane(0., 3.2, 1, ('card',)),
                 frtolls.Lane(4.2, 3.15, 1, ('telepeage',)))
        feet = tuple(frtolls.Foot(x, y, .5) for x in (-6.4, 6.4) for y in (-2., 2.))
        pads = (frtolls.Pad(-2.1, 0., .5, 7., .95), frtolls.Pad(2.1, 0., .5, 7., .95),
                frtolls.Pad(0., 0., .5, 7., .95))  # a candidate that would block the centre lane
        m = signmesh.Mesh()
        self.assertTrue(frtolls.draw(m, (0., 0., .5), (0., 1.), lanes, pads, supports=feet, width=15.,
                                     name='Aire-sur-la-Lys'))
        points = np.asarray(m.p)
        low = points[points[:, 2] < .5 + frtolls.PANEL_CLEARANCE]
        self.assertGreater(len(low), 50)
        for lane in lanes:
            self.assertFalse(np.any(np.abs(low[:, 0] - lane.x) < lane.width / 2 - 1e-8))
        glass = m.materials.index(frtolls.TOLL_MATERIALS['glass'])
        green = m.materials.index(frtolls.TOLL_MATERIALS['green'])
        field = points[np.asarray(m.t)[np.asarray(m.tm) == green]]
        self.assertTrue(np.any(field[:, :, 1] < -4.5))  # Payment-only lanes carry attached open indicators.
        field = field[np.all(field[:, :, 1] > 0., axis=1)]
        self.assertGreater(len(field), 0)
        self.assertTrue(np.all(field[:, :, 1] > 4.5))
        self.assertTrue(np.all(np.cross(field[:, 1] - field[:, 0], field[:, 2] - field[:, 0])[:, 1] > 0.))
        self.assertLess(np.max(field[:, :, 0]), -4.38)
        self.assertIn(glass, m.tm)
        self.assertIn(signmesh.print_ink(signmesh.GLYPH), m.tm)
        self.assertIn(signmesh.print_ink(signmesh.GLYPH_WHITE), m.tm)
        self.assertNotIn(signmesh.GLYPH, m.tm)
        self.assertNotIn(signmesh.GLYPH_WHITE, m.tm)
        self.assertEqual(np.ptp(points[points[:, 2] > 6.5, 0]), 15.)
        for foot in feet:
            approach_support = points[(abs(points[:, 0] - foot.x) <= .33) & (abs(points[:, 1] - foot.y) <= .37)]
            self.assertLessEqual(approach_support[:, 2].min(), foot.z - .70)
            self.assertGreaterEqual(approach_support[:, 2].max(), .5 + frtolls.ROOF_CLEARANCE)

        # One pair of name-plate backs physically meets the physical canopy fascia.
        title = points[np.asarray(m.t)[np.asarray(m.tm) == signmesh.print_ink(signmesh.GLYPH_WHITE)]]
        title = title[np.all(title[:, :, 2] > .5 + frtolls.ROOF_CLEARANCE + .36, axis=1)]
        self.assertGreater(len(title), 0)
        self.assertTrue(np.allclose(abs(title[:, :, 1]), 4.5 + frtolls.PLATE_BACK - .002 - frtolls.LETTER_FACE))

        roof = m.materials.index(frtolls.TOLL_MATERIALS['roof'])
        roof_parts = points[np.asarray(m.t)[np.asarray(m.tm) == roof]]
        transverse = roof_parts[(np.ptp(roof_parts[:, :, 0], axis=1) > 12.) &
                                (np.max(roof_parts[:, :, 2], axis=1) < .5 + frtolls.ROOF_CLEARANCE + .04)]
        self.assertGreater(len(transverse), 0)
        self.assertGreaterEqual(np.min(transverse[:, :, 2]), .5 + frtolls.PANEL_CLEARANCE)

    def test_unsafe_or_missing_supports_leave_mesh_untouched(self):
        lanes = (frtolls.Lane(0., 3.20, 1, ('card',)),)
        m = signmesh.Mesh()
        feet = (frtolls.Foot(0., 0., 0.), frtolls.Foot(3.1, 0., 0.))
        self.assertFalse(frtolls.draw(m, (0., 0., 0.), (0., 1.), lanes, supports=feet))
        self.assertFalse(frtolls.draw_advance(m, (0., 0., 0.), (0., 1.), lanes, supports=feet))
        self.assertEqual(m.p, [])

    def test_divider_booth_is_drawn_only_between_open_driving_lanes(self):
        lanes = (frtolls.Lane(-3.2, 6.4, options=('arrow',)), frtolls.Lane(3.2, 6.4, options=('arrow',)))
        feet = (frtolls.Foot(-7.5, 0., 0.), frtolls.Foot(7.5, 0., 0.))
        pads = (frtolls.Pad(0., 0., 0., 6., 1.3, divider=True),
                frtolls.Pad(2., 0., 0., 6., 1.3, divider=True))
        mesh = signmesh.Mesh()
        self.assertTrue(frtolls.draw(mesh, (0., 0., 0.), (0., 1.), lanes, pads, supports=feet))
        glass = mesh.materials.index(frtolls.TOLL_MATERIALS['glass'])
        faces = np.asarray(mesh.p)[np.asarray(mesh.t)[np.asarray(mesh.tm) == glass]]
        self.assertGreater(len(faces), 0)
        self.assertTrue(np.all(np.abs(faces[:, :, 0]) < pads[0].width / 2))
        marker = mesh.materials.index(frtolls.TOLL_ISLAND_GREEN)
        faces = np.asarray(mesh.p)[np.asarray(mesh.t)[np.asarray(mesh.tm) == marker]]
        self.assertGreater(len(faces), 0)
        self.assertLess(abs(faces[:, :, 0]).max(), pads[0].width / 2)
        self.assertGreater(faces[:, :, 1].min(), -pads[0].length / 2)
        self.assertLess(faces[:, :, 1].max(), -2.5)  # On the island nose facing approaching traffic.
        self.assertLess(faces[:, :, 2].min(), .18)
        self.assertGreater(faces[:, :, 2].max(), .55)

    def test_narrow_divider_kiosk_uses_checked_slow_lane_opening(self):
        lanes = (frtolls.Lane(-2.24, 4.48), frtolls.Lane(2.24, 4.48))
        feet = (frtolls.Foot(-5.9, 0., 0.), frtolls.Foot(5.9, 0., 0.))
        for opening, has_booth in ((4., False), (3.50, True)):
            pad = frtolls.Pad(0., 0., 0., 4.5, .92, divider=True, opening=opening)
            mesh = signmesh.Mesh()
            self.assertTrue(frtolls.draw(mesh, (0., 0., 0.), (0., 1.), lanes, (pad,), supports=feet))
            glass = mesh.materials.index(frtolls.TOLL_MATERIALS['glass'])
            self.assertEqual(glass in mesh.tm, has_booth)
            if has_booth:
                parts = np.asarray(mesh.p)[np.asarray(mesh.t)[np.asarray(mesh.tm) == glass]]
                self.assertLess(np.max(np.abs(parts[:, :, 0])), pad.width / 2)

    def test_mapped_canopy_of_unknown_height_keeps_independent_booths(self):
        lanes = (frtolls.Lane(-2.45, 3.1, 1, ('arrow',)), frtolls.Lane(2.45, 3.1, 1, ('arrow',)))
        pads = (frtolls.Pad(0., 0., 0., 6., 1.4),)
        m = signmesh.Mesh()
        self.assertTrue(frtolls.draw(m, (0., 0., 0.), (0., 1.), lanes, pads, width=11.,
                                     existing_roof=True, name='PÉAGE'))
        self.assertNotIn(m.materials.index(frtolls.TOLL_MATERIALS['roof']), m.tm)
        self.assertIn(m.materials.index(frtolls.TOLL_MATERIALS['glass']), m.tm)
        self.assertNotIn(m.materials.index(frtolls.TOLL_MATERIALS['green']), m.tm)
        self.assertNotIn(frtolls.TOLL_ISLAND_GREEN, m.materials)
        self.assertNotIn(signmesh.GLYPH_WHITE, m.tm)
        self.assertLess(np.max(np.asarray(m.p)[:, 2]), frtolls.PANEL_CLEARANCE)

    def test_wide_advance_is_batched_and_can_be_serialized(self):
        options = (('car', 'left'), ('telepeage', 'card', 'cash', 'down'), ('truck', 'right'))
        lanes = tuple(frtolls.Lane(i * 3.9 - 23.4, 3.4, 1, options[i % len(options)]) for i in range(13))
        feet = (frtolls.Foot(-26., 0., 0.), frtolls.Foot(26., 0., 0.))
        m = signmesh.Mesh((0., 1., 0.))
        self.assertTrue(frtolls.draw_advance(m, (0., 5., 0.), (1., 0.), lanes, supports=feet, name='PÉAGE'))
        self.assertLess(len(m.p), 12000)
        self.assertLessEqual(len(set(m.tm)), 10)
        self.assertNotIn(signmesh.GLYPH_WHITE, m.tm)
        amber = m.materials.index(frtolls.TOLL_MATERIALS['amber'])
        field = np.asarray(m.p)[np.asarray(m.t)[np.asarray(m.tm) == amber]]
        self.assertTrue(np.all(field[:, :, 0] < -.15))
        self.assertTrue(np.all(np.cross(field[:, 1] - field[:, 0], field[:, 2] - field[:, 0])[:, 0] < 0.))
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / 'tolls.cdae'
            self.assertTrue(m.write(output))
            self.assertGreater(output.stat().st_size, 0)

    def test_lane_art_and_generic_title_partition_the_entire_plate(self):
        lanes = (('telepeage', 'card', 'cash', 'down'), ('car', 'left'), ('truck', 'right'),
                 ('30', 'closed'), ('card',), ('telepeage',))
        for options in lanes:
            with self.subTest(options=options):
                m = signmesh.Mesh()
                colors = frtolls._palette(m)
                width = min(3.2 - .24, max(1.18, len(options) * .60))
                height, z = 1.21, frtolls.PANEL_CLEARANCE + .1 + 1.21 / 2
                self.assertTrue(frtolls._sign(m, colors, frtolls.Lane(0., 3.2, options=options), advance=True))
                self.assert_flat_plate(m, width, height, z)

        m = signmesh.Mesh()
        colors = frtolls._palette(m)
        frtolls._name_plate(m, colors, 'PÉAGE', 6.5, 1.46)
        self.assert_flat_plate(m, 1.46, .38, 6.5)
        self.assertNotIn(signmesh.GLYPH_WHITE, m.tm)

    def test_roadside_countdown_post_and_clamps_stay_behind_plate(self):
        m = signmesh.Mesh()
        foot = frtolls.Foot(0., 0., .25)
        road_z = 1.45  # The road is above the shoulder footing.
        with mock.patch.object(frroadmesh, 'lettering', wraps=frroadmesh.lettering) as letters:
            self.assertTrue(frtolls.draw_advance(m, (0., 0., road_z), (0., 1.), (), supports=(foot,),
                                                 name='PÉAGE', roadside=True, distance_m=1000))
        self.assertEqual(letters.call_args.args[1], '1 000 m')
        faces = np.asarray(m.p)[np.asarray(m.t)]
        materials = np.asarray(m.tm)
        steel = faces[materials == signmesh.METAL]
        self.assertGreaterEqual(np.min(steel[:, :, 1]), frtolls.PLATE_FACE - 1e-10)
        support = steel[np.min(steel[:, :, 1], axis=1) >= .007 - 1e-10]
        self.assertTrue(np.any(np.isclose(support[:, :, 1], .007)))  # Clamp touches rear skin.
        printed = faces[materials == signmesh.print_ink(signmesh.GLYPH)]
        self.assertGreater(len(printed), 0)
        self.assertTrue(np.allclose(printed[:, :, 1], frtolls.LETTER_FACE))
        self.assertGreater(np.min(printed[:, :, 2]), road_z + frtolls.ROADSIDE_CLEARANCE_M)
        self.assertLess(np.max(printed[:, :, 2]), road_z + frtolls.ROADSIDE_CLEARANCE_M + frtolls.DISTANCE_HEIGHT)
        fascia = faces[np.all(np.isclose(faces[:, :, 1], frtolls.PLATE_FACE), axis=1)]
        self.assertAlmostEqual(np.min(fascia[:, :, 2]), road_z + frtolls.ROADSIDE_CLEARANCE_M)
        concrete = faces[materials == m.materials.index(frtolls.TOLL_MATERIALS['concrete'])]
        self.assertLess(np.min(concrete[:, :, 2]), foot.z)
        self.assertGreater(np.max(concrete[:, :, 2]), foot.z)

    def test_numbered_overhead_board_attaches_to_the_beam(self):
        m = signmesh.Mesh()
        feet = (frtolls.Foot(-3., 0., 0.), frtolls.Foot(3., 0., 0.))
        lanes = (frtolls.Lane(0., 3.20, options=('arrow',)),)
        with mock.patch.object(frroadmesh, 'lettering', wraps=frroadmesh.lettering) as letters:
            self.assertTrue(frtolls.draw_advance(m, (0., 0., 0.), (0., 1.), lanes, supports=feet,
                                                 name='PÉAGE', distance_m=750))
        self.assertEqual(letters.call_args.args[1], '750 m')
        faces = np.asarray(m.p)[np.asarray(m.t)]
        branches = faces[(np.asarray(m.tm) == signmesh.METAL) &
                         np.any(np.isclose(faces[:, :, 1], -.163), axis=1)]
        self.assertGreater(len(branches), 0)
        beam_top = frtolls.PANEL_CLEARANCE + 1.32 + .14
        self.assertLess(np.min(branches[:, :, 2]), beam_top)
        self.assertGreater(np.max(branches[:, :, 2]), beam_top + frtolls.DISTANCE_HEIGHT)

    def test_roadside_payment_and_split_profiles_render_only_their_verified_legends(self):
        for profile, labels in (
            (frtolls.ApproachProfile('telepeage'), ('600 m', 'Télépéage')),
            (frtolls.ApproachProfile('stopless', side='left', vehicles=('car', 'truck')),
             ('600 m', 'Voies de gauche', 'Télépéage', 'sans arrêt')),
            (frtolls.ApproachProfile('split', route='A 26', legend='Péage de Setques'),
             ('600 m', 'A 26', 'Péage de Setques')),
        ):
            with self.subTest(profile=profile.mode):
                m = signmesh.Mesh()
                foot = frtolls.Foot(0., 0., 0.)
                width = frtolls.profile_width(profile)
                with (mock.patch.object(frroadmesh, 'lettering', wraps=frroadmesh.lettering) as paint,
                      mock.patch.object(frtolls, '_peage', wraps=frtolls._peage) as peage):
                    rendered = frtolls.draw_advance(m, (0., 0., 0.), (0., 1.), (), width=width,
                                                     supports=(foot,), name='PÉAGE', roadside=True,
                                                     distance_m=600, profile=profile)
                self.assertTrue(rendered)
                self.assertEqual(tuple(call.args[1] for call in paint.call_args_list), labels)
                self.assertEqual(peage.call_count, int(profile.mode == 'split'))
                faces = np.asarray(m.p)[np.asarray(m.t)]
                palette = np.asarray(m.tm)
                steel = faces[palette == signmesh.METAL]
                self.assertGreaterEqual(np.min(steel[:, :, 1]), frtolls.PLATE_FACE - 1e-10)
                self.assertAlmostEqual(np.ptp(faces[:, :, 0]), width)
                hidden = set((signmesh.GLYPH, signmesh.GLYPH_WHITE))
                self.assertTrue(hidden.isdisjoint(palette))
                art = faces[np.all(np.isclose(faces[:, :, 1], frtolls.PLATE_FACE), axis=1)]
                self.assertAlmostEqual(np.min(art[:, :, 2]), frtolls.ROADSIDE_CLEARANCE_M)

    def assert_flat_plate(self, mesh, width, height, z):
        faces = np.asarray(mesh.p)[np.asarray(mesh.t)]
        patch = faces[np.all(np.isclose(faces[:, :, 1], frtolls.PLATE_FACE, atol=1e-10), axis=1)]
        normal = np.cross(patch[:, 1] - patch[:, 0], patch[:, 2] - patch[:, 0])
        self.assertTrue(np.all(normal[:, 1] <= 1e-10))
        outline = frroadmesh._outline(width, height, z, .037)
        area = buildings._area2(np.asarray(outline)) / 2.
        self.assertAlmostEqual(-normal[:, 1].sum() / 2., area, places=10)
        self.assertTrue(np.all(faces[:, :, 1] >= frtolls.LETTER_FACE - 1e-10))

    def test_materials_loaded_by_the_regional_sign_mesh(self):
        root = Path(__file__).resolve().parents[2]
        path = root / 'mod/beamng_earth/levels/beamng_earth/art/shapes/beamngEarth/regional_signs/main.materials.json'
        materials = json.loads(path.read_text())
        for name in frtolls.TOLL_MATERIALS.values():
            self.assertEqual(materials[name]['mapTo'], name)
        self.assertEqual(len({value['persistentId'] for value in materials.values()}), len(materials))
