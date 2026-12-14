"""Generated operator information and the full 3-D clearance at a reader beam."""
from datetime import date
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import frfreeflow
import frtolls
import frtollsites
import highwaysigns
import signmesh
import signroads
from test_fr_toll_sites import FRAME, flat


class FreeFlowInformationTests(unittest.TestCase):
    def setUp(self):
        self.tags = {'operator': 'SAPN', 'highway:ref': 'A 13'}
        self.area = (-500., -70., 500., 70.)
        self.road = signroads.Spec(12., 'motorway', True, 1, False, 130., drive_width=7., lanes=2)
        self.roads = [('main', self.road, np.array([[-650., 0., 0.], [650., 0., 0.]]), 12.)]
        self.nodes = [(0., 0., 'toll_gantry', self.tags, '10')]
        self.context = SimpleNamespace(pavements=lambda *a: self.roads)

    def layout(self, box=None):
        with (patch('frtollsites._references', return_value=[]),
              patch('frtollsource.gantries', return_value=self.nodes), patch('frtollsource.nodes', return_value=[]),
              patch('euguardrails.country_at', return_value='FR')):
            return frtollsites.tile_layout(None, FRAME, box or self.area, flat, self.context)[1]

    def test_operator_and_era(self):
        qualify = frfreeflow.operator
        self.assertEqual(qualify(self.tags), 'sanef.com')
        self.assertFalse(qualify(self.tags, date(2023, 1, 1)))
        self.assertFalse(qualify(dict(self.tags, start_date='2027-01-01')))
        self.assertFalse(qualify(dict(self.tags, end_date='2026-12-01')))
        self.assertFalse(qualify(dict(self.tags, **{'highway:ref': 'A14'})))
        self.assertTrue(qualify(dict(self.tags, **{'highway:ref': 'A14'}), date(2026, 9, 1)))
        self.assertFalse(qualify(dict(self.tags, **{'highway:ref': 'A79'})))
        self.assertFalse(qualify(dict(self.tags, access='private')))
        self.assertFalse(qualify(dict(self.tags, operator='')))
        self.assertFalse(qualify(dict(self.tags, toll='no')))
        self.assertFalse(qualify({'operator': 'SAPN'}))

    def test_sequence_ownership_and_delivery(self):
        self.nodes += [(0., 0., 'toll_gantry', self.tags, '11')]
        ordered = sorted(self.layout(), key=lambda a: a.centre[0])
        self.assertEqual([s.profile.mode for s in ordered], ['c65a', 'video', 'c65b'])
        self.assertTrue(all(s.roadside and s.centre[1] < -8. and s.travel[0] > .99 for s in ordered))
        self.assertEqual(self.layout((0., -70., 500., 70.)) + self.layout((-500., -70., 0., 70.)),
                         [ordered[2], ordered[0], ordered[1]])
        with (patch('frtollsites._references', return_value=[]),
              patch('frtollsource.gantries', return_value=self.nodes), patch('frtollsource.nodes', return_value=[]),
              patch('euguardrails.country_at', return_value='FR')):
            p, t, uv, materials, tm = highwaysigns._toll_mesh(None, FRAME, self.area, flat, self.context,
                                                             (), False, (0., 0., 0.), lambda: ())
        self.assertEqual(len(p), len(uv))
        self.assertEqual(len(t), len(tm))
        self.assertTrue(np.isfinite(p).all())
        self.assertLess(np.max(tm), len(materials))
        self.assertGreater(len(t), 500)
        self.tags.update(operator='aliae', **{'highway:ref': 'A79'})
        signs = self.layout()
        self.assertEqual([s.profile.mode for s in signs], ['c65a', 'c65b'])
        self.assertTrue(all(s.profile.legend == 'paiement.aliae.com' for s in signs))
        self.tags['operator'] = 'SAPN'
        self.assertEqual(self.layout(), [])

    def test_exit_only_and_no_booth_or_entry_reminder(self):
        link = self.road._replace(link=True)
        self.roads.append(('exit', link, np.array([[650., 0., 0.], [850., -90., 0.]]), 12.))
        self.roads.append(('through', self.road, np.array([[650., 0., 0.], [980., 0., 0.]]), 12.))
        self.nodes[:] = [(750., -45., 'toll_gantry', self.tags, '12')]
        area = (600., -140., 900., 70.)
        sign, = self.layout(area)
        self.assertEqual(sign.profile.mode, 'c65c')
        self.assertGreater(sign.centre[0], 750.)
        self.roads[1] = ('entry', link._replace(dir=-1), self.roads[1][2], 12.)
        self.assertFalse(self.layout(area))
        self.nodes[:] = [(0., 0., 'toll_booth', self.tags, '13')]
        self.assertFalse(self.layout())

    def test_all_reader_heads_clear_both_faces_at_rotated_banked_span(self):
        centre = np.array((149., -52., 12.))
        for message in ('', 'PAIEMENT SOUS 72 H'):
            for count in (1, 3):
                lanes = tuple(frtolls.Lane(direction * (i * 3.6 + 2.8), 3.6, direction)
                              for i in range(count) for direction in (1, -1))
                span = count * 3.6 + 2.
                feet = (frtolls.Foot(-span, 0., 11.4), frtolls.Foot(span, 0., 11.95))
                mesh = signmesh.Mesh()
                self.assertTrue(frtolls.draw_free_flow(mesh, centre, (.6, .8), lanes, feet, message))
                p = (np.asarray(mesh.p) - centre) @ np.array([[.8, .6, 0.], [-.6, .8, 0.], [0., 0., 1.]])
                faces = np.asarray(mesh.t)
                materials = np.asarray(mesh.tm)
                def points(mat):
                    return p[faces[materials == mat]].reshape(-1, 3)
                plate = points(signmesh.BLUE)
                heads = points(mesh.materials.index(frtolls.TOLL_MATERIALS['roof']))
                heads = heads[np.abs(heads[:, 0]) < span - .5]
                lens = points(mesh.materials.index(frtolls.TOLL_MATERIALS['glass']))
                self.assertAlmostEqual(plate[:, 2].min() - heads[:, 2].max(), frtolls.READER_GAP_M)
                self.assertGreaterEqual(heads[:, 2].min(), 5.94 - 1e-6)
                self.assertGreaterEqual(lens[:, 2].min(), heads[:, 2].min())
                for lane in lanes:
                    local = lens[np.abs(lens[:, 0] - lane.x) < .2]
                    self.assertTrue(len(local))
                    self.assertTrue(np.all(local[:, 1] * lane.direction < -.38))

    def test_registers_cover_whole_print_plane(self):
        for mode in frtolls.FLOW_WIDTHS:
            mesh = signmesh.Mesh()
            profile = frtolls.ApproachProfile(mode, legend='sanef.com')
            width = frtolls.profile_width(profile)
            frtolls.draw_advance(mesh, (0., 0., 0.), (0., 1.), (), width=width, name='PÉAGE',
                                 supports=[frtolls.Foot(0., 0., 0.)], roadside=True, profile=profile)
            xyz = np.asarray(mesh.p)
            triangles = xyz[np.asarray(mesh.t)]
            face = triangles[np.isclose(triangles[:, :, 1], frtolls.PLATE_FACE).all(axis=1)]
            area = -.5 * np.cross(face[:, 1] - face[:, 0], face[:, 2] - face[:, 0])[:, 1]
            self.assertGreaterEqual(area.min(), 0.)
            # Allow for the four rounded corners, but no gaps between registers.
            self.assertAlmostEqual(area.sum(), width * (xyz[:, 2].max() - frtolls.ROADSIDE_CLEARANCE_M),
                                   delta=.002)

    def test_diverging_ramp_pair_needs_one_mapped_span_and_two_clear_feet(self):
        # Each tangent separately would exceed the limit against its peer,
        # while both pass the same check against the surveyed beam's bisector.
        roads, anchors = [], []
        for side in (-1, 1):
            ribbon = np.array([[-40., side * .2, 0.], [0., side * 6.6, 0.], [40., side * 13., 0.]])
            road = self.road._replace(link=True, dir=side, lanes=1, width=8., drive_width=7.)
            roads.append((str(side), road, ribbon, 8.))
            anchors.append((0., side * 6.6, 'toll_gantry', dict(self.tags, gantry='joint'), str(side)))
        beam, = frtollsites.free_flow_plans(FRAME, self.area, flat, roads, anchors)
        self.assertEqual(beam.id, 'gantry:joint')
        self.assertAlmostEqual(abs(beam.travel[0]), 1.)
        self.assertEqual({l.direction for l in beam.lanes}, {-1, 1})
        self.assertTrue(all(abs(f.x) > 10.6 for f in beam.supports))
        self.assertFalse(frtollsites.free_flow_plans(FRAME, self.area, lambda la, lo: 1e5 * la,
                                                     roads, anchors))
