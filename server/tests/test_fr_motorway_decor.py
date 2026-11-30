"""The French motorway extras use mapped roads and share the guide tile renderer."""
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

import euguardrails
import exitsigns
import frhighway_refs
import frhighwaysigns
import frroaddecor
import frservices
import geodesy
import mapcells
import mapgeom
import roads
import signmesh
import signroads
from test_roads import rules
from test_sign_layout import FRAME, flat, fixture, ll


class FrenchMotorwayDecorTest(unittest.TestCase):
    def test_service_is_a_separate_blue_strip_and_town_stays_local(self):
        label = {'ref': '15', 'names': ['Cellieu', 'Aire-sur-la-Lys', 'Aire Pays du Gier'], 'routes': []}
        plan = frhighwaysigns.compose(label, exit=True)
        header, town, service = plan['panels']
        self.assertEqual(header['ref'], '15')
        self.assertEqual(town['colour'], 'white')
        self.assertIn('AIRE-SUR-LA-LYS', town['names'])
        self.assertEqual(service['colour'], 'blue')
        self.assertEqual(service['names'], ['Aire Pays du Gier'])

    def test_reviewed_a47_confirmation_uses_photographed_values(self):
        reference = next(r for r in frhighway_refs.addon_catalogue()['through']
                         if r.get('name') == 'a47-photo-distance-eastbound')
        plan = frhighwaysigns.compose(reference['source']['label'], roadside=True, confirmation=True)
        self.assertEqual(plan['route_rows'], [['A47', 'E70']])
        plate, = plan['panels']
        self.assertEqual(list(zip(plate['names'], plate['distances'])),
                         [('GIVORS', '14'), ('LYON', '35'), ('VALENCE', '93')])

    def test_service_advance_owns_one_tile_and_ignores_unmapped_amenity(self):
        objects, _, context = fixture()
        obj = objects[0]
        obj['exit']['label'] = dict(ref='15', names=['Aire de Test'], routes=[], fr_service_icons=['food', 'unknown'])
        by_tile = [(-1200., -150., -725., 150.), (-725., -150., 0., 150.)]
        with mock.patch.object(euguardrails, 'country_at', return_value='FR'), mock.patch.object(
                frservices, 'draw', wraps=frservices.draw) as draw:
            for box in by_tile:
                frservices.build(FRAME, [obj], context, box, flat, (), False, [], (0., 0., 0.))
        signs = [call.args[1] for call in draw.call_args_list]
        self.assertEqual([sign['distance'] for sign in signs], ['1000 m', '750 m', '500 m', '250 m'])
        self.assertTrue(all(sign['icons'] == ('food', 'coffee', 'fuel') for sign in signs))

    def test_traffic_equipment_uses_only_matching_road_and_avoids_guide(self):
        road = signroads.Spec(14., 'motorway', True, 1)
        paved = signroads.Pavements([('osm:w42:0', road,
                                     np.array([[-150., 0., 0.], [150., 0., 0.]]), 14.)])
        context = SimpleNamespace(pavements=lambda *_: paved)
        box = (-128., -128., 128., 128.)
        row = dict(id=1, point=ll(0., 0.), way=42, travel=[1., 0.], display=True, heads=3)
        gantry = frroaddecor.plan(FRAME, row, context, box, flat)
        self.assertGreaterEqual(gantry['bottom']-gantry['centre'][2], 6.)
        self.assertIsNone(frroaddecor.plan(FRAME, dict(row, way=43), context, box, flat))
        self.assertIsNone(frroaddecor.plan(FRAME, dict(row, travel=[-1., 0.]), context, box, flat))
        deck = {'deck': True, 'n': np.array([[-10., 0., 8.], [10., 0., 8.]]), 'w': 14.}
        relocated = frroaddecor.plan(FRAME, row, context, box, flat, [deck])
        self.assertLess(relocated['centre'][0], -10.)
        self.assertIsNone(frroaddecor.plan(FRAME, dict(row, display=False), context, box, flat, [deck]))
        mesh = signmesh.Mesh()
        frroaddecor.draw(mesh, gantry)
        self.assertTrue(np.isfinite(mesh.p).all())
        self.assertIn(signmesh.BLACK, mesh.tm)
        self.assertTrue(frroaddecor.competes(gantry, dict(gantry, centre=[15., 0., 0.])))
        self.assertFalse(frroaddecor.competes(gantry, dict(gantry, centre=[50., 0., 0.])))

    def test_display_relocation_uses_one_bridge_context_across_tile_edges(self):
        east = mapcells.cell_of(45., 4.7)
        border = east.bounds()[0]
        border_frame = geodesy.EnuFrame(45., border)
        lat, lon, _ = border_frame.enu_to_geodetic(326., 0., 0.)
        frame = geodesy.EnuFrame(float(lat), float(lon))
        west = mapcells.cell_of(45., border - .001)

        def local_ll(points):
            x, y = np.asarray(points).T
            la, lo, _ = frame.enu_to_geodetic(x, y, 0.)
            return np.column_stack((lo, la))

        def features(deck):
            lines = [((-500., 0.), (500., 0.)), ((deck, -50.), (deck, 50.))]
            f = mapgeom.build('roads', np.array(['mwy42', f'bridge-{deck}']),
                              [(mapgeom.LINE, [[local_ll(line)]]) for line in lines])
            f.attrs.update({'class': np.array(['motorway', 'tertiary']), 'subtype': np.array(['road', 'road']),
                            'src_record': np.array(['w42@1', 'w99@1'])})
            f.rules['flags'] = rules([(1, 'is_bridge')])
            f.rules['oneway'] = rules([(0, 1.)], 'float')
            return f

        context = signroads.Context({west: features(-329.), east: features(-155.)}.get)
        row = dict(id=22, point=local_ll([(-41., 0.)])[0], way=42, travel=[1., 0.], display=True)
        boxes = [(-256., -128., 0., 128.), (0., -128., 256., 128.)]
        meshes = []
        with mock.patch.object(euguardrails, 'country_at', return_value='FR'), mock.patch.object(
                frroaddecor, 'draw', wraps=frroaddecor.draw) as draw:
            for box in boxes:
                x0, y0, x1, y1 = box
                local = context.around(local_ll([(x0, y0), (x1, y1)]))
                decks = []
                for i, spec in enumerate(roads.bridge_specs(local)):
                    if spec is None:
                        continue
                    for ring in roads.bridge_parts(local, i):
                        points = np.column_stack(frame.geodetic_to_enu(ring[:, 1], ring[:, 0], 0.))
                        decks.append(dict(deck=True, n=points, w=spec.width))
                meshes.append(frroaddecor.build(frame, context, box, flat, decks, False, [], (0., 0., 0.), [row]))
        self.assertIsNone(meshes[0])
        self.assertIsNotNone(meshes[1])
        self.assertEqual(draw.call_count, 1)
        self.assertAlmostEqual(draw.call_args.args[1]['centre'][0], 1., places=2)

    def test_display_tries_another_station_when_existing_guide_blocks_its_own(self):
        road = signroads.Spec(14., 'motorway', True, 1)
        paved = signroads.Pavements([('osm:w42:0', road,
                                     np.array([[-200., 0., 0.], [200., 0., 0.]]), 14.)])
        context = SimpleNamespace(pavements=lambda *_: paved)
        row = dict(id=22, point=ll(0., 0.), way=42, travel=[1., 0.], display=True)
        guide = dict(centre=[0., 0., 0.], travel=[1., 0.], poles=[-11., 11.])
        with mock.patch.object(euguardrails, 'country_at', return_value='FR'), mock.patch.object(
                frroaddecor, 'draw', wraps=frroaddecor.draw) as draw:
            for box in ((-128., -128., 0., 128.), (0., -128., 128., 128.)):
                frroaddecor.build(FRAME, context, box, flat, (), False, [guide], (0., 0., 0.), [row])
        draw.assert_called_once()
        planned = draw.call_args.args[1]
        self.assertAlmostEqual(planned['centre'][0], -54., places=2)
        self.assertFalse(frroaddecor.competes(planned, guide))

    def test_display_uses_one_grounded_foot_when_far_shoulder_has_no_clear_span(self):
        road = signroads.Spec(14., 'motorway', True, 1)
        opposite = signroads.Spec(60., 'motorway', True, -1)
        paved = signroads.Pavements([
            ('osm:w42:0', road, np.array([[-200., 0., 0.], [200., 0., 0.]]), 14.),
            ('osm:w93:0', opposite, np.array([[-200., 38., 0.], [200., 38., 0.]]), 60.)])
        context = SimpleNamespace(pavements=lambda *_: paved)
        row = dict(id=22, point=ll(0., 0.), way=42, travel=[1., 0.], display=True)
        gantry = frroaddecor.plan(FRAME, row, context, (-128., -128., 128., 128.), flat)
        self.assertTrue(gantry['cantilever'])
        self.assertEqual(len(gantry['poles']), 1)
        point = np.array([0., -gantry['poles'][0]])
        self.assertTrue(exitsigns._clear(point, .7, exitsigns._outlines(paved)))
        self.assertLessEqual(6., gantry['bottom']-gantry['centre'][2])
        mesh = signmesh.Mesh()
        frroaddecor.draw(mesh, gantry)
        self.assertIn(frroaddecor.LED_AMBER, mesh.materials)

    def test_display_recovers_missing_source_way_only_on_verified_continuation(self):
        road = signroads.Spec(14., 'motorway', True, 1)
        paved = signroads.Pavements([('osm:w43:0', road,
                                     np.array([[-200., 0., 0.], [-43., 0., 0.]]), 14.)])
        context = SimpleNamespace(pavements=lambda *_: paved)
        row = dict(id=22, point=ll(0., 0.), way=42, travel=[1., 0.], display=True)
        box = (-128., -128., 128., 128.)
        self.assertIsNone(frroaddecor.plan(FRAME, row, context, box, flat))
        plan = frroaddecor.plan(FRAME, dict(row, ways=[42, 43]), context, box, flat)
        self.assertAlmostEqual(plan['centre'][0], -54., places=2)

    def test_display_message_is_part_of_the_opaque_tiled_face(self):
        mesh = signmesh.Mesh()
        message = frroaddecor._message(dict(id=0))
        self.assertEqual(message, ('GARDEZ VOS', 'DISTANCES'))
        self.assertEqual(frroaddecor._message(dict(id=0, message=[])), ())
        frroaddecor._display(mesh, 6.21, message)
        triangles = np.asarray(mesh.p)[np.asarray(mesh.t)]
        front = triangles[np.all(np.isclose(triangles[:, :, 1], -.653), axis=1)]
        normals = np.cross(front[:, 1]-front[:, 0], front[:, 2]-front[:, 0])
        self.assertTrue((normals[:, 1] < 0.).all())
        self.assertAlmostEqual(-.5*normals[:, 1].sum(), 5.4*1.4)
        amber = mesh.materials.index(frroaddecor.LED_AMBER)
        lit = triangles[np.asarray(mesh.tm) == amber]
        self.assertGreater(len(lit), 100)
        self.assertTrue(np.allclose(lit[:, :, 1], -.653))

    def test_display_model_is_constant_while_supports_fit_each_road(self):
        row = dict(id=1, point=ll(0., 0.), way=42, travel=[0., 1.], display=True)
        box = (-128., -128., 128., 128.)
        cases = []
        spans = []
        for width in (8., 14., 27.):
            road = signroads.Spec(width, 'motorway', True, 1)
            paved = signroads.Pavements([('osm:w42:0', road,
                                         np.array([[0., -150., 0.], [0., 150., 0.]]), width)])
            context = SimpleNamespace(pavements=lambda *_: paved)
            gantry = frroaddecor.plan(FRAME, row, context, box, flat)
            self.assertEqual(gantry['panels'][0]['width'], 5.40)
            self.assertEqual(gantry['panels'][0]['height'], 1.40)
            self.assertEqual(gantry['heads'], 0)
            self.assertGreaterEqual(gantry['bottom']-gantry['centre'][2], 6.)
            left, right = gantry['poles']
            self.assertLess(left, -width/2)
            self.assertGreater(right, width/2)
            spans.append(right-left)
            mesh = signmesh.Mesh()
            frame_mesh = signmesh.Mesh()
            frroaddecor.draw(mesh, gantry)
            frroaddecor.draw(frame_mesh, dict(gantry, display=False))
            cases.append(np.asarray(mesh.p)[len(frame_mesh.p):])
        self.assertLess(spans[0], spans[1])
        self.assertLess(spans[1], spans[2])
        front = cases[0][np.isclose(cases[0][:, 1], -.653)]
        self.assertAlmostEqual(np.ptp(front[:, 0]), 5.40)
        self.assertAlmostEqual(np.ptp(front[:, 2]), 1.40)
        for case in cases[1:]:
            np.testing.assert_array_equal(case, cases[0])

    def test_camera_gantry_places_multiple_physical_heads_on_its_frame(self):
        road = signroads.Spec(14., 'motorway', True, 1)
        context = SimpleNamespace(pavements=lambda *_: signroads.Pavements([
            ('osm:w42:0', road, np.array([[-150., 0., 0.], [150., 0., 0.]]), 14.)]))
        box = (-128., -128., 128., 128.)
        for nodes, heads in ((1, 4), (2, 6)):
            row = dict(id=1, point=ll(0., 0.), way=42, travel=[1., 0.], display=False, heads=nodes)
            gantry = frroaddecor.plan(FRAME, row, context, box, flat)
            self.assertEqual(gantry['heads'], heads)
            mesh = signmesh.Mesh()
            frroaddecor.draw(mesh, gantry)
            self.assertEqual(mesh.tm.count(signmesh.BLACK), 12*heads)

    def test_bundled_equipment_has_both_mapped_kinds(self):
        records = [row for rows in frroaddecor.index().values() for row in rows]
        self.assertTrue(any(r.get('heads') and r.get('osm_nodes') for r in records))
        self.assertTrue(any(r.get('display') and r.get('osm_nodes') for r in records))
        self.assertEqual(len(records), len({r['id'] for r in records}))
