"""The French motorway extras use mapped roads and share the guide tile renderer."""
import json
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
import frsignlamps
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
        message = frroaddecor._message(dict(id=0, message=['Gardez vos', 'distances']))
        self.assertEqual(message, ('GARDEZ VOS', 'DISTANCES'))
        self.assertEqual(frroaddecor._message(dict(id=0)), ())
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
        mesh = signmesh.Mesh()
        frroaddecor._display(mesh, 6.21, (), offset=6.5)
        brackets = np.asarray(mesh.p)[np.asarray(mesh.t)[np.asarray(mesh.tm) == signmesh.METAL]]
        self.assertAlmostEqual(brackets[:, :, 0].min(), 4.69)
        self.assertAlmostEqual(brackets[:, :, 0].max(), 8.31)

    def test_millau_wind_warning_uses_the_right_verge_and_one_tiled_face(self):
        site = next(row for rows in frroaddecor.index().values() for row in rows if row['id'] == -5300075441045)
        self.assertEqual(site['message'], ['VENT FORT', 'SOYEZ PRUDENTS'])
        south = signroads.Spec(10.737, 'motorway', True, 1)
        north = south._replace(dir=-1)
        paved = signroads.Pavements([
            (f"osm:w{site['way']}:0", south, np.array([[-150., 0., 0.], [150., 0., 0.]]), south.width),
            ('osm:w99:0', north, np.array([[-150., 11.32, 0.], [150., 11.32, 0.]]), north.width)])
        context = SimpleNamespace(pavements=lambda *_: paved)
        plan = frroaddecor.plan(FRAME, dict(site, point=ll(0., 0.), travel=[1., 0.]),
                                context, (-128., -128., 128., 128.), flat)
        self.assertTrue(plan['cantilever'])
        foot, = plan['poles']
        self.assertGreater(foot, south.width/2.)
        self.assertGreater(plan['span'][0], -south.width/2.)
        self.assertGreaterEqual(plan['bottom'] - plan['centre'][2], 6.)
        self.assertFalse(plan['lane_speeds'])
        mesh = signmesh.Mesh()
        frroaddecor.draw(mesh, plan)
        triangles = np.asarray(mesh.p)[np.asarray(mesh.t)]
        materials = np.asarray(mesh.tm)
        red = triangles[materials == mesh.materials.index(frroaddecor.LED_RED)]
        amber = triangles[materials == mesh.materials.index(frroaddecor.LED_AMBER)]
        self.assertGreater(len(red), 100)
        self.assertGreater(len(amber), 100)
        self.assertLess(red[..., 1].min(), red[..., 1].max())
        self.assertGreater(red[..., 1].min(), amber[..., 1].max())  # local right maps to world -Y
        self.assertTrue(np.allclose(np.r_[red[..., 0].flatten(), amber[..., 0].flatten()], -.653, atol=.01))

    def test_every_catalogued_message_board_is_lit_and_fixed(self):
        for rows in frroaddecor.index().values():
            for row in rows:
                message = frroaddecor._message(row)
                if row.get('display'):
                    self.assertTrue(message, row['id'])
                    self.assertTrue(frroaddecor._pixels(message, 5.29, 1.29, 0.), row['id'])
                    self.assertEqual(message, frroaddecor._message(dict(row, point=[8., 45.])))
                elif not row.get('message'):
                    self.assertFalse(message, row['id'])

    def test_fallback_messages_fit_inside_the_cabinet(self):
        for message in (*frroaddecor.SAFETY_MESSAGES, *frroaddecor.TUNNEL_MESSAGES, *frroaddecor.BRIDGE_MESSAGES):
            with self.subTest(message=message):
                self.assertTrue(all(len(line) <= 18 for line in message))
                pixels = np.asarray(frroaddecor._pixels(message, 5.29, 1.29, 0.))
                self.assertTrue(len(pixels))
                self.assertLessEqual(np.abs(pixels[:, :2]).max(), 5.29 / 2)
                self.assertLessEqual(np.abs(pixels[:, 2:]).max(), 1.29 / 2)

    def test_three_line_safety_message_draws_the_last_line(self):
        first = frroaddecor._pixels(('LES VIES DE NOS', 'AGENTS SONT'), 5.29, 1.29, 0.)
        all_lines = frroaddecor._pixels(('LES VIES DE NOS', 'AGENTS SONT', 'ENTRE VOS MAINS'), 5.29, 1.29, 0.)
        self.assertGreater(len(all_lines), len(first))
        self.assertLess(min(p[2] for p in all_lines), min(p[2] for p in first))

    def test_roadside_display_uses_its_mapped_shoulder_and_needs_full_panel_clearance(self):
        road = signroads.Spec(14., 'motorway', True, 1, drive_width=8., lanes=2)
        line = np.array([[-200., 0., 0.], [200., 0., 0.]])
        pavement = signroads.Pavements([('osm:w42:0', road, line, road.width)])
        context = SimpleNamespace(pavements=lambda *_: pavement)
        row = dict(id=24, point=ll(0., -12.5), way=42, travel=[1., 0.], display=True)
        box = (-128., -128., 128., 128.)
        board = frroaddecor.plan(FRAME, row, context, box, flat)
        self.assertTrue(board['roadside'])
        self.assertAlmostEqual(board['centre'][1], -12.5, places=2)
        self.assertEqual(board['lane_control'], 0)
        self.assertIn(board['message'], frroaddecor.SAFETY_MESSAGES)
        pavement.append(('osm:w43:0', signroads.Spec(9., 'service', False, 0), line - [0., 13., 0.], 9.))
        self.assertIsNone(frroaddecor.plan(FRAME, dict(row, support='roadside'), context, box, flat))

    def test_inferred_display_does_not_add_speed_heads_to_an_unrelated_gantry(self):
        road = signroads.Spec(14., 'motorway', True, 1, drive_width=8., lanes=2)
        line = np.array([[-200., 0., 0.], [200., 0., 0.]])
        context = SimpleNamespace(pavements=lambda *_: signroads.Pavements([('osm:w42:0', road, line, road.width)]))
        row = dict(id=24, point=ll(0., 0.), way=42, travel=[1., 0.], display=True, support='gantry', inferred=True)
        plan = frroaddecor.plan(FRAME, row, context, (-128., -128., 128., 128.), flat)
        self.assertTrue(plan['display'])
        self.assertEqual(plan['lane_positions'], ())
        self.assertEqual(plan['lane_control'], 0)
        self.assertIn(plan['message'], frroaddecor.SAFETY_MESSAGES)

    def test_mapped_display_only_takes_precedence_over_inferred_messages(self):
        mapped = dict(id=1, point=ll(-80., 0.), way=42, travel=[1., 0.], support='roadside', display=True)
        gantry = dict(mapped, id=2, point=ll(0., 0.), inferred=True, support='auto', lane_control=2)
        [board, lanes] = frroaddecor._preferred_rows(FRAME, [gantry, mapped])
        self.assertIs(board, mapped)
        self.assertFalse(lanes['display'])
        self.assertEqual(lanes['lane_control'], 2)

    def test_official_display_record_enriches_an_existing_mapped_anchor(self):
        source = next(row for row in json.loads(frroaddecor.DATA.read_text())['gantries']
                      if row['id'] == -640063101)
        official = dict(id=source['id'], point=[5., 46.], way=12345, travel=[0., 1.],
                        support='roadside', display=True, message=[], source='official inventory')
        frroaddecor.index.cache_clear()
        self.addCleanup(frroaddecor.index.cache_clear)
        with mock.patch.object(frroaddecor, '_vms_catalogue', return_value=((official,), 'test-vms')):
            rows = [row for region in frroaddecor.index().values() for row in region if row['id'] == source['id']]
        [board] = rows
        self.assertEqual(board['point'], source['point'])
        self.assertEqual(board['travel'], source['travel'])
        self.assertEqual(board['message'], source['message'])
        self.assertEqual(board['source'], 'official inventory')
        self.assertIn(12345, board['ways'])

    def test_straight_gantry_has_two_lit_speed_heads_and_a_lit_message_board(self):
        spec = signroads.Spec(14., 'motorway', True, 1, drive_width=8., lanes=2, drive_offset=1.25)
        line = np.array([[0., -200., 0.], [0., 200., 0.]])
        context = SimpleNamespace(pavements=lambda *_: signroads.Pavements([('osm:w42:0', spec, line, 14.)]))
        row = dict(id=63, point=ll(0., 0.), way=42, travel=[0., 1.], support='box', lane_control=2,
                   display=True, display_side='right')
        gantry = frroaddecor.plan(FRAME, row, context, (-128., -128., 128., 128.), flat)
        self.assertEqual(gantry['lane_positions'], (-3.25, .75))
        self.assertEqual(gantry['lane_speeds'], (130, 130))
        self.assertIn(gantry['message'], frroaddecor.SAFETY_MESSAGES)
        self.assertGreater(gantry['poles'][1], gantry['display_x']+frroaddecor.DISPLAY_WIDTH_M/2)
        self.assertLess(gantry['poles'][0], -7.)
        mesh = signmesh.Mesh()
        with mock.patch.object(frroaddecor, 'draw_lane_controls', wraps=frroaddecor.draw_lane_controls) as controls:
            frroaddecor.draw(mesh, gantry)
        self.assertEqual(controls.call_args.kwargs['positions'], gantry['lane_positions'])
        self.assertTrue(controls.call_args.kwargs['tall'])
        self.assertIsNotNone(controls.call_args.kwargs['lower'])
        self.assertIn(frroaddecor.LED_AMBER, mesh.materials)
        self.assertIn(frroaddecor.LED_RED, mesh.materials)

    def test_lane_gantry_uses_the_median_without_spanning_the_opposing_road(self):
        eastbound = signroads.Spec(16.25, 'motorway', True, 1)
        westbound = signroads.Spec(14., 'motorway', True, -1)
        line = np.array([[0., -200., 0.], [0., 200., 0.]])

        def context(separation):
            return SimpleNamespace(pavements=lambda *_: signroads.Pavements([
                ('osm:w42:0', eastbound, line, eastbound.width),
                ('osm:w43:0', westbound, line - [separation, 0., 0.], westbound.width),
            ]))

        row = dict(id=81, point=ll(0., 0.), way=42, travel=[0., 1.], support='box', lane_control=2)
        box = (-128., -128., 128., 128.)
        gantry = frroaddecor.plan(FRAME, row, context(17.44), box, flat)
        self.assertAlmostEqual(gantry['poles'][0], -9.78, places=2)
        self.assertAlmostEqual(gantry['poles'][1], 10.125, places=2)
        self.assertLess(gantry['poles'][1]-gantry['poles'][0], 20.)
        self.assertIsNone(frroaddecor.plan(FRAME, row, context(16.), box, flat))

    def test_inferred_gantry_yields_to_mapped_equipment_in_its_own_direction(self):
        mapped = dict(id=1, point=ll(-80., 0.), way=42, travel=[1., 0.], support='box')
        eastbound = dict(mapped, id=2, point=ll(10., 0.), inferred=True)
        westbound = dict(eastbound, id=3, point=ll(10., 15.), way=43, travel=[-1., 0.])
        duplicate = dict(westbound, id=4, point=ll(36., 15.))
        other_road = dict(eastbound, id=5, point=ll(15., -20.), way=44)
        rows = [eastbound, westbound, duplicate, other_road, mapped]
        self.assertEqual([1, 3, 5], [r['id'] for r in frroaddecor._preferred_rows(FRAME, rows)])
        self.assertEqual([1, 3, 5], [r['id'] for r in frroaddecor._preferred_rows(FRAME, rows[::-1])])

    def test_documented_wide_gantry_crosses_only_the_paired_carriageways(self):
        eastbound = signroads.Spec(14., 'motorway', True, 1, drive_width=8., lanes=2, kmh=130)
        westbound = eastbound._replace(dir=-1)
        lane = np.array([[0., -200., 0.], [0., 200., 0.]])
        pavement = signroads.Pavements([
            ('osm:w42:0', eastbound, lane, 14.),
            ('osm:w43:0', westbound, lane - [10.5, 0., 0.], 14.),
        ])
        context = SimpleNamespace(pavements=lambda *_: pavement)
        row = dict(id=82, point=ll(0., 0.), way=42, travel=[0., 1.], support='box', inferred=True,
                   lane_control=2, lane_speeds=[130, 130])
        box = (-128., -128., 128., 128.)
        self.assertIsNone(frroaddecor.plan(FRAME, row, context, box, flat))
        row['allow_wide_span'] = True
        gantry = frroaddecor.plan(FRAME, row, context, box, flat)
        self.assertTrue(gantry['fr_shared_span'])
        self.assertEqual(gantry['lane_positions'], (-2., 2.))
        self.assertEqual(gantry['lane_speeds'], (130, 130))
        self.assertLess(gantry['poles'][0], -18.)
        self.assertGreater(gantry['poles'][1], 7.)
        pavement.append(('osm:w44:0', signroads.Spec(4., 'service', False, 0), lane - [19., 0., 0.], 4.))
        self.assertIsNone(frroaddecor.plan(FRAME, row, context, box, flat))

    def test_inferred_gantry_prefers_rendered_lane_count_and_uses_france_default(self):
        road = signroads.Spec(14., 'motorway', True, 1, drive_width=8., lanes=2)
        line = np.array([[0., -160., 0.], [0., 160., 0.]])
        context = SimpleNamespace(pavements=lambda *_: signroads.Pavements([('osm:w42:0', road, line, 14.)]))
        row = dict(id=84, point=ll(0., 0.), way=42, travel=[0., 1.], support='auto', inferred=True,
                   lane_control=3, lane_speeds=[110, 110, 110])
        plan = frroaddecor.plan(FRAME, row, context, (-128., -128., 128., 128.), flat)
        self.assertEqual(plan['support'], 'box')
        self.assertEqual(plan['lane_positions'], (-2., 2.))
        self.assertEqual(plan['lane_speeds'], (130, 130))
        mesh = signmesh.Mesh()
        frroaddecor.draw(mesh, plan)
        self.assertIn(frroaddecor.LED_AMBER, mesh.materials)
        self.assertIn(frroaddecor.LED_RED, mesh.materials)
        short = signroads.Pavements([('osm:w42:0', road, line*.05, 14.)])
        context.pavements = lambda *_: short
        self.assertIsNone(frroaddecor.plan(FRAME, row, context, (-128., -128., 128., 128.), flat))

    def test_inferred_gantry_displays_the_rendered_limit_when_source_disagrees(self):
        road = signroads.Spec(14., 'motorway', True, 1, drive_width=8., lanes=2, kmh=90)
        line = np.array([[0., -160., 0.], [0., 160., 0.]])
        context = SimpleNamespace(pavements=lambda *_: signroads.Pavements([('osm:w42:0', road, line, 14.)]))
        row = dict(id=85, point=ll(0., 0.), way=42, travel=[0., 1.], support='auto', inferred=True,
                   lane_control=2, lane_speeds=[110, 110])
        box = (-128., -128., 128., 128.)
        self.assertEqual(frroaddecor.plan(FRAME, row, context, box, flat)['lane_speeds'], (90, 90))
        road = road._replace(kmh=110)
        self.assertEqual(frroaddecor.plan(FRAME, row, context, box, flat)['lane_speeds'], (110, 110))

    def test_clearance_box_can_span_overlapping_lane_sections_of_the_same_road(self):
        narrow = signroads.Spec(14., 'motorway', True, 1, drive_width=8.2, lanes=2)
        original = narrow._replace(width=16.25)
        line = np.array([[0., -200., 0.], [0., 200., 0.]])
        context = SimpleNamespace(pavements=lambda *_: signroads.Pavements([
            ('osm:w42:0~lanes1-2', narrow, line, narrow.width),
            ('osm:w42:0', original, line+.09, original.width),
        ]))
        row = dict(id=84, point=ll(0., 0.), way=42, travel=[0., 1.], support='box', clearance_m=4.4)
        gantry = frroaddecor.plan(FRAME, row, context, (-128., -128., 128., 128.), flat)
        self.assertEqual(gantry['clearance_m'], 4.4)
        self.assertEqual(gantry['lane_positions'], (-2.05, 2.05))
        self.assertLess(gantry['poles'][0], -8.7)
        self.assertGreater(gantry['poles'][1], 8.8)

    def test_bridge_speed_hoop_places_each_ring_on_the_painted_lane(self):
        spec = signroads.Spec(14., 'motorway', True, 1, drive_width=8., lanes=2, paint_offset=0., deck=True)
        line = np.array([[0., -140., 70.], [0., 140., 72.]])
        fid = 'osm:w42:deck'
        chunk = exitsigns.deck_chunk(line, 14.)
        chunk.update(sign_road=(fid, spec, line, 14.), bridge_id=fid, widths=None)
        context = SimpleNamespace(pavements=lambda *_: ())
        row = dict(id=89, point=ll(0., 0.), way=42, travel=[0., 1.], support='hoop', lane_control=2,
                   lane_speeds=[110, 110])
        gantry = frroaddecor.plan(FRAME, row, context, (-128., -128., 128., 128.), flat, [chunk])
        self.assertTrue(gantry['fr_deck'])
        self.assertEqual(gantry['bases'], [71., 71.])
        self.assertEqual(gantry['lane_positions'], (-2., 2.))
        mesh = signmesh.Mesh()
        frroaddecor.draw(mesh, gantry)
        triangles = np.asarray(mesh.p)[np.asarray(mesh.t)]
        ring = triangles[np.asarray(mesh.tm) == mesh.materials.index(frroaddecor.LED_RED)]
        digits = triangles[np.asarray(mesh.tm) == mesh.materials.index(frroaddecor.LED_AMBER)]
        for centre in (-2., 2.):
            local = ring[np.abs(ring[:, :, 0].mean(axis=1)-centre) < .6]
            self.assertEqual(len(local), 120)
            self.assertAlmostEqual((local[:, :, 0].min()+local[:, :, 0].max())/2, centre)
            self.assertGreater((np.abs(digits[:, :, 0].mean(axis=1)-centre) < .6).sum(), 50)
        self.assertGreater(digits[:, :, 2].min(), 77.)

        one_known = frroaddecor.plan(FRAME, dict(row, lane_speeds=[110, None]), context,
                                     (-128., -128., 128., 128.), flat, [chunk])
        self.assertEqual(one_known['lane_speeds'], (110, 130))
        mesh = signmesh.Mesh()
        frroaddecor.draw(mesh, one_known)
        light = np.asarray(mesh.p)[np.asarray(mesh.t)[np.asarray(mesh.tm) == mesh.materials.index(frroaddecor.LED_RED)]]
        self.assertEqual(np.count_nonzero((light[:, :, 0] < 0.).all(axis=1)), 120)
        self.assertEqual(np.count_nonzero((light[:, :, 0] > 0.).all(axis=1)), 120)

    def test_mapped_and_inferred_displays_yield_to_the_deck_lamp_across_tile_seams(self):
        fid = 'osm:w42:deck'
        spec = signroads.Spec(14., 'motorway', True, 1, drive_width=8., lanes=2, deck=True)
        line = np.array([[0., -150., 71.], [0., 150., 71.]])
        chunk = exitsigns.deck_chunk(line, 14.)
        chunk.update(sign_road=(fid, spec, line, 14.), bridge_id=fid, widths=None)
        context = SimpleNamespace(pavements=lambda *_: ())
        row = dict(id=91, point=ll(0., 0.), way=42, travel=[0., 1.], support='roadside', display=True)
        lamp = ['streetlight', 7.17, 0., 71., 0., 1., 9., 0.]
        lights = frsignlamps.Clearance([lamp])
        below = frsignlamps.Clearance([[*lamp[:3], 50., *lamp[4:]]])
        box = (-128., -128., 128., 128.)
        for inferred in (False, True):
            with self.subTest(inferred=inferred):
                source = dict(row, inferred=inferred)
                original = frroaddecor.plan(FRAME, source, context, box, flat, [chunk], lights=below)
                self.assertAlmostEqual(original['centre'][1], 0., places=2)
                self.assertFalse(lights.clear(original, frroaddecor.DISPLAY_WIDTH_M))
                with mock.patch.object(euguardrails, 'country_at', return_value='FR'), mock.patch.object(
                        frroaddecor, 'draw', wraps=frroaddecor.draw) as draw:
                    for tile in ((-128., -128., 128., 0.), (-128., 0., 128., 128.)):
                        frroaddecor.build(FRAME, context, tile, flat, [chunk], False, [], (0., 0., 0.), [source],
                                          lights=lights)
                draw.assert_called_once()
                relocated = draw.call_args.args[1]
                self.assertLess(relocated['centre'][1], -10.)
                self.assertTrue(relocated['fr_deck'])
                self.assertTrue(lights.clear(relocated, frroaddecor.DISPLAY_WIDTH_M))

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
