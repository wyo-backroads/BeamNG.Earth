"""French motorway faces: actual triangle winding, mounts and roadside roles."""
import copy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import exitsigns
import frhighway_refs as references
import frhighwaysigns as fr
import frmotorway_layout
import frroadmesh
import highwaysigns
import signmesh as sm
import signroads
import throughsigns
from test_sign_layout import FRAME, BOX, fixture, flat, ll


class CompositionTest(unittest.TestCase):
    def test_full_french_route_set_fits_each_motorway_direction_face(self):
        routes = ['A 16;E 05;D 940BIS', 'C 32;M 6202BIS;N 165;T 20', 'S 4']
        label = dict(names=['Calais'], routes=routes, distances=['22'])
        for options in ({}, {'exit': True, 'distance': '500 m'}, {'exit': True, 'roadside': True},
                        {'roadside': True, 'confirmation': True}):
            with self.subTest(options=options):
                plan = fr.compose(label, **options)
                self.assertEqual(plan['routes'], ['A16', 'E05', 'D940BIS', 'C32', 'M6202BIS', 'N165', 'T20'])
                self.assertEqual([code for panel in plan['panels'] for code in panel.get('itineraries', ())], ['S4'])
                mesh = sm.Mesh()
                fr.draw(mesh, plan)
                self.assertIn(fr.YELLOW_GLYPH, mesh.tm)
                self.assertLessEqual(np.abs(np.asarray(mesh.p)[:, 0]).max(), plan['width']/2+.001)
                if options.get('roadside'):
                    self.assertLessEqual(plan['width'], 7.2)

    def test_reviewed_destination_can_carry_coloured_route_badges_on_the_same_row(self):
        label = {'fr_blocks': [{'names': ['Lyon'], 'colour': 'blue',
                                'route_badge': ['A 6; E 15; D 31; C 32; M 6; N 7; T 20; S 4']}]}
        plan = fr.compose(label, roadside=True, confirmation=True)
        self.assertEqual(plan['panels'][0]['route_badges'], ['A6;E15;D31;C32;M6;N7;T20;S4'])
        mesh = sm.Mesh()
        fr.draw(mesh, plan)
        self.assertIn(fr.BLUE_INK, mesh.tm)
        self.assertIn(fr.YELLOW_GLYPH, mesh.tm)
        for colour in (sm.GREEN, sm.YELLOW, sm.WHITE, sm.CYAN_ROUTE, sm.RED):
            self.assertIn(sm.print_ink(colour), mesh.tm)
        self.assertLessEqual(np.abs(np.asarray(mesh.p)[:, 0]).max(), plan['width']/2+.001)

    def test_itinerary_extraction_reads_complete_tokens_and_keeps_routes_separate(self):
        label = dict(names=['Saint-Étienne', 'S 5', 'Centre S 6', 'S 4 PL', 'S 1234', 'S20A'],
                     fr_full_names=['Saint-Étienne', 'S 5', '[S 1]', 'S 3 - S 13 - S 10'],
                     routes=['N 7', 'D 57', 'E 15', 'S 5', 'S 6 S 10'])
        self.assertEqual(fr.itinerary_refs(label), ('S5', 'S6', 'S10', 'S1', 'S3', 'S13'))
        self.assertEqual(fr.refs(label), ['N7', 'D57', 'E15'])
        self.assertEqual(fr.refs(dict(routes=['E 05', 'D 57 bis', 'M35 Ter', 'A 6a', 'S 14'])),
                         ['E05', 'D57BIS', 'M35TER', 'A6A'])
        self.assertEqual(fr.itinerary_refs(dict(label, fr_itineraries=[])), ())
        self.assertEqual(fr.itinerary_refs(dict(label, fr_itineraries=['S 8'])), ('S8',))
        self.assertEqual(fr.itinerary_refs(dict(names=['Saint-Martin', 'Paris Nord 2', 'S 4 PL',
                                                        'S 20A', 'S 1234', 'S 4 - Hôtel'])), ())

    def test_mapped_itineraries_fit_exit_headers_and_keep_multi_route_chips_separate(self):
        single = fr.compose(dict(ref='4', names=['Saint-Maur', 'Joinville', 'S 2'], routes=['D 4']), exit=True)
        self.assertEqual(single['panels'][0]['itinerary'], 'S2')
        self.assertEqual(single['panels'][1]['names'], ['SAINT-MAUR', 'JOINVILLE'])
        self.assertEqual(single['routes'], ['D4'])
        compact = fr.compose(dict(ref='4', names=['S 2']), exit=True, distance='1000 m', roadside=True)
        self.assertEqual(compact['panels'][0]['itinerary'], '')
        self.assertEqual(compact['panels'][1]['itineraries'], ('S2',))

        label = dict(names=['A 9', 'Montpellier', 'Mauguio', 'Méditerranée', 'S 3 - S 13 - S 10'], routes=['M 66'])
        multi = fr.compose(label)
        self.assertEqual(multi['routes'], ['M66'])
        self.assertEqual([p['names'] for p in multi['panels'][:-1]],
                         [['A 9', 'MONTPELLIER', 'MAUGUIO'], ['MÉDITERRANÉE']])
        self.assertEqual([p['arrow_lanes'] for p in multi['panels'][:-1]], [0, 2])
        self.assertEqual(multi['panels'][-1]['itineraries'], ('S3', 'S13', 'S10'))
        mesh = sm.Mesh()
        with mock.patch.object(fr, 'itinerary_chip', wraps=fr.itinerary_chip) as draw:
            fr.draw(mesh, multi)
        self.assertEqual([call.args[1] for call in draw.call_args_list], ['S3', 'S13', 'S10'])
        self.assertIn(fr.YELLOW_GLYPH, mesh.tm)
        for left, right in zip(draw.call_args_list, draw.call_args_list[1:]):
            self.assertGreater(right.args[2]-right.args[4]/2, left.args[2]+left.args[4]/2)

    def test_itinerary_only_and_reviewed_faces_keep_their_own_layouts(self):
        standalone = fr.compose(dict(names=[], routes=['S 1', 'S 3']))
        self.assertEqual(standalone['route_rows'], [])
        plate, = standalone['panels']
        self.assertEqual(plate['itineraries'], ('S1', 'S3'))
        self.assertEqual(plate['colour'], 'yellow')
        self.assertEqual(fr.compose(dict(names=['S 2'], fr_itineraries=[])), None)
        reviewed = dict(ref='8', names=['Oyonnax'], fr_itinerary='S4', fr_itineraries=['S6'], fr_blocks=[
            dict(colour='white', names=['Oyonnax']), dict(colour='yellow', names=['S19 S23 S9'])])
        plan = fr.compose(reviewed, exit=True)
        self.assertEqual(plan['panels'][0]['itinerary'], 'S4')
        self.assertEqual(plan['panels'][-1]['names'], ['S19 S23 S9'])
        self.assertFalse(plan['panels'][-1].get('itineraries'))
        with mock.patch.object(fr, 'itinerary_chip', wraps=fr.itinerary_chip) as draw:
            fr.draw(sm.Mesh(), plan)
        self.assertEqual([call.args[1] for call in draw.call_args_list], ['S4'])

    def test_combined_mainline_requires_agreement_on_itineraries(self):
        def combined(*labels):
            panels = [p for label in labels for p in fr.planned_panels(label, None, 2, '', 1)]
            combined_sign = fr.finalize(dict(panels=panels, distance='', side=1))
            return combined_sign['panels'][0]['label'] if combined_sign else None

        first = dict(names=['Montauban', 'S 1'], routes=['A 20', 'S 8'], fr_itinerary='S3')
        stub = dict(names=[], routes=['A 20'], route_only=True, fr_expressway=True)
        second = dict(names=['Montauban', 'Lafrançaise', 'S 9'], routes=['A 20', 'S 8'])
        self.assertEqual(fr.itinerary_refs(combined(first, stub)), ('S3', 'S8', 'S1'))
        shared = combined(first, second)
        self.assertEqual(fr.itinerary_refs(shared), ('S8',))
        self.assertEqual(shared['names'], ['Montauban', 'Lafrançaise'])
        self.assertEqual(fr.refs(shared), ['A20'])
        self.assertEqual(fr.itinerary_refs(combined(first, dict(second, fr_itineraries=[]))), ())
        self.assertIsNone(combined(dict(routes=['S 1']), dict(routes=['S 2'])))

    def test_corsican_territorial_route_cartouches_use_cyan(self):
        materials = Path(__file__).resolve().parents[2] / 'mod/beamng_earth/levels/beamng_earth/art/shapes/beamngEarth/regional_signs/main.materials.json'
        self.assertEqual(fr.refs(dict(routes=['T 20', 'D3'])), ['T20', 'D3'])
        self.assertEqual(frroadmesh.route_colour('T 20'), sm.CYAN_ROUTE)
        self.assertIn(sm.MATERIALS[sm.CYAN_ROUTE], materials.read_text(encoding='utf-8'))
        mesh = sm.Mesh()
        frroadmesh.cartouche(mesh, 'T 20', 1.)
        self.assertIn(sm.CYAN_ROUTE, mesh.tm)

    def test_destination_symbols_are_conservative_and_follow_their_rows(self):
        label = dict(names=['Orly', 'Aéroport de Lyon', 'Port autonome', 'A 26',
                            'Car Ferry', 'Rue de l’Aéroport'], routes=['A4'])
        plan = fr.compose(label, lanes=2)
        self.assertEqual([p['names'] for p in plan['panels']],
                         [['ORLY', 'AÉROPORT DE LYON', 'PORT AUTONOME'], ['A 26', 'CAR FERRY', 'RUE DE L’AÉROPORT']])
        self.assertEqual([p['symbols'] for p in plan['panels']], [['', 'airport', ''], ['motorway', 'ferry', '']])
        self.assertEqual(plan['routes'], ['A4'])
        # Explicit symbols override text only when the source maps them one-to-one.
        mapped = {'names': ['Roissy', 'Aéroport de Lyon', 'Calais-Port'],
                  'destination:symbol': 'airport;none;ferry', 'routes': []}
        panel, = fr.compose(mapped)['panels']
        self.assertEqual(panel['symbols'], ['airport', '', 'ferry'])
        panel, = fr.compose(dict(mapped, **{'destination:symbol': 'airport;ferry'}))['panels']
        self.assertEqual(panel['symbols'], ['', 'airport', ''])

        inherited = dict(names=['Rouen', 'Calais-Port'], routes=['A26'],
                         fr_full_names=['Rouen', 'Calais-Port', 'Saint-Exupéry', 'Arras'],
                         symbols_by_name={'SAINT EXUPERY': 'airport', 'Calais-Port': 'ferry'})
        first, second = fr.compose(inherited)['panels']
        self.assertEqual(first['symbols'], ['', 'ferry', 'airport'])
        self.assertEqual(second['symbols'], [''])
        block = {'names': ['Saint-Exupéry', 'Calais Port'], 'colour': 'green', 'symbols': ['none', '']}
        panel, = fr.compose(dict(inherited, fr_blocks=[block]))['panels']
        self.assertEqual(panel['symbols'], ['', 'ferry'])

    def test_reviewed_calais_ferry_and_bordeaux_motorway_marks_stay_with_the_named_destinations(self):
        reviewed = {s['review']['id']: s['review'] for s in references.addon_catalogue()['exits']}
        calais = fr.compose(reviewed['a16-calais-port-east']['exit'], exit=True)
        bordeaux = fr.compose(reviewed['a630-bordeaux-east']['main'], lanes=3)
        label, = [p for p in calais['panels'] if 'CAR FERRY' in p['names']]
        self.assertEqual(label['names'], ['CALAIS-PORT', 'CAR FERRY'])
        self.assertEqual(label['symbols'], ['', 'ferry'])
        self.assertEqual(bordeaux['panels'][0]['route_badges'], ['A10', 'A89'])
        for plan, kinds in ((calais, ['ferry']), (bordeaux, ['motorway', 'motorway'])):
            mesh = sm.Mesh()
            with mock.patch.object(frroadmesh, 'pictogram', wraps=frroadmesh.pictogram) as symbols:
                fr.draw(mesh, plan)
            self.assertEqual([call.args[1] for call in symbols.call_args_list], kinds)
            self.assertTrue(np.isfinite(mesh.p).all())

    def test_flat_pictograms_retain_room_for_the_destination_legend(self):
        for name, kind in (('Aéroport de Nice', 'airport'), ('CAR FERRY', 'ferry'), ('A 26', 'motorway')):
            plan = fr.compose(dict(names=[name], routes=[], colour='green'), roadside=True)
            mesh = sm.Mesh()
            fr.draw(mesh, plan)
            triangles = np.asarray(mesh.p)[mesh.t]
            marks = triangles[(np.asarray(mesh.tm) == sm.print_ink(sm.WHITE if kind == 'motorway' else sm.BLACK)) &
                              np.all(np.isclose(triangles[:, :, 1], fr.INSET_LEGEND_Y), axis=1)]
            legends = triangles[np.asarray(mesh.tm) == sm.print_ink(sm.GLYPH_WHITE)]
            self.assertGreater(len(marks), 0)
            self.assertGreater(len(legends), 0)
            self.assertLess(marks[:, :, 0].max(), legends[:, :, 0].min()-.07)
            normals = np.cross(marks[:, 1]-marks[:, 0], marks[:, 2]-marks[:, 0])
            self.assertTrue(np.all(normals[:, 1] < 0.))

    def test_d31e_uses_its_departmental_route_in_the_unnumbered_exit_header(self):
        label = exitsigns.labels({'noref': 'yes'}, {
            'destination:ref': 'D 57', 'destination': 'Bruay-la-Buissière;Houdain',
        })
        decision = fr.compose(label, exit=True, roadside=True)
        header = decision['panels'][0]
        self.assertEqual(header['route_ref'], 'D57')
        self.assertTrue(header['exit_arrow'])
        self.assertEqual(decision['routes'], [])
        self.assertEqual([p['colour'] for p in decision['panels']], ['white', 'green', 'white'])

        advance = fr.compose(label, exit=True, roadside=True, distance='500 m')
        header = advance['panels'][0]
        self.assertEqual(header['distance'], '500 m')
        self.assertFalse(header['exit_arrow'])
        numbered = fr.compose(dict(label, ref='12'), exit=True, roadside=True)
        self.assertEqual(numbered['panels'][0]['ref'], '12')
        self.assertEqual(numbered['routes'], ['D57'])

    def test_reference_has_separate_registers_header_and_one_arrow_per_lane(self):
        r = references.catalogue()[0]
        main = fr.compose(r['main'], lanes=3)
        exit_plan = fr.compose(dict(ref='26', **r['exit']), True, lanes=3)
        self.assertEqual([b['colour'] for b in main['panels']], ['blue', 'blue'])
        self.assertEqual([b['arrow_lanes'] for b in main['panels']], [0, 3])
        self.assertEqual([b['colour'] for b in exit_plan['panels']],
                         ['white', 'green', 'white', 'white', 'yellow'])
        self.assertEqual(main['routes'], ['E15', 'E21', 'A6'])
        self.assertTrue(exit_plan['panels'][0]['header'])
        self.assertGreater(main['width']/main['height'], 1.8)
        for plan in (main, exit_plan):
            for a, b in zip(plan['panels'], plan['panels'][1:]):
                self.assertGreaterEqual(a['bottom'], b['top']+fr.GAP-1e-9)

    def test_front_facing_arrow_heads_and_correct_downward_exit_direction(self):
        for side in (0, 1, -1):
            mesh = sm.Mesh()
            fr.arrow(mesh, 0., 0., .8, side, 'white')
            p, t = np.asarray(mesh.p), np.asarray(mesh.t)
            normal = np.cross(p[t[:, 1]]-p[t[:, 0]], p[t[:, 2]]-p[t[:, 0]])
            self.assertTrue(np.all(normal[:, 1] < 0.), 'every arrow triangle must face the driver')
            tip = p[5]                     # triangle's point, after four shaft vertices
            shaft = p[:4].mean(0)
            self.assertLess(tip[2], shaft[2])
            if side:
                self.assertGreater(side*(tip[0]-shaft[0]), .1)
            else:
                self.assertAlmostEqual(tip[0], shaft[0])

    def test_short_blue_stack_is_connected_to_the_beam_of_a_taller_exit_stack(self):
        r = references.catalogue()[0]
        panels = fr.planned_panels(dict(names=['PARIS'], routes=['A6']), dict(ref='26', **r['exit']), 2, '', 1)
        sign = fr.finalize(dict(panels=panels, centre=[0, 0, 0], bottom=6.,
                                poles=[-9., 12.], bases=[0., 0.], distance='', side=1))
        beam, mounts = fr.mounts(sign)
        short = sign['panels'][0]
        self.assertGreater(beam, 6.+short['fr_plan']['body_height'])
        for p in sign['panels']:
            connected = [m for m in mounts if abs(m['x']-p['offset']) < p['width']/2]
            self.assertEqual(len(connected), 2)
            for m in connected:
                self.assertLess(m['bottom'], 6.+p['fr_plan']['body_height'])
                self.assertGreater(m['top'], beam)

    def test_merged_gantry_keeps_all_six_mapped_mainline_destinations(self):
        names = ['Dieppe', 'Rouen', 'Amiens', 'Abbeville', 'Fécamp', 'Yvetot']
        panels = []
        for group, symbols in ((names[:4], ['', 'airport', '', '']), (names[4:], ['ferry', ''])):
            label = throughsigns.label(dict(highway='motorway', ref='A29', destination=';'.join(group)))
            label['symbols'] = symbols
            panels.extend(fr.planned_panels(label, None, 2, '', 1))
        board, = fr.finalize({'panels': panels})['panels']
        self.assertEqual(board['label']['names'], names)
        self.assertEqual(board['label']['symbols_by_name'], {'Rouen': 'airport', 'Fécamp': 'ferry'})
        self.assertEqual([p['names'] for p in board['fr_plan']['panels']],
                         [[sm.clean(n) for n in names[:3]], [sm.clean(n) for n in names[3:]]])
        self.assertEqual([p['symbols'] for p in board['fr_plan']['panels']], [['', 'airport', ''], ['', 'ferry', '']])

    def test_exit_badge_outline_is_in_front_of_the_header_not_coplanar(self):
        mesh = sm.Mesh()
        fr.exit_badge(mesh, '26', 0., 1.)
        p = np.asarray(mesh.p)
        triangles = np.asarray(mesh.t)[np.asarray(mesh.tm) == sm.print_ink(sm.BLACK)]
        self.assertTrue(len(triangles))
        self.assertLess(p[triangles, 1].max(), -.028)

    def test_unknown_destinations_never_become_a_square_a6_filler_board(self):
        self.assertIsNone(fr.compose(dict(names=['A6'], routes=['A6'], route_only=True)))
        exit_plan = fr.compose(dict(ref='26', names=[]), True)
        self.assertIsNotNone(exit_plan)
        self.assertEqual(len(exit_plan['panels']), 1)
        self.assertTrue(exit_plan['panels'][0]['header'])

    def test_side_advance_and_distance_confirmation_have_no_lane_arrows(self):
        r = references.catalogue()[0]
        advance = fr.compose(dict(ref='26', **r['exit']), True, '900 m', roadside=True)
        header = advance['panels'][0]
        self.assertEqual(header['distance'], '900 m')
        self.assertFalse(header['exit_arrow'])
        confirmation = fr.compose(dict(names=['PARIS', 'BESANÇON', 'DIJON', 'BEAUNE'],
            routes=['E15', 'E21', 'A6'], distances=['340', '135', '70', '35']),
            roadside=True, confirmation=True)
        self.assertEqual(len(confirmation['panels'][0]['names']), 4)
        self.assertEqual(confirmation['panels'][0]['distances'], ['340', '135', '70', '35'])
        self.assertFalse(any(p.get('arrow_lanes') for p in confirmation['panels']))

    def test_cantilever_has_one_ground_column_and_still_spans_every_panel(self):
        r = references.catalogue()[1]
        s = fr.finalize(dict(centre=[0, 0, 0], bottom=6., poles=[-8., 10.], bases=[0., 0.],
            fr_support='cantilever', panels=fr.planned_panels(r['main'], dict(ref='18', **r['exit']), 2, '', 1)))
        structure = fr.support_plan(s)
        self.assertEqual(structure['posts'], [(10., 0.)])
        for panel in s['panels']:
            self.assertLess(structure['left'], panel['offset']-panel['width']/2)
            self.assertGreater(structure['right'], panel['offset']+panel['width']/2)


class PlacementTest(unittest.TestCase):
    def objects(self):
        objs, rows, context = fixture()
        objs = objs[1:]
        objs[0]['exit']['main_tags'] = dict(highway='motorway', ref='A4', lanes='3', destination='PARIS')
        return objs, rows, context

    def test_d31e_trunk_exit_is_rendered_as_a_roadside_decision(self):
        objs, rows, _ = self.objects()
        rows = [(fid, spec._replace(cls='trunk'), line, width) for fid, spec, line, width in rows]
        context = SimpleNamespace(pavements=lambda *a: rows)
        objs[0]['exit'].update(main_tags={'highway': 'trunk', 'ref': 'D 301'}, label=exitsigns.labels(
            {'noref': 'yes'}, {'destination:ref': 'D 57', 'destination': 'Bruay-la-Buissière;Houdain'}))
        sides, raised = highwaysigns.guide_layout(FRAME, objs, context, BOX, flat, mph=False, french=True)
        self.assertFalse(raised)
        decision, = [s for s in sides if s['kind'] == 'decision']
        plan = fr.compose(decision['label'], exit=True, roadside=True, side=decision['side'])
        self.assertEqual((decision['width'], decision['height']), (plan['width'], plan['height']))
        self.assertEqual(plan['panels'][0]['route_ref'], 'D57')
        self.assertTrue(exitsigns._clear(np.array(decision['centre'][:2]), decision['width']/2 + .5,
                                         exitsigns._outlines(rows)))
        mesh = fr.build([decision], [], (0, 0, 0))
        self.assertTrue(np.any(mesh[4] == sm.print_ink(sm.YELLOW)))
        self.assertTrue(np.any(mesh[4] == fr.GREEN))

    def test_divided_d_route_has_one_directional_shoulder_board_at_tile_boundary(self):
        coords = {1: ll(-100., 0.), 2: ll(100., 0.)}
        tags = {'highway': 'trunk', 'oneway': 'yes', 'ref': 'D 301', 'destination': 'Amiens;Houdain;Divion'}
        obj, = throughsigns.index_records([(100, [1, 2], tags)], coords)
        obj['through'] = obj.pop('ways')[0]
        obj['through'].pop('main_tags', None)  # Older shards have only the label and geometry.
        rows = [('osm:w100:0', signroads.Spec(10., 'trunk', True, 1),
                 np.array([[-500., 0., 0.], [500., 0., 0.]]), 10.),
                ('osm:w101:0', signroads.Spec(10., 'trunk', True, -1),
                 np.array([[-500., 16., 0.], [500., 16., 0.]]), 10.)]

        def layout(box, pavements, chunks=()):
            context = SimpleNamespace(pavements=lambda *a: pavements)
            return highwaysigns.guide_layout(FRAME, [obj, obj], context, box, flat, chunks,
                                             mph=False, french=True)

        box = (-256., -256., 256., 256.)
        sides, raised = layout(box, rows)
        self.assertFalse(raised)
        sign, = sides
        self.assertEqual(sign['post_offsets'], [0.])
        self.assertLess(sign['centre'][1], 0.)
        self.assertTrue(exitsigns._clear(np.array(sign['centre'][:2]), sign['width']/2 + .5,
                                         exitsigns._outlines(rows)))
        plan = fr.compose(sign['label'], roadside=True, confirmation=True)
        self.assertTrue(plan['directional'])
        self.assertEqual(plan['routes'], ['D301'])
        self.assertEqual([(panel['colour'], panel['names']) for panel in plan['panels']],
                         [('green', ['AMIENS']), ('white', ['HOUDAIN', 'DIVION'])])
        self.assertTrue(all(not p.get('arrow_lanes') and not p.get('distances') for p in plan['panels']))
        mesh = fr.build(sides, [], (0, 0, 0))
        self.assertTrue(np.any(mesh[4] == fr.GREEN))

        left, left_overheads = layout((-256., -256., 0., 256.), rows)
        right, right_overheads = layout((0., -256., 256., 256.), rows[::-1])
        self.assertEqual(left + right, sides)
        self.assertFalse(left_overheads or right_overheads)

        self.assertFalse(layout(box, rows[:1])[0], 'one trunk ribbon is not a divided road')
        deck = {'deck': True, 'n': [[-30., 0., 8.], [30., 0., 8.]], 'w': 20.}
        self.assertFalse(layout(box, rows, [deck])[0], 'skip a confirmation station on a deck')

    def test_renderer_envelopes_fit_between_the_supports_used_by_placement(self):
        objs, _, context = self.objects()
        _, overheads = highwaysigns.guide_layout(FRAME, objs, context, BOX, flat, mph=False, french=True)
        self.assertEqual(len(overheads), 1)
        for sign in overheads:
            for p in sign['panels']:
                self.assertEqual(p['width'], p['fr_plan']['width'])
                self.assertEqual(p['height'], p['fr_plan']['height'])
                self.assertLess(sign['poles'][0], p['offset']-p['width']/2)
                self.assertGreater(sign['poles'][1], p['offset']+p['width']/2)

    def test_unreviewed_motorway_uses_stacked_guide_panels_from_osm(self):
        _, rows, context = self.objects()
        through_names = ['La Ciotat', 'Toulon', 'Hyères', 'Le Luc', 'Fréjus', 'Saint-Raphaël']
        exit_names = ['Gémenos', 'Cuges-les-Pins', 'Roquevaire', 'Auriol', 'Cadolive', 'Peypin']
        main_tags = dict(highway='motorway', oneway='yes', lanes='3', ref='A50',
                         destination=';'.join(through_names))
        ramp_tags = dict(highway='motorway_link', destination=';'.join(exit_names))
        coordinates = {1: ll(-1900., 0.), 2: ll(0., 0.), 3: ll(100., -120.), 4: ll(200., -200.)}
        records = exitsigns.index_records([(100, [1, 2], main_tags)], [(202, [2, 3, 4], ramp_tags)],
                                          coordinates, {2: {'ref': '35'}})
        throughsigns.annotate_exits(records)
        obj, = records
        obj['exit'] = obj.pop('ways')[0]
        self.assertNotIn('fr_reference', obj['exit'])
        self.assertEqual(obj['exit']['label']['names'], exit_names[:3])

        _, raised = highwaysigns.guide_layout(FRAME, [obj], context, BOX, flat, mph=False, french=True)
        sign, = raised
        main, ramp = sign['panels']
        panels = main['fr_plan']['panels']
        self.assertEqual([(p['colour'], p['names'], p['arrow_lanes']) for p in panels], [
            ('blue', [sm.clean(n) for n in through_names[:3]], 0),
            ('blue', [sm.clean(n) for n in through_names[3:]], 3),
        ])
        header, *exit_panels = ramp['fr_plan']['panels']
        self.assertEqual(header['ref'], '35')
        self.assertTrue(header['exit_arrow'])
        self.assertEqual([p['names'] for p in exit_panels], [
            [sm.clean(n) for n in exit_names[:3]], [sm.clean(n) for n in exit_names[3:]],
        ])
        self.assertGreaterEqual(panels[0]['bottom'] - panels[1]['top'], fr.GAP - 1e-9)
        axis = np.array([sign['travel'][1], -sign['travel'][0]])
        for pole in sign['poles']:
            self.assertTrue(exitsigns._clear(np.asarray(sign['centre'][:2])+axis*pole, .65,
                                            exitsigns._outlines(rows)))
        with mock.patch.object(fr, 'arrow', wraps=fr.arrow) as draw_arrow:
            mesh = fr.build([], raised, (0., 0., 0.))
        self.assertTrue(np.any(mesh[4] == fr.BLUE))
        self.assertEqual(sum(call.kwargs.get('colour') == 'blue' for call in draw_arrow.call_args_list), 3)

        _, international = highwaysigns.guide_layout(FRAME, [obj], context, BOX, flat, mph=False)
        sign, = international
        self.assertTrue(all('fr_plan' not in p for p in sign['panels']))
        self.assertEqual([p['label']['names'] for p in sign['panels']], [through_names[:3], exit_names[:3]])

    def test_mapped_motorway_kilometres_create_aligned_roadside_stacks(self):
        _, rows, context = self.objects()
        names = ['Clermont-Ferrand', 'Bourges', 'Vierzon', 'Issoudun', 'Châteauroux', 'Le Blanc']
        distances = ['122', '73', '51', '36', '21', '9,5']
        for count in (5, 6):
            tags = dict(highway='motorway', oneway='yes', ref='A20', int_ref='E9',
                        destination=';'.join(names[:count]), **{'destination:distance':
                            ';'.join(f'{km} km' for km in distances[:count])})
            for distance_tags in (tags, dict(tags, **{'destination:distance': ''})):
                has_distance = bool(distance_tags['destination:distance'])
                with self.subTest(destinations=count, mapped_km=has_distance):
                    obj, = throughsigns.index_records([(100, [1, 2], distance_tags)],
                                                     {1: ll(-900., 0.), 2: ll(-280., 0.)})
                    obj['through'] = obj.pop('ways')[0]
                    sides, raised = highwaysigns.guide_layout(FRAME, [obj], context, BOX, flat,
                                                               mph=False, french=True)
                    if not has_distance:
                        self.assertFalse(sides)
                        self.assertTrue(raised)
                        self.assertFalse(any(p['distances'] for board in raised[0]['panels']
                                             for p in board['fr_plan']['panels']))
                        continue

                    self.assertFalse(raised)
                    sign, = sides
                    self.assertEqual(sign['kind'], 'confirmation')
                    self.assertTrue(exitsigns._clear(np.asarray(sign['centre'][:2]), sign['width']/2+.5,
                                                    exitsigns._outlines(rows)))
                    plan = fr.compose(sign['label'], roadside=True, confirmation=True)
                    panels = plan['panels']
                    self.assertEqual([len(p['names']) for p in panels], [3] + [1]*(count-3))
                    self.assertTrue(all(p['colour'] == 'blue' and not p['arrow_lanes'] for p in panels))
                    self.assertEqual([name for p in panels for name in p['names']],
                                     [sm.clean(n) for n in names[:count]])
                    self.assertEqual([km for p in panels for km in p['distances']], distances[:count])
                    self.assertEqual((sign['width'], sign['height']), (plan['width'], plan['height']))
                    with mock.patch.object(fr, 'text', wraps=fr.text) as draw_text:
                        mesh = fr.build(sides, [], (0., 0., 0.))
                    legends = [c.args for c in draw_text.call_args_list if c.kwargs.get('left')]
                    kilometre_columns = [c.args for c in draw_text.call_args_list if c.kwargs.get('right')]
                    self.assertEqual([c[1] for c in kilometre_columns], distances[:count])
                    self.assertEqual([c[3] for c in legends], [c[3] for c in kilometre_columns])
                    self.assertEqual(len({(c[2], c[5]) for c in kilometre_columns}), 1)
                    self.assertTrue(np.any(mesh[4] == fr.BLUE))

    def test_blocked_decision_station_tries_upstream_without_losing_the_gantry(self):
        objs, _, context = self.objects()
        deck = dict(deck=True, n=[[-40., -30., 8.], [-40., 30., 8.]], w=15.)
        _, overheads = highwaysigns.guide_layout(FRAME, objs, context, BOX, flat,
                                                chunks=[deck], mph=False, french=True)
        self.assertEqual(len(overheads), 1)
        self.assertLess(overheads[0]['centre'][0], -60.)
        self.assertFalse(exitsigns._on_deck(np.array(overheads[0]['centre'][:2]), [deck], 3.))

    def test_known_distances_generate_a_blue_confirmation_on_the_clear_shoulder(self):
        _, rows, context = self.objects()
        obj = dict(id=-999, through=dict(main_ids=[100], point=ll(-400., 0.),
            approach=[ll(-500., 0.), ll(-300., 0.)], label=dict(ref='', names=['PARIS','DIJON'],
                routes=['A6'], distances=['340', '70'])))
        sides, raised = highwaysigns.guide_layout(FRAME, [obj], context, BOX, flat, mph=False, french=True)
        self.assertFalse(raised)
        self.assertEqual(len(sides), 1)
        self.assertEqual(sides[0]['kind'], 'confirmation')
        self.assertTrue(exitsigns._clear(np.array(sides[0]['centre'][:2]), sides[0]['width']/2+.5,
                                         exitsigns._outlines(rows)))
        mesh = fr.build(sides, [], (0, 0, 0))
        self.assertTrue(np.any(mesh[4] == fr.BLUE))

    def test_source_distances_are_retained_but_absent_or_mixed_units_are_not_invented(self):
        base = dict(highway='motorway', oneway='yes', ref='A6', int_ref='E15;E21',
                    destination='Paris;Besançon;Dijon;Beaune')
        content = throughsigns.label(dict(base, **{'destination:distance': '340;135;70;35'}))
        full = fr.full_label(content)
        self.assertEqual(full['names'], ['Paris', 'Besançon', 'Dijon', 'Beaune'])
        self.assertEqual(full['distances'], ['340', '135', '70', '35'])
        self.assertNotIn('distances', throughsigns.label(base))
        self.assertNotIn('distances', throughsigns.label(dict(base, **{'destination:distance': '340 mi;135;70;35'})))


class ReferenceTest(unittest.TestCase):
    def test_references_match_only_the_local_exit_and_travel_direction(self):
        for r in references.catalogue():
            p = np.asarray(r['junction'])
            scale = [111320*np.cos(np.radians(p[1])), 110540.]
            start = p-np.asarray(r['travel'])*1000/scale
            obj = dict(id=-1, exit=dict(approach=[start.tolist(), p.tolist()],
                ramp_id=r.get('ramp_id'), label=dict(ref=r['exit_ref'], names=['source exit'], routes=[])))
            before = copy.deepcopy(obj)
            got = references.enrich([obj])[0]
            self.assertEqual(got['exit']['fr_reference'], r['id'])
            self.assertEqual(obj, before)
            reverse = copy.deepcopy(obj)
            reverse['exit']['approach'] = [(p+np.asarray(r['travel'])*1000/scale).tolist(), p.tolist()]
            self.assertEqual(references.enrich([reverse]), [reverse])
            far = copy.deepcopy(obj)
            far['exit']['approach'] = (np.asarray(far['exit']['approach'])+[.1, .1]).tolist()
            self.assertEqual(references.enrich([far]), [far])

    def test_new_materials_have_packaged_textures_and_expected_blue(self):
        import json
        from PIL import Image
        root = Path(__file__).resolve().parents[2]
        art = root/'mod/beamng_earth/levels/beamng_earth/art/shapes/beamngEarth/regional_signs'
        mats = json.loads((art/'main.materials.json').read_text())
        for name in fr.MATERIALS:
            self.assertIn(name, mats)
        blue = np.asarray(mats['bne_fr_highway_blue']['Stages'][0]['baseColorFactor'][:3])
        srgb = np.where(blue <= .0031308, 12.92*blue, 1.055*blue**(1/2.4)-.055)
        np.testing.assert_allclose(srgb*255, [12,67,180], atol=.001)
        data = sm.font()
        self.assertIn('fr_motorway', data['fonts'])
        sources = root/'mod/texture_sources'
        textures = json.loads((sources/'textures.json').read_text())['textures']
        masks = set()
        for key in ('bne_sign_glyph', 'bne_sign_glyph_white', 'bne_fr_highway_glyph_yellow'):
            stage = mats[key]['Stages'][0]
            self.assertNotIn('baseColorMap', stage)
            masks.add(stage['opacityMap'].lstrip('/'))
        self.assertEqual(len(masks), 1)
        mask = textures[masks.pop()]
        self.assertEqual((mask['format'], mask['role']), ('BC4', 'data'))
        with Image.open(sources/mask['source']) as image:
            self.assertEqual(image.size, tuple(data['atlas_size']))
        self.assertLessEqual(max(data['atlas_size']), 4096)


if __name__ == '__main__':
    unittest.main()
