"""French direction meshes share verified route, landmark and scenic styles."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np

import frrouterefs
import frroadmesh
import frhighwaysigns
from frscenery_signs import BROWN
import signmesh as sm


class FrenchRoundaboutMeshTest(TestCase):
    def test_same_direction_blades_align_and_long_legends_get_two_lines(self):
        long_name = 'Médiathèque intercommunale des Coteaux du Lyonnais'
        panels = [dict(source='network', names=['A 719'], symbol='motorway', turn='right'),
                  dict(source='road', names=['Riom', 'Clermont-Fd'], colour='green', turn='right'),
                  dict(source='road', names=[long_name], local=True, turn='right'),
                  dict(source='road', names=['Biozat'], turn='left'),
                  dict(source='road', names=['Gannat'], turn='left')]
        layout = frroadmesh.local_layout(panels)
        rows, _, width = layout
        self.assertEqual([row[3] for row in rows], [.32, .49, .49, .32, .32])
        self.assertEqual({row[2] for row in rows[:3]}, {width})
        left_width = rows[-1][2]
        self.assertEqual(rows[-2][2], left_width)
        self.assertLess(left_width, width)

        mesh = sm.Mesh()
        with (patch.object(mesh, 'face', wraps=mesh.face) as faces,
              patch.object(frroadmesh, 'lettering', wraps=frroadmesh.lettering) as lettering):
            frroadmesh.local_direction(mesh, (0., 0., 0.), (0., 1.), layout)
        shells = [vertices for call in faces.call_args_list if call.args[0] == sm.METAL
                  and len(vertices := call.args[1]) == 5 and all(y == .028 for _, y, _ in vertices)]
        self.assertEqual(len(shells), 5)
        for shell, row in zip(reversed(shells), rows):
            xs = [x for x, _, _ in shell]
            self.assertAlmostEqual(min(xs), -row[2]/2)
            self.assertAlmostEqual(max(xs), row[2]/2)
        legends = [call.args[1] for call in lettering.call_args_list]
        self.assertEqual(' '.join(line.removeprefix('- ') for line in legends[2:4]), long_name)
        self.assertEqual(legends[4:], ['RIOM', 'CLERMONT-FD', 'A 719'])

    def test_fingerpost_cartouches_follow_the_verified_routes_of_each_turn(self):
        panels = [dict(source='road', names=['Briançon'], colour='green', cartouche='N 94', turn='left'),
                  dict(source='road', names=['L’Argentière-la-Bessée'], colour='white', cartouche='N 94', turn='left'),
                  dict(source='road', names=['Freissinières'], colour='white', cartouche='D 38', turn='right')]
        layout = frroadmesh.local_layout(panels, separate_routes=True)
        mesh = sm.Mesh()
        with patch.object(frroadmesh, 'cartouche', wraps=frroadmesh.cartouche) as cartouches:
            frroadmesh.local_direction(mesh, (0., 0., 0.), (0., 1.), layout)
        self.assertEqual([call.args[1] for call in cartouches.call_args_list], ['D 38', 'N 94'])
        self.assertTrue({sm.RED, sm.YELLOW, sm.GREEN, sm.WHITE} <= set(mesh.tm))

    def test_verified_unlabelled_turns_get_arrowheads_without_more_labels(self):
        panel = {'source': 'network', 'turn': 'right', 'exit': (1, 2), 'names': ['D 301']}
        self.assertIsNone(frroadmesh.roundabout_layout([panel]))
        self.assertIsNone(frroadmesh.roundabout_layout([panel], unlabelled=('right', 'uturn')))
        self.assertIsNone(frroadmesh.roundabout_layout([dict(panel, source='mapped')], unlabelled=('left',)))

        layout = frroadmesh.roundabout_layout([panel], unlabelled=('right', 'straight', 'left', 'left'))
        exits, _, _ = layout
        self.assertEqual({turn: row['names'] for turn, row in exits.items()},
                         {'right': ['D 301'], 'straight': [], 'left': []})
        mesh = sm.Mesh()
        with (patch.object(mesh, 'face', wraps=mesh.face) as faces,
              patch.object(frroadmesh, 'lettering', wraps=frroadmesh.lettering) as label):
            frroadmesh.roundabout(mesh, (0., 0., 0.), (0., 1.), layout)
        self.assertEqual([call.args[1] for call in label.call_args_list], ['D 301'])
        arrowheads = [call.args[1] for call in faces.call_args_list
                      if call.args[0] == sm.print_ink(sm.BLACK) and len(call.args[1]) == 3]
        self.assertEqual(len(arrowheads), 3)
        self.assertIn(sm.print_ink(sm.GLYPH), mesh.tm)
        self.assertNotIn(sm.print_ink(sm.BLUE), mesh.tm)

    def test_only_proven_autoroute_references_use_a_blue_symbol_register(self):
        labels = {'source': 'network', 'names': ['A16-A26', 'N 216', 'D 301', 'E 40'], 'symbol': 'motorway'}
        self.assertEqual(list(frroadmesh._roundabout_registers(labels)),
                         [('A16-A26', 'blue', 'motorway', False), ('N 216', 'route', '', False),
                          ('D 301', 'route', '', False), ('E 40', 'route', '', False)])
        self.assertEqual(list(frroadmesh._roundabout_registers(dict(labels, names=['A 16'], symbol=''))),
                         [('A 16', 'route', '', False)])

    def test_mixed_motorway_branch_keeps_the_bands_and_two_ordinary_destinations(self):
        right = dict(source='road', turn='right', exit=(1, 2))
        ordinary = ['Fréthun', 'Centre Universitaire']
        panels = [dict(right, names=ordinary, colour='white'),
                  dict(right, names=['TOUTES DIRECTIONS'], colour='green', symbol='motorway'),
                  dict(right, names=['A16-A26'], colour='blue'),
                  dict(right, names=['Wrong exit'], exit=(2, 1)),
                  dict(right, names=['Calais-Centre'], turn='left', exit=(10, 1))]
        layout = frroadmesh.roundabout_layout(panels)
        right = layout[0]['right']
        self.assertEqual(right['exit'], (1, 2))
        self.assertEqual(right['names'], ['A16-A26', 'TOUTES DIRECTIONS', *ordinary])
        self.assertEqual([r[1] for r in right['registers']], ['blue', 'green', 'white', 'white'])
        self.assertEqual([r[2] for r in right['registers']], ['motorway', 'motorway', '', ''])
        self.assertEqual(layout[0]['left']['names'], ['Calais-Centre'])

        mesh = sm.Mesh()
        with (patch.object(mesh, 'face', wraps=mesh.face) as faces,
              patch.object(frroadmesh, 'pictogram', wraps=frroadmesh.pictogram) as icons):
            frroadmesh.roundabout(mesh, (0., 0., 0.), (0., 1.), layout)
        blue = [call.args[1] for call in faces.call_args_list if call.args[0] == sm.print_ink(sm.BLUE)]
        green, = [call.args[1] for call in faces.call_args_list if call.args[0] == sm.print_ink(sm.GREEN)]
        route_face, inset = sorted(blue, key=lambda p: p[0][1], reverse=True)
        self.assertAlmostEqual(route_face[0][0], green[0][0])
        self.assertGreaterEqual(inset[0][0], green[0][0])
        self.assertLessEqual(inset[1][0], green[1][0])
        self.assertLess(inset[0][1], green[0][1])
        self.assertAlmostEqual(inset[0][2]+inset[2][2], green[0][2]+green[2][2])
        self.assertEqual([c.args[1] for c in icons.call_args_list], ['motorway', 'motorway'])
        self.assertTrue(all(c.kwargs['white'] for c in icons.call_args_list))
        self.assertLess(icons.call_args.kwargs['y'], inset[0][1])

    def test_per_legend_route_colours_and_symbols_override_the_common_panel_style(self):
        panel = dict(source='road', names=['A16-A26', 'TOUTES DIRECTIONS', 'terminal intermodal'], colour='blue',
                     colours_by_name={'TOUTES DIRECTIONS': 'green', 'terminal intermodal': 'white'},
                     symbols_by_name={'TOUTES DIRECTIONS': 'motorway'})
        self.assertEqual(list(frroadmesh._roundabout_registers(panel)),
                         [('A16-A26', 'blue', 'motorway', False), ('TOUTES DIRECTIONS', 'green', 'motorway', False),
                          ('terminal intermodal', 'white', '', True)])

    def test_numbered_network_outlet_adds_a_route_without_replacing_existing_names(self):
        common = dict(source='road', turn='right', exit=(1, 2))
        names = ['Calais', 'Fréthun', 'Sangatte']
        panels = [dict(common, names=names), dict(common, names=['Old port']),
                  dict(common, names=['Fretin'], turn='left', exit=(2, 1))]
        for route, symbol, expected in (('N 216', '', [*names, 'N 216']),
                                        ('D 301', '', [*names, 'D 301']),
                                        ('A16-A26', 'motorway', ['A16-A26', *names])):
            with self.subTest(route=route):
                network = dict(common, source='network', names=[route], symbol=symbol)
                layout = frroadmesh.roundabout_layout([*panels, network])
                self.assertEqual(layout[0]['right']['names'], expected)
                self.assertEqual(layout[0]['left']['names'], ['Fretin'])

    def test_each_route_family_compacts_into_badges_on_its_verified_exit(self):
        refs = ('A 6', 'C 5', 'D 31BIS', 'E 62', 'M 6202TER', 'N 84', 'S 19', 'T 20')
        right = dict(source='road', turn='right', exit=(1, 2))
        panels = [
            dict(right, names=['Nantua', 'Oyonnax', 'Les Neyrolles'], routes=refs),
            dict(right, names=['S 19 S 23'], itinerary=True, colour='yellow', cartouche='N84'),
            dict(right, names=['Wrong outlet'], exit=(3, 4), ref='S 99'),
            dict(right, names=['Saint-Martin-du-Frêne', 'A 4 / Centre-ville'],
                 turn='left', exit=(5, 6), ref='D 42'),
        ]
        layout = frroadmesh.roundabout_layout(panels)
        self.assertEqual(layout[0]['right']['names'], [*panels[0]['names'], *refs, 'S 23'])
        self.assertEqual(layout[0]['left']['names'], [*panels[3]['names'], 'D 42'])
        badge_rows = [frrouterefs.labels(text) for text, style, *_ in layout[0]['right']['registers'] if style == 'route']
        self.assertLess(len(badge_rows), len(refs))
        mesh = sm.Mesh()
        with patch.object(frroadmesh, 'cartouche', wraps=frroadmesh.cartouche) as badges:
            frroadmesh.roundabout(mesh, (0., 0., 0.), (0., 1.), layout)
        self.assertEqual([call.args[1] for call in badges.call_args_list], [*refs, 'S 23', 'D 42'])
        self.assertTrue(all(call.kwargs['flat'] for call in badges.call_args_list))
        self.assertIn(mesh.materials.index('bne_fr_highway_glyph_yellow'), mesh.tm)
        self.assertTrue(any(mesh.materials[material].endswith('cyan_route') for material in mesh.tm))
        self.assertLessEqual(
            max(call.args[2] + .125 * call.kwargs['scale'] for call in badges.call_args_list), 1.48 + layout[2])

    def test_same_side_measured_exits_keep_distinct_arrows_and_route_registers(self):
        panels = [dict(source='reviewed', turn='left', angle=69., exit=(1, 2), names=['Biarritz'],
                       colour='green', ref='D 810', motorway_refs=('A 63',)),
                  dict(source='reviewed', turn='left', angle=79., exit=(3, 4), names=['Saint-Léon Hôpital'],
                       symbol='hospital'),
                  dict(source='reviewed', turn='right', angle=-27., exit=(5, 6), names=['Paulmy'], symbol='parking'),
                  dict(source='road', turn='left', angle=72., exit=(6, 7), names=['Duplicate'], ref='S 99')]
        layout = frroadmesh.roundabout_layout(panels)
        self.assertEqual({turn: p['names'] for turn, p in layout[0].items()},
                         {'left': ['A63', 'Biarritz', 'D 810'], 'left-lower': ['Saint-Léon Hôpital'],
                          'right': ['Paulmy']})
        mesh = sm.Mesh()
        with (patch.object(mesh, 'face', wraps=mesh.face) as faces,
              patch.object(frroadmesh, 'pictogram', wraps=frroadmesh.pictogram) as icons):
            frroadmesh.roundabout(mesh, (0., 0., 0.), (0., 1.), layout, distance_m=100)
        arrows = [call.args[1] for call in faces.call_args_list
                  if call.args[0] == sm.print_ink(sm.BLACK) and len(call.args[1]) == 3]
        self.assertEqual(len(arrows), 3)
        self.assertGreater(max(p[2] for p in arrows[0]), max(p[2] for p in arrows[1]) + .50)
        self.assertEqual([call.args[1] for call in icons.call_args_list], ['motorway', 'hospital', 'parking'])

    def test_dense_roundabout_face_keeps_destination_groups_clear_of_the_diagram(self):
        main = dict(source='reviewed', turn='left', angle=51., exit=(1, 2))
        panels = [
            dict(main, names=['Saint-Jean-de-Luz', 'Saint-Sébastien'], colour='green',
                 motorway_refs=('A 63',), ref='D 810'),
            dict(main, names=['Anglet / Cambo / Aéroport'], symbol='airport'),
            dict(main, exit=(3, 4), angle=86., names=['Saint-Léon Hôpital', 'Avenue Raymond de Martres'],
                 symbols_by_name={'Saint-Léon Hôpital': 'hospital'}),
            dict(main, exit=(5, 6), angle=134., names=['des Tennis'], local=True, symbol='parking'),
            dict(main, exit=(7, 8), turn='straight', angle=0., local=True,
                 names=['Centre Ville', 'Hiri Barnea', 'Còr de Vila']),
            dict(main, exit=(9, 10), turn='right', angle=-80., local=True,
                 names=['Bayonne-Cathédrale', 'Baiona-Katedrala', 'Bayoune-Catedrala']),
        ]
        layout = frroadmesh.roundabout_layout(panels)
        exits, width, height = layout
        self.assertLess(height, width)
        self.assertEqual([len(row['registers']) for row in exits.values()], [5, 2, 1, 3, 3])

        mesh = sm.Mesh()
        intervals = []
        draw_label = frroadmesh._roundabout_label

        def capture_label(*args):
            start = len(mesh.p)
            draw_label(*args)
            intervals.append(range(start, len(mesh.p)))

        with (patch.object(frroadmesh, '_roundabout_label', side_effect=capture_label),
              patch.object(frroadmesh, 'lettering', wraps=frroadmesh.lettering) as lettering):
            frroadmesh.roundabout(mesh, (0., 0., 0.), (0., 1.), layout, distance_m=35)

        self.assertEqual(len(intervals), 14)
        self.assertEqual(lettering.call_args.args[1], '35 m')
        self.assertIn('ANGLET / CAMBO / AÉROPORT', ' '.join(call.args[1] for call in lettering.call_args_list))
        vertices = np.asarray(mesh.p)[:, (0, 2)]
        labels = [vertices[interval] for interval in intervals]
        label_indices = {index for interval in intervals for index in interval}
        diagram = [vertices[list(triangle)] for triangle, material in zip(mesh.t, mesh.tm)
                   if material == sm.print_ink(sm.BLACK) and triangle[0] not in label_indices]
        for label in labels:
            low, high = label.min(axis=0), label.max(axis=0)
            self.assertGreater(low[0], -width/2)
            self.assertLess(high[0], width/2)
            self.assertGreater(low[1], 1.48)
            self.assertLess(high[1], 1.48 + height)
            for triangle in diagram:
                intersection = np.minimum(high, triangle.max(axis=0)) - np.maximum(low, triangle.min(axis=0))
                self.assertFalse(np.all(intersection > 0.))

    def test_reviewed_five_panel_fingerpost_includes_the_autoroute_and_toll_subline(self):
        reviewed = dict(turn='right', source='reviewed', ref='D 343')
        panels = [dict(reviewed, names=['A 26'], colour='blue', symbol='motorway'),
                  dict(reviewed, names=['Béthune'], colour='green', symbol='motorway', subline='péage'),
                  dict(reviewed, names=['Saint-Omer'], colour='green'),
                  dict(reviewed, names=['Fruges', 'Fauquembergues']),
                  dict(reviewed, names=['Aire sur la Lys'], local=True)]
        layout = frroadmesh.local_layout(panels)
        self.assertEqual(len(layout[0]), 5)
        self.assertEqual(layout[1], 'D 343')
        self.assertEqual(layout[0][-2][1], ['FRUGES', 'FAUQUEMBERGUES'])
        self.assertEqual(layout[0][-1][1], ['Aire sur la Lys'])
        self.assertEqual(layout[0][1][3], .49)
        mesh = sm.Mesh()
        with (patch.object(frroadmesh, 'pictogram', wraps=frroadmesh.pictogram) as icons,
              patch.object(frhighwaysigns, 'text', wraps=frhighwaysigns.text) as text):
            frroadmesh.local_direction(mesh, (0., 0., 0.), (0., 1.), layout)
        self.assertEqual([call.args[1] for call in icons.call_args_list], ['motorway', 'motorway'])
        self.assertEqual(text.call_args.args[1], 'péage')
        self.assertTrue(text.call_args.kwargs['italic'])
        self.assertTrue({sm.BLUE, sm.GREEN, sm.WHITE, sm.YELLOW} <= set(mesh.tm))

    def test_tourist_arrow_sits_below_routes_and_wraps_long_mixed_case_name(self):
        name = 'Château et fortifications historiques de Montreuil-sur-Mer'
        tourist = dict(source='reviewed', turn='left', names=[name], colour='brown', symbol='chateau')
        network = dict(source='network', turn='right', names=['D 108', 'A 26'], colour='blue', symbol='motorway')
        road = dict(source='reviewed', turn='right', names=['Lumbres'], ref='D 108')
        layout = frroadmesh.local_layout([tourist, road, network])
        self.assertEqual(layout[1], '')
        self.assertEqual([row[1] for row in layout[0]], [['A 26'], ['LUMBRES'], ['D 108'], [name]])
        self.assertEqual([group for row in layout[0] if (group := frroadmesh._cartouche_group(row[0]))],
                         [('right', ('D 108',))])
        self.assertEqual(layout[0][-1][3], .49)
        mesh = sm.Mesh()
        with (patch.object(frroadmesh, 'pictogram', wraps=frroadmesh.pictogram) as icons,
              patch.object(frhighwaysigns, 'text', wraps=frhighwaysigns.text) as text):
            frroadmesh.local_direction(mesh, (0., 0., 0.), (0., 1.), layout)
        self.assertEqual([call.args[1] for call in icons.call_args_list], ['chateau', 'motorway'])
        lines = [call.args[1] for call in text.call_args_list]
        self.assertEqual(' '.join(lines), name)
        self.assertTrue(all(call.kwargs['italic'] for call in text.call_args_list))
        self.assertIn(mesh.materials.index(BROWN), mesh.tm)
        self.assertIn(sm.print_ink(sm.GLYPH_WHITE), mesh.tm)

    def test_roundabout_tourist_register_uses_the_same_brown_face_and_pictogram(self):
        tourist = dict(source='reviewed', turn='left', exit=(1, 2), names=['Château de la Lys'],
                       colour='brown', symbol='chateau')
        road = dict(source='reviewed', turn='left', exit=(1, 2), names=['Lumbres'])
        network = dict(source='network', turn='right', exit=(3, 4), names=['D 108'])
        layout = frroadmesh.roundabout_layout([tourist, road, network])
        self.assertEqual(layout[0]['left']['names'], ['Lumbres', 'Château de la Lys'])
        self.assertEqual(layout[0]['left']['registers'][-1], ('Château de la Lys', 'brown', 'chateau', True))
        mesh = sm.Mesh()
        frroadmesh.roundabout(mesh, (0., 0., 0.), (0., 1.), layout)
        self.assertIn(mesh.materials.index(BROWN), mesh.tm)
