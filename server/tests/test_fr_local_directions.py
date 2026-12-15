import os
os.environ.setdefault("BNE_REGIONAL_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "regional"))  # (PR #505's data: the tests' slice)
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[2] / "tools")]
import frgore  # noqa: E402
import furniture
import frlocaldirections as directions
import frroadmesh
import frroundabouts
import geodesy
import islands
import mapgeom
import poleprofiles
import regionaldata
import roads
import signmesh
import signplacement
from test_roads import rules

FRAME = geodesy.EnuFrame(48.80, 7.78)
BOX = (0.0, 0.0, 256.0, 256.0)


def fr(*_):
    return 'FR'


def coordinate(x, y):
    lat, lon, _ = FRAME.enu_to_geodetic(x, y, 0.0)
    return [round(lon * 1.0e7), round(lat * 1.0e7)]


def road(key, points, cls='secondary', direction=0, width=7.0, link=False, z=0.0):
    sp = roads.Spec(width, 'paved', False, cls, bool(direction), dir=direction, kmh=80, link=link)
    return key, sp, np.c_[points, np.full(len(points), z)], 7.78




class LocalDirectionsTest(unittest.TestCase):
    def setUp(self):
        self.incoming = road('in', [(5.0, 120.0), (150.0, 120.0)])
        self.north = road('n', [(150.0, 120.0), (150.0, 238.0)], direction=1)
        self.east = road('e', [(150.0, 120.0), (255.0, 120.0)], direction=1)
        self.plan = {
            'id': 'junction/1',
            'at': coordinate(150.0, 120.0),
            'in': coordinate(130.0, 120.0),
            'way': 1,
            'panels': [
                {
                    'names': ['Montgon', 'Le Chesne'],
                    'out': coordinate(150.0, 140.0),
                    'way': 2,
                    'ref': 'D 25',
                    'source': 'relation',
                    'distance': [2500, 7000],
                },
                {
                    'names': ['Semuy'],
                    'out': coordinate(172.0, 120.0),
                    'way': 3,
                    'ref': 'D 25',
                    'source': 'route',
                    'route_m': 2949,
                },
            ],
        }
        self.ways = {'in': 1, 'n': 2, 'e': 3}

    def place(self, rows=None, box=BOX, plan=None, **options):
        mesh = signmesh.Mesh((box[0], box[1], 0.0))
        records = directions.add(
            FRAME,
            rows or [self.incoming, self.north, self.east],
            box,
            fr,
            mesh,
            self.ways,
            data=[self.plan if plan is None else plan],
            **options
        )
        return mesh, records

    def test_distance_column_arrow_and_full_pavement_clearance(self):
        south = road('s', [(150., 120.), (150., 12.)], direction=1)
        self.ways['s'] = 4
        rows = [self.incoming, self.north, self.east, south]
        straight = self.plan['panels'][1]
        self.plan['panels'].append(dict(straight, out=coordinate(150., 92.), way=4))
        straight['names'] = ['Saudoy']
        mesh, (sign,) = self.place(rows, ground=lambda x, y: np.full_like(x, 2.4))
        self.assertEqual(sign['route'], 'D 25')
        self.assertEqual(sign['panels'][0]['turn'], 'left')
        self.assertEqual(sign['panels'][0]['distance_km'], ['2,5', '7'])
        self.assertEqual(sign['panels'][1]['turn'], 'right')
        self.assertEqual(len(sign['panels']), 2)
        self.assertEqual(sign['panels'][1]['distance_km'], ['3'])
        self.assertEqual(sign['pos'][2], 2.4)
        self.assertLess(np.asarray(mesh.p)[:, 1].max(), 120.0 - 3.5)
        _, (urban,) = self.place(rows, urban_fn=lambda lat, lon: np.ones_like(lat, bool))
        self.assertNotIn('distance_km', urban['panels'][1])
        self.assertEqual(urban['panels'][0]['distance_km'], ['2,5', '7'])

    def test_exact_mapped_itinerary_has_separate_yellow_panel_and_keeps_cartouche(self):
        panel = self.plan['panels'][0]
        panel['names'] = ['Montgon', 'S 4', 'Le Chesne']
        panel['distance'] = [2500, 1200, 7000]
        panel['fr_itineraries'] = ['[S4]', 'S 12']
        mesh, (sign,) = self.place()
        place, marker = sign['panels']
        self.assertEqual(sign['route'], 'D 25')
        self.assertEqual(place['names'], ['MONTGON', 'LE CHESNE'])
        self.assertEqual(place['distance_km'], ['2,5', '7'])
        self.assertEqual(marker, {'names': ['S 4', 'S 12'], 'turn': 'left', 'source': 'relation',
                                  'colour': 'yellow', 'itinerary': True})
        self.assertIn(signmesh.YELLOW, mesh.tm)
        self.assertIn(signmesh.print_ink(signmesh.GLYPH), mesh.tm)

    def test_explicit_straight_itinerary_uses_a_local_up_arrow_board(self):
        self.plan['panels'][1].update(names=['Semuy', 'S19'], source='road')
        mesh, (sign,) = self.place(urban_fn=lambda lat, lon: np.ones_like(lat, bool))
        markers = [p for p in sign['panels'] if p.get('itinerary')]
        self.assertEqual([(p['names'], p['turn']) for p in markers], [(['S 19'], 'straight')])
        self.assertIn(signmesh.YELLOW, mesh.tm)
        self.assertIn(signmesh.print_ink(signmesh.BLACK), mesh.tm)

    def test_itinerary_requires_source_and_exact_approach_and_exit_ways(self):
        panel = self.plan['panels'][0]
        panel['names'].append('S 4')
        for changes, owner in (({'source': 'route'}, 1), ({'way': 25}, 1), ({'fr_itineraries': []}, 1), ({}, 25)):
            with self.subTest(changes=changes, owner=owner):
                plan = dict(self.plan, way=owner, panels=[dict(panel, **changes)])
                _, records = self.place(plan=plan)
                self.assertFalse(any(p.get('itinerary') for sign in records for p in sign['panels']))

    def test_keeps_safe_surveyed_position_and_moves_away_from_rail(self):
        self.plan['site'] = coordinate(132.0, 114.0)
        _, (surveyed,) = self.place()
        self.assertTrue(surveyed['surveyed_position'])
        x, y, _ = surveyed['pos']
        barrier = [0, x, y, 0.0, 0.0, 0.0, 0.7, 0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]
        _, (shifted,) = self.place(guardrails=[barrier])
        self.assertFalse(shifted['surveyed_position'])
        self.assertGreater(np.linalg.norm(np.asarray(shifted['pos'][:2]) - [x, y]), 2.0)

    def test_rejects_occlusion_wrong_way_and_wrong_grade(self):
        wall = [[5, 114.75], [156, 114.75], [156, 116.25], [5, 116.25]]
        self.assertEqual(self.place(obstacles=signplacement.Context([wall]))[1], [])
        reverse = road('in', [(5.0, 120.0), (150.0, 120.0)], direction=-1)
        self.assertEqual(self.place([reverse, self.north, self.east])[1], [])
        over = road('n', [(150.0, 120.0), (150.0, 238.0)], direction=1, z=5.0)
        self.assertEqual(self.place([self.incoming, over, self.east])[1], [])

    def test_no_duplicate_on_tile_seam(self):
        self.assertFalse(self.place(box=(150.0, 0.0, 406.0, 256.0))[1])
        self.assertEqual(len(self.place()[1]), 1)

    def test_clearance_shares_a_yield_pole_and_sees_newly_placed_signs(self):
        empty = signplacement.Context()
        occupied = [(np.array([121., 120.]), 1., 4),
                    (np.array([121.8, 121.8]), 1., None)]
        clear = directions.Clearance(BOX, fr, empty, empty, empty, occupied)
        spot, facing = np.array([120.5, 120.]), np.array([0., -1.])
        self.assertFalse(clear.face(spot, 0., facing, 2., []))
        self.assertTrue(clear.face(spot, 0., facing, 2., [], share=4))
        self.assertTrue(clear.face(np.array([120., 120.]), 0., facing, 2., []))  # exactly one metre
        occupied.append((spot, 1., None))
        self.assertFalse(clear.face(spot, 0., facing, 2., [], share=4))

    def test_current_village_and_unmapped_town_hall_are_filtered(self):
        north, east = self.plan['panels']
        north = dict(north, names=['Lembach', 'Mairie'], local=True)
        names = dict(east, names=['Lém-bach', 'Mairie', 'Mattstall'], out=coordinate(150., 92.), way=4)
        self.plan['panels'] = [north, names]
        south = road('s', [(150., 120.), (150., 12.)], direction=1)
        self.ways['s'] = 4
        with patch.object(directions, '_settlements', return_value=[('lembach', 1300., np.array([155., 120.]))]):
            _, (sign,) = self.place([self.incoming, self.north, south],
                                    urban_fn=lambda lat, lon: np.ones_like(lat, bool))
        self.assertEqual([p['names'] for p in sign['panels']], [['Lembach', 'Mairie'], ['MATTSTALL']])
        self.assertEqual(sign['panels'][0]['distance_km'], ['2,5', '7'])

    def test_adds_a_readable_face_for_another_branch_at_a_t_junction(self):
        east = road('e', [(150., 120.), (255., 120.)])
        _, signs = self.place([self.incoming, self.north, east])
        self.assertEqual(len(signs), 2)
        other = next(s for s in signs if s['id'] != self.plan['id'])
        self.assertGreater(other['pos'][0], 150.)
        self.assertEqual(other['panels'], [{
            'names': ['MONTGON', 'LE CHESNE'], 'turn': 'right', 'source': 'route', 'route': 'D 25',
        }])

    def test_yield_support_is_shared_and_the_board_faces_the_driver(self):
        row = ['fr_giveway_m9c', 141., 114.9, 0., 270., 1., 2.45, 0.]
        with patch.object(frroadmesh, 'local_direction', wraps=frroadmesh.local_direction) as draw:
            mesh, (sign,) = self.place(props=[row])
        self.assertEqual(sign['support'], 'yield')
        self.assertLess(np.linalg.norm(np.asarray(sign['pos'][:2]) - row[1:3]), .03)
        self.assertGreater(abs(draw.call_args.args[2][1]), .05)
        self.assertGreater(min(p[2] for p in mesh.p), 2.2)
        _, (separate,) = self.place(props=[row[:4] + [90.] + row[5:]])
        self.assertNotIn('support', separate)

    def test_short_t_junction_uses_clear_ground_across_the_main_road(self):
        stem = road('in', [(142., 120.), (150., 120.)])
        south = road('s', [(150., 120.), (150., 12.)], direction=1)
        self.ways['s'] = 4
        self.plan['in'] = coordinate(142., 120.)
        self.plan['panels'][1].update(out=coordinate(150., 92.), way=4)
        _, (sign,) = self.place([stem, self.north, south])
        self.assertGreater(sign['pos'][0], 153.5)
        self.assertEqual({p['turn'] for p in sign['panels']}, {'left', 'right'})

        self.plan['across_mount_m'] = 11.
        _, before = self.place([stem, self.north, south], box=(100., 0., 156., 256.))
        _, after = self.place([stem, self.north, south], box=(156., 0., 256., 256.))
        self.assertFalse(any(row['id'] == self.plan['id'] for row in before))
        self.assertEqual(sum(row['id'] == self.plan['id'] for row in after), 1)

    def test_production_tile_defers_and_publishes_the_mesh_with_the_diagnostics(self):
        lonlat = [
            coordinate(*p) for row in (self.incoming, self.north, self.east) for p in row[2][:, :2]
        ]
        f = mapgeom.Features(
            layer='roads',
            ids=np.array(['in', 'n', 'e']),
            kind=np.full(3, mapgeom.LINE, np.uint8),
            part_off=np.arange(4),
            ring_off=np.arange(4),
            coord_off=np.arange(0, 7, 2),
            lonlat=np.asarray(lonlat) * 1.0e-7,
            attrs={
                'class': np.array(['secondary'] * 3),
                'subtype': np.array(['road'] * 3),
                'src_record': np.array(['w1', 'w2', 'w3']),
            },
            rules={'oneway': rules([(1, 1.), (2, 1.)], 'float')},
        )
        props, signs, jobs = [], [], []
        with patch.dict(os.environ, {'BNE_EU_ROAD_DETAILS': 'on'}), patch.object(
            directions, 'nearby', return_value=[self.plan]
        ):
            roads.build_tile(
                FRAME,
                0,
                0,
                [f],
                lambda lat, lon: np.zeros_like(lat),
                walks=[],
                props=props,
                signs=signs,
                pole_profile=poleprofiles.FR_KIT,
                roadside_jobs=jobs,
            )
            self.assertFalse(
                any(record['kind'] == 'direction' for _, records in signs for record in records)
            )
            (finish,) = jobs
            finish([])
        ((mesh, records),) = signs
        self.assertTrue(mesh.t)
        (sign,) = [record for record in records if record.get('kind') == 'direction']
        self.assertEqual(sign['id'], self.plan['id'])

    def roundabout_case(self, exit_direction):
        ring = road(
            'ring',
            [(175.0, 128.0), (190.0, 113.0), (205.0, 128.0), (190.0, 143.0), (175.0, 128.0)],
            direction=1,
        )
        incoming = road('in', [(2.0, 128.0), (175.0, 128.0)])
        right = road('s', [(190.0, 113.0), (190.0, 60.0)], direction=exit_direction)
        ahead = road('e', [(205.0, 128.0), (252.0, 128.0)], direction=exit_direction)
        left = road('n', [(190.0, 143.0), (190.0, 230.0)], direction=exit_direction)
        plan = {
            'id': 'ring/1',
            'at': coordinate(175.0, 128.0),
            'in': coordinate(160.0, 128.0),
            'way': 1,
            'panels': [
                {
                    'names': [name],
                    'source': 'route',
                    'out': coordinate(*out),
                    'exit': coordinate(*fork),
                    'ring': coordinate(185.0, 118.0),
                }
                for name, fork, out in [
                    ('Épinal', (190.0, 143.0), (190.0, 165.0)),
                    ('Éloyes', (205.0, 128.0), (230.0, 128.0)),
                    ('Gare', (190.0, 113.0), (190.0, 92.0)),
                ]
            ],
        }
        return plan, [incoming, ring, right, ahead, left]

    def test_roundabout_board_uses_connected_exits_and_has_135_m_advance(self):
        plan, rows = self.roundabout_case(exit_direction=1)
        incoming, ring, right, ahead, left = rows
        mesh, records = self.place(rows, plan=plan, roundabouts={'ring'})
        advance, = [r for r in records if r['kind'] in ('direction', 'roundabout-advance')]
        exits = [r for r in records if r['kind'] == 'direction-exit']
        self.assertGreaterEqual(len(exits), 2)
        self.assertTrue(all(p['turn'] in {'left', 'right'} for r in exits for p in r['panels']))
        self.assertEqual(advance['kind'], 'roundabout-advance')
        self.assertEqual(advance['distance_to_entry_m'], 135)
        self.assertEqual({p['turn'] for p in advance['panels']}, {'left', 'right', 'straight'})
        self.assertAlmostEqual(advance['pos'][0], 40.0, delta=0.1)
        self.assertTrue(mesh.t)
        _, (upstream,) = self.place(
            [incoming],
            box=(0.0, 0.0, 120.0, 256.0),
            plan=plan,
            roundabouts={'ring'},
            context_roads=rows[1:],
        )
        _, junction_signs = self.place(
            rows, box=(120.0, 0.0, 376.0, 256.0), plan=plan, roundabouts={'ring'}
        )
        self.assertEqual(upstream['id'], advance['id'])
        self.assertTrue(junction_signs)
        self.assertTrue(all(r['kind'] == 'direction-exit' for r in junction_signs))
        island = road('ring', ring[2][:, :2], direction=-1)
        self.assertEqual(
            self.place([incoming, island, right, ahead, left], plan=plan, roundabouts={'ring'})[1],
            [],
        )
        self.assertIsNone(frroadmesh.roundabout_layout([dict(plan['panels'][0], turn='left')]))

    def test_city_roundabout_approach_continues_past_minor_side_road_at_135_m(self):
        plan, rows = self.roundabout_case(exit_direction=1)
        rows[0] = road('in', [(138., 128.), (175., 128.)], 'primary', 1)
        rows.append(road('previous', [(5., 128.), (138., 128.)], 'primary', 1))
        def advances(cls):
            access = road('side', [(138., 128.), (118., 105.)], cls, 1)
            _, records = self.place([*rows, access], plan=plan, roundabouts={'ring'},
                                    urban_fn=lambda lat, lon: np.ones_like(lat, bool))
            return [r for r in records if r['kind'] == 'roundabout-advance']
        board, = advances('tertiary')
        self.assertEqual(board['distance_to_entry_m'], 135)
        self.assertAlmostEqual(board['pos'][0], 40., delta=.1)
        self.assertEqual(advances('primary'), [])

    def test_reviewed_motorway_link_uses_one_white_roundabout_board_at_100_m(self):
        plan, rows = self.roundabout_case(exit_direction=1)
        rows[0] = road('in', [(-75., 128.), (175., 128.)], cls='motorway', direction=1, link=True)
        panel = plan['panels'][1]
        plan.update(junction='roundabout', reviewed=True, advance_m=200.)
        for i, other in enumerate(plan['panels'], start=4):
            other.update(source='reviewed', way=i)
        panel['colour'] = 'green'
        self.ways.update(s=6, e=5, n=4)
        with patch.object(frroadmesh, 'lettering', wraps=frroadmesh.lettering) as letters:
            mesh, records = self.place(rows, box=(-100., 0., 256., 256.), plan=plan, roundabouts={'ring'})
        sign, = [record for record in records if record['kind'] in ('direction', 'roundabout-advance')]
        self.assertEqual(sign['kind'], 'roundabout-advance')
        self.assertEqual(sign['distance_to_entry_m'], 100)
        self.assertAlmostEqual(sign['pos'][0], 75., delta=.1)
        printed = [call.args[1] for call in letters.call_args_list]
        self.assertIn('100 m', printed)
        self.assertNotIn('200 m', printed)
        self.assertIn(signmesh.WHITE, mesh.tm)
        self.assertIn(signmesh.print_ink(signmesh.GREEN), mesh.tm)
        self.ways['in'] = 777
        _, (topology,) = self.place(rows, box=(-100., 0., 256., 256.), plan=plan, roundabouts={'ring'})
        self.assertEqual(topology['panels'], [])
        plan['ring_ways'] = (23,)
        self.ways['ring'] = 23
        self.assertTrue(any(record['kind'] == 'roundabout-advance' for record in self.place(
            rows, box=(-100., 0., 256., 256.), plan=plan, roundabouts={'ring'})[1]))
        self.ways['ring'] = 24
        _, (topology,) = self.place(rows, box=(-100., 0., 256., 256.), plan=plan, roundabouts={'ring'})
        self.assertEqual(topology['panels'], [])

    def test_roundabout_advanced_registers_use_verified_turns_and_stay_on_one_board(self):
        import frhighwaysigns

        plan, rows = self.roundabout_case(exit_direction=1)
        plan.update(junction='roundabout', reviewed=True, advance_only=True, show_distance=False,
                    advance_site=coordinate(80., 121.), straight_stub=True)
        self.ways.update(s=6, e=5, n=4)
        left, port, _ = plan['panels']
        left.update(source='reviewed', way=4, names=['Calais-Centre'])
        rows[3] = road('e', [(205., 128.), (260., 91.)], direction=1)
        port.update(source='reviewed', way=5, names=['A16-A26'], out=coordinate(230., 111.), diagram_turn='right')
        plan['panels'] = [left, port, dict(port, names=['TOUTES DIRECTIONS'], colour='green', symbol='motorway'),
                          dict(port, names=['terminal intermodal'], local=True)]
        with (patch.object(frroadmesh, 'pictogram', wraps=frroadmesh.pictogram) as icons,
              patch.object(frroadmesh, 'lettering', wraps=frroadmesh.lettering) as letters,
              patch.object(frroadmesh, 'roundabout', wraps=frroadmesh.roundabout) as draw,
              patch.object(frhighwaysigns, 'text', wraps=frhighwaysigns.text) as styled):
            mesh, records = self.place(rows, plan=plan, roundabouts={'ring'})
        self.assertFalse(any(r['kind'] in ('direction', 'direction-exit') for r in records))
        advance, = [r for r in records if r['kind'] == 'roundabout-advance']
        self.assertAlmostEqual(advance['pos'][0], 75., delta=.1)
        self.assertEqual(advance['distance_to_entry_m'], 100)
        self.assertEqual({p['turn']: p['names'] for p in advance['panels']},
                         {'left': ['Calais-Centre'], 'right': ['A16-A26', 'TOUTES DIRECTIONS', 'terminal intermodal']})
        self.assertTrue(draw.call_args.kwargs['straight_stub'])
        self.assertGreater(draw.call_args.args[3][0]['right']['angle'], -33.)
        self.assertEqual([call.args[1] for call in icons.call_args_list], ['motorway', 'motorway'])
        self.assertEqual(styled.call_args.args[1], 'terminal intermodal')
        self.assertTrue(styled.call_args.kwargs['italic'])
        printed = {call.args[1]: call.args[2] for call in letters.call_args_list}
        self.assertGreater(printed['TOUTES'], printed['DIRECTIONS'])
        self.assertIn('100 m', printed)
        self.assertNotIn('95 m', printed)
        self.assertTrue({signmesh.print_ink(signmesh.BLUE), signmesh.print_ink(signmesh.GREEN)} <= set(mesh.tm))

    def test_reviewed_advance_crosses_a_live_bridge_and_stays_on_the_correct_ground_end(self):
        plan, rows = self.roundabout_case(exit_direction=1)
        rows[0] = road('in', [(120., 128.), (175., 128.)])
        rows.append(road('upstream', [(2., 128.), (96., 128.)]))
        bridge = road('deck', [(96., 128.), (120., 128.)])
        self.ways.update(upstream=41, deck=41)
        plan.update(junction='roundabout', advance_only=True, advance_anchor=coordinate(55., 128.),
                    advance_way=41, bridge_ways=(42, 41))
        self.assertFalse(self.place(rows, plan=plan, roundabouts={'ring'})[1])
        _, (advance,) = self.place(rows, plan=plan, roundabouts={'ring'}, reviewed_bridges=[bridge])
        self.assertEqual(advance['kind'], 'roundabout-advance')
        self.assertAlmostEqual(advance['pos'][0], 40., delta=.1)
        self.assertEqual(advance['distance_to_entry_m'], 135)
        # An uphill overpass ending above this ground road is not a continuation.
        self.assertFalse(self.place(rows, plan=plan, roundabouts={'ring'},
                                    reviewed_bridges=[road('deck', bridge[2][:, :2], z=4.)])[1])

    def test_blue_roundabout_arrow_faces_incoming_traffic_and_clears_pavement(self):
        angles = np.linspace(0., 2.*np.pi, 41)
        circle = 18.*np.column_stack((np.cos(angles), np.sin(angles)))
        circle[-1] = circle[0]
        ring = road('ring', circle, direction=1, width=6.)
        entry = road('in', [(-75., 0.), circle[20]], direction=1, width=7.)
        geometry = [ring, entry]
        found = islands.find(geometry)
        box = (-100., -30., 100., 30.)
        (point, into), = frroundabouts.placements([], found, geometry, box)
        self.assertGreater(into[0], .9)
        self.assertLess(point[0], 0.)
        self.assertTrue(signplacement.inside(point, found[0]['ring'][:, :2]))
        self.assertEqual(frroundabouts.placements([], found, [ring, road(
            'in', entry[2][:, :2], direction=-1)], box), [])
        self.assertEqual(frroundabouts.placements([], found, geometry, (0., -30., 100., 30.)), [])
        mesh = signmesh.Mesh()
        mesh.roundabout_arrow((*point, 0.), into)
        self.assertTrue({signmesh.BLUE, signmesh.WHITE, signmesh.METAL} <= set(mesh.tm))

    def test_blue_roundabout_arrow_can_move_inward_past_a_paved_apron(self):
        angles = np.linspace(0., 2.*np.pi, 41)
        circle = 18.*np.column_stack((np.cos(angles), np.sin(angles)))
        circle[-1] = circle[0]
        ring = road('ring', circle, direction=1, width=6.)
        entry = road('in', [(-75., 0.), circle[20]], direction=1, width=7.)
        geometry = [ring, entry]
        found = islands.find(geometry)
        box = (-100., -30., 100., 30.)
        apron = np.array([[-22., -10.], [-6., -10.], [-6., 10.], [-22., 10.]])
        arm = (entry[0], entry[1], entry[2][::-1], 0.)
        (point, into), = frroundabouts.placements([arm, arm], found, geometry, box, pavement_rings=[apron])
        a, _, b = signplacement.span(point, into, frroundabouts.WIDTH)
        self.assertGreater(point[0], -6. + frroundabouts.EDGE_CLEAR_M)
        self.assertGreater(into[0], .9)
        self.assertTrue(signplacement.pavement([], rings=[apron]).visible(a, b, frroundabouts.EDGE_CLEAR_M))
        apron[1:3, 0] = -3.
        self.assertEqual(frroundabouts.placements([arm], found, geometry, box, pavement_rings=[apron]), [])

    def test_large_roundabout_arrow_needs_geometry_and_an_incoming_vehicle_not_a_catalogue(self):
        angles = np.linspace(0., 2.*np.pi, 65)
        circle = 128.+65.*np.column_stack((np.cos(angles), np.sin(angles)))
        circle[-1] = circle[0]
        ring = road('ring', circle, direction=1, width=8.)
        entry = road('in', [(8., 128.), circle[32]], direction=1)
        leaving = road('out', [circle[0], (246., 128.)], direction=1)
        geometry = [ring, entry, leaving]
        self.assertFalse(islands.find(geometry))
        large = {}
        self.assertEqual(islands.ring_directions(geometry, large_sign_rings=large), {})
        self.assertEqual(large, {'ring': 1})

        def generated(rows, box=BOX, **options):
            return directions.add(FRAME, rows, box, fr, signmesh.Mesh(), roundabouts={'ring'}, data=[], **options)

        sign, = generated(geometry)
        self.assertEqual(sign['kind'], 'fr_roundabout_right')
        self.assertGreater(sign['into'][0], .95)
        self.assertGreater(sign['pos'][0], 67.)
        self.assertEqual(generated(geometry, (128., 0., 256., 256.)), [])
        self.assertEqual(generated([ring, leaving]), [])
        self.assertEqual(generated(geometry, ground=lambda x, y: 6.), [])
        shortcut = road('crosses', [(70., 80.), (180., 176.)], direction=1)
        self.assertEqual(generated([*geometry, shortcut]), [])

        points = np.concatenate([row[2] for row in geometry])
        lat, lon, _ = FRAME.enu_to_geodetic(*points.T)
        features = mapgeom.Features(
            layer='roads', ids=np.array([row[0] for row in geometry]), kind=np.full(3, mapgeom.LINE, np.uint8),
            part_off=np.arange(4), ring_off=np.arange(4), coord_off=np.cumsum([0, *(len(row[2]) for row in geometry)]),
            lonlat=np.c_[lon, lat], attrs={'class': np.full(3, 'secondary'), 'subtype': np.full(3, 'road')},
            rules={'oneway': rules([(i, 1.) for i in range(3)], 'float')},
        )
        signs = []
        with patch.dict(os.environ, {'BNE_EU_ROAD_DETAILS': 'on'}), patch.object(directions, 'nearby', return_value=[]):
            roads.build_tile(FRAME, 0, 0, [features], lambda lat, lon: np.zeros_like(lat), walks=[], props=[], signs=signs,
                             pole_profile=poleprofiles.FR_KIT, country='FR')
        native, = [r for _, records in signs for r in records if r['kind'] == 'fr_roundabout_right']
        self.assertGreater(native['pos'][0], 75.)  # The native circle has a 24 m rendered carriageway.
        self.assertGreater(native['into'][0], .95)
        np.testing.assert_allclose(native['pos'][1:], sign['pos'][1:], atol=.15)

    def test_mapped_roundabout_exit_fingerpost_can_keep_five_confirmed_registers(self):
        plan, geometry = self.roundabout_case(exit_direction=1)
        first = plan['panels'][0]
        plan['junction'] = 'roundabout'
        names = ['Béthune', 'Saint-Omer', 'Fruges', 'Fauquembergues', 'Aire sur la Lys']
        plan['panels'] = [dict(first, source='relation', names=[name], colour='white') for name in names]
        _, signs = self.place(geometry, plan=plan, roundabouts={'ring'})
        sign, = [s for s in signs if s['kind'] == 'direction-exit']
        self.assertEqual([p['names'] for p in sign['panels']], [[name.upper()] for name in names])
        self.assertFalse(sign['surveyed_position'])

        plan['panels'] = [dict(p, source='route') for p in plan['panels']]
        _, signs = self.place(geometry, plan=plan, roundabouts={'ring'})
        sign, = [s for s in signs if s['kind'] == 'direction-exit']
        self.assertEqual(len(sign['panels']), 2)

    def test_public_priority_catalogue_restores_a_connected_roundabout(self):
        plan, rows = self.roundabout_case(exit_direction=1)
        self.ways.update({'s': 4, 'e': 3, 'n': 2})
        plan['junction'] = 'roundabout'
        for panel, way in zip(plan['panels'], (2, 3, 4)):
            panel.update(way=way, route_m=1850)
        local = dict(plan, panels=[dict(plan['panels'][0], names=['Old local model'])])
        with patch.object(regionaldata, 'dataset', return_value={'cell': 2500000}), patch.object(
            regionaldata, 'cell', side_effect=lambda ds, *_: [plan] if ds == 'fr_priority' else [local]
        ):
            (source,) = directions.nearby(FRAME, BOX)
        self.assertEqual(len(source['panels']), 3)
        self.assertTrue(all(p['legacy_priority'] and 'route_m' not in p for p in source['panels']))
        self.assertTrue(all('route_m' in p for p in plan['panels']))

        mesh, records = self.place(rows, plan=source, roundabouts={'ring'})
        diagram, = [record for record in records if record['kind'] == 'roundabout-advance']
        self.assertEqual(diagram['distance_to_entry_m'], 135)
        self.assertEqual({n for p in diagram['panels'] for n in p['names']}, {'Épinal', 'Éloyes', 'Gare'})
        self.assertTrue(mesh.t)
        self.assertFalse(any('distance_km' in p for r in records for p in r['panels']))

        self.ways['n'] = 20  # a real geometric fork, but the mapped outgoing way differs
        _, records = self.place(rows, plan=source, roundabouts={'ring'})
        self.assertTrue(records)
        self.assertNotIn('ÉPINAL', {n.upper() for r in records for p in r['panels'] for n in p['names']})
        self.ways['in'] = 21
        _, (topology,) = self.place(rows, plan=source, roundabouts={'ring'})
        self.assertEqual(topology['panels'], [])

    def test_current_road_destination_wins_on_a_matching_country_road_outlet(self):
        self.plan['junction'] = 'intersection'
        north, east = self.plan['panels']
        legacy = dict(north, source='route', names=['Old estimate'])
        primary = dict(self.plan, panels=[north, east, legacy])
        self.plan['panels'] = directions._catalogue_panels('fr_priority', primary, allow_legacy_priority=True)
        mesh, records = self.place()
        self.assertTrue(mesh.t)
        labels = {n for r in records for p in r['panels'] for n in p['names']}
        self.assertIn('MONTGON', labels)
        self.assertNotIn('OLD ESTIMATE', labels)

    def test_verified_rural_turn_has_a_separate_rectangular_advance_stack(self):
        self.plan['junction'] = 'intersection'
        self.plan['panels'] = [dict(self.plan['panels'][0], source='road', names=['Freissinières'], ref='D38'),
                               dict(self.plan['panels'][1], source='route', names=['Gap', 'Embrun'], colour='white', ref='N94')]
        with patch.object(frroadmesh, 'rural_advance', wraps=frroadmesh.rural_advance) as draw:
            _, signs = self.place()
        sign, = [s for s in signs if s['kind'] == 'direction-advance']
        self.assertEqual(sign['distance_to_entry_m'], 100)
        self.assertAlmostEqual(sign['pos'][0], 50., delta=.01)
        expected = [('D 38', 'left', ['FREISSINIÈRES']), ('N 94', 'straight', ['GAP']),
                    ('N 94', 'straight', ['EMBRUN'])]
        self.assertCountEqual([(p['route'], p['turn'], p['names']) for p in sign['panels']], expected)
        colours = [(panel['colour'], names) for panel, names, *_ in draw.call_args.args[-1][0] if panel['turn'] == 'straight']
        self.assertEqual(colours, [('green', ['GAP']), ('white', ['EMBRUN'])])
        _, urban = self.place(urban_fn=lambda lat, lon: np.ones_like(lat, bool))
        self.assertFalse(any(s['kind'] == 'direction-advance' for s in urban))
        _, neighbour = self.place(box=(120., 0., 260., 256.))
        self.assertFalse(any(s['kind'] == 'direction-advance' for s in neighbour))

    def test_checked_priority_catalogue_excludes_older_route_estimates(self):
        north, east = self.plan['panels']
        checked = dict(east, checked_route=True, names=['Checked'], route_distances=[2000])
        priority = dict(self.plan, panels=[checked, east, north])
        local = dict(self.plan, panels=[east])
        with patch.object(regionaldata, 'dataset', return_value={'cell': 2500000, 'meta': {'routing': 6}}), patch.object(
            regionaldata, 'cell', side_effect=lambda ds, *_: [priority] if ds == 'fr_priority' else [local]
        ):
            (source,) = directions.nearby(FRAME, BOX)
        self.assertEqual(source['panels'], [checked, north])

    def test_roundabout_completes_other_incoming_branches_but_never_an_exit_only(self):
        plan, rows = self.roundabout_case(exit_direction=0)
        rows[2] = road('s', [(190.0, 113.0), (190.0, 60.0)], direction=1)
        rows[3] = road('e', [(205.0, 128.0), (340.0, 128.0)])
        rows[4] = road('n', [(190.0, 143.0), (190.0, 280.0)])
        entire = (0., 0., 356., 300.)
        _, inferred = self.place(rows, box=entire, plan=plan, roundabouts={'ring'})
        advance = [r for r in inferred if r['kind'] == 'roundabout-advance']
        self.assertEqual(len(advance), 3)
        self.assertEqual([r['id'] for r in advance if r['panels']], ['ring/1/roundabout'])
        self.assertFalse(any(r['id'].startswith('junction/s/') for r in inferred))
        for panel in plan['panels']:
            panel['source'] = 'road'
        _, records = self.place(rows, box=entire, plan=plan, roundabouts={'ring'})
        approaches = [r for r in records if r['kind'] == 'roundabout-advance']
        self.assertEqual(len(approaches), 3)
        self.assertEqual(sorted(r['distance_to_entry_m'] for r in approaches), [125, 125, 135])
        north = next(r for r in approaches if r['id'].startswith('junction/n/'))
        self.assertNotIn('ÉPINAL', north['name'].upper())
        self.assertIn('ÉLOYES', north['name'].upper())
        self.assertFalse(any(r['id'].startswith('junction/s/') for r in records))

    def test_short_urban_roundabout_uses_available_lead_or_omits_unsafe_approach(self):
        _, rows = self.roundabout_case(exit_direction=1)
        options = dict(data=[], town_entries=[], roundabouts={'ring'}, urban_fn=lambda lat, lon: np.ones_like(lat, bool))
        for length, speed in ((99., 80), (99., 50), (63., 80), (38., 50)):
            with self.subTest(length=length, speed=speed):
                fid, spec, line, lon = road('in', [(175. - length, 128.), (175., 128.)], direction=1)
                rows[0] = fid, spec._replace(kmh=speed), line, lon
                records = directions.add(FRAME, rows, BOX, fr, signmesh.Mesh(), **options)
                if length < 99.:
                    self.assertEqual(records, [])
                else:
                    sign, = records
                    self.assertEqual(sign['distance_to_entry_m'], 85 if speed == 50 else 90)
                    self.assertTrue(sign['geometry_only'])

    def test_compact_diagram_retains_mapped_names_on_tight_approach(self):
        plan, rows = self.roundabout_case(exit_direction=1)
        plan['panels'] = [dict(panel, source='road') for panel in plan['panels']]
        options = dict(way_ids=self.ways, data=[plan], town_entries=[], roundabouts={'ring'},
                       urban_fn=lambda lat, lon: np.ones_like(lat, bool))
        unrestricted = directions.add(FRAME, rows, BOX, fr, signmesh.Mesh(), **options)
        full, = [r for r in unrestricted if r['kind'] == 'roundabout-advance']
        self.assertTrue(full['panels'])

        check = directions.Clearance.face

        def narrow(self, point, z, facing, width, eyes, share=None):
            return width <= 2.30 and check(self, point, z, facing, width, eyes, share)

        with patch.object(directions.Clearance, 'face', narrow):
            constrained = directions.add(FRAME, rows, BOX, fr, signmesh.Mesh(), **options)
        compact, = [r for r in constrained if r['kind'] == 'roundabout-advance']
        self.assertEqual(compact['id'], full['id'])
        self.assertEqual(set(compact['branches']), set(full['branches']))
        self.assertEqual(compact['panels'], full['panels'])

    def test_unsigned_outlets_use_direct_public_names_without_overwriting_mapped_faces(self):
        plan, rows = self.roundabout_case(exit_direction=1)
        tags = {'n': {'roundabout_exit_name': 'Rue du Marché'},
                'e': {'roundabout_exit_name': 'Avenue de la Gare'},
                's': {'roundabout_exit_name': 'Rue des Écoles'}}
        options = dict(town_entries=[], roundabouts={'ring'}, route_tags=tags, way_ids=self.ways)
        mesh = signmesh.Mesh()
        unlabeled = directions.add(FRAME, rows, BOX, fr, mesh, data=[], **options)
        self.assertEqual({r['name'].upper() for r in unlabeled if r['kind'] == 'direction-exit'},
                         {'RUE DU MARCHÉ', 'AVENUE DE LA GARE', 'RUE DES ÉCOLES'})
        mapped = dict(plan, panels=[dict(plan['panels'][1], source='road')])
        named = directions.add(FRAME, rows, BOX, fr, signmesh.Mesh(), data=[mapped], **options)
        self.assertEqual({r['name'].upper() for r in named if r['kind'] == 'direction-exit'},
                         {'RUE DU MARCHÉ', 'ÉLOYES', 'RUE DES ÉCOLES'})
        tags['s']['roundabout_restricted'] = True
        open_faces = directions.add(FRAME, rows, BOX, fr, signmesh.Mesh(), data=[], **options)
        self.assertFalse(any('ÉCOLES' in r.get('name', '').upper() for r in open_faces))

    def test_outlet_name_defers_to_mapped_face_at_nearby_vertex_of_the_same_road(self):
        _, rows = self.roundabout_case(exit_direction=1)
        rows[3] = road('e', [(205., 128.), (205.74, 128.), (252., 128.)], direction=1)
        graph = directions.RoadGraph(rows, self.ways, {'ring'})
        arm = next(a for a in graph.arms(np.array([175., 128.]), .05) if a.ring and a.allows(True))
        path, closed = directions._ring_path(graph, arm)
        self.assertTrue(closed)
        outgoing = [a for a in directions._ring_legs(graph, path) if a.allows(True)]
        mapped = next(a for a in graph.arms(np.array([205.74, 128.]), .01) if a.allows(True))
        candidate = next(a for a in outgoing if graph.ids[a.part] == 'e')
        self.assertNotEqual(mapped.key, candidate.key)
        known = [(mapped, {'names': ['Éloyes'], 'source': 'road'})]
        tags = {'e': {'roundabout_exit_name': 'Avenue de la Gare'}, 's': {'roundabout_exit_name': 'Rue des Écoles'}}
        names = directions._roundabout_outlet_names(graph, path, outgoing, known, {}, tags)
        self.assertEqual([row['names'] for _, row in names], [['Rue des Écoles']])

    def test_ring_mouth_recovers_a_trimmed_fork_without_parallel_or_grade_false_matches(self):
        polygon = [(110., 110.), (130., 110.), (150., 110.), (150., 130.), (150., 150.),
                   (130., 150.), (110., 150.), (110., 130.), (110., 110.)]
        parts = [road('ring', polygon, direction=1),
                 road('trimmed', [(152., 130.), (152.55, 133.95), (157., 144.)], direction=1),
                 road('overpass', [(130., 152.), (140., 173.)], direction=1, z=2.),
                 road('parallel', [(108., 130.), (108., 123.), (108., 113.)], direction=1),
                 road('inside', [(130., 112.), (143., 128.)], direction=1),
                 road('private-service', [(130., 108.), (130., 85.)], cls='service', direction=1)]
        graph = directions.RoadGraph(parts, {}, {'ring'})
        arm = next(a for a in graph.arms(np.array([110., 110.]), .05) if a.ring and a.allows(True))
        path, closed = directions._ring_path(graph, arm)
        self.assertTrue(closed)
        exit_arm, = directions._ring_legs(graph, path)
        self.assertEqual(graph.ids[exit_arm.part], 'trimmed')
        flow, _ = graph.trimmed_mouths[exit_arm.key]
        np.testing.assert_allclose(flow[0], [150., 130., 0.])
        self.assertLess(flow[1, 1], flow[0, 1])

    def test_roundabout_advance_can_follow_an_exact_divided_entry_to_its_two_way_road(self):
        inputs = [road('entry', [(100., 100.), (126., 100.)], direction=1),
                  road('exit', [(123., 85.), (100., 100.)], direction=1),
                  road('upstream', [(100., 100.), (2., 100.)])]
        for intersecting in ([], [road('cross-street', [(100., 100.), (78., 143.)])]):
            with self.subTest(intersecting=bool(intersecting)):
                graph = directions.RoadGraph([*inputs, *intersecting], {}, ())
                arm, = graph.arms(np.array([126., 100.]), .05)
                opts = dict(reach=146., stop_at_junction=True, pass_minor_branches=True)
                original = directions._approach_line(graph, arm, **opts)
                self.assertEqual(original[-1, 0], 100.)
                traced = directions._approach_line(graph, arm, paired_exits=((1, 1),), **opts)
                self.assertEqual(traced[-1, 0], 100. if intersecting else 2.)

    def test_every_distinct_roundabout_entry_can_have_an_advance_board(self):
        arms = []
        rings = set()
        for suffix, x in (('a', 170.), ('b', 470.)):
            y = 165.
            r = 14.
            west, south, east, north = (x-r, y), (x, y-r), (x+r, y), (x, y+r)
            ring = 'ring' + suffix
            arms.append(road(ring, [west, south, east, north, west], direction=1))
            rings.add(ring)
            for side, point, stop in [('w', west, (x-140., y)), ('s', south, (x, y-147.)),
                                      ('e', east, (x+140., y)), ('n', north, (x, y+147.))]:
                arms.append(road(side + suffix, [point, stop]))
        records = directions.add(FRAME, arms, (0., 0., 638., 330.), fr, signmesh.Mesh(),
                                 data=[], town_entries=[], roundabouts=rings)
        self.assertEqual(len(records), 8)
        self.assertEqual(len({r['id'] for r in records}), 8)
        self.assertTrue(all(r['kind'] == 'roundabout-advance' and r['branches'] and not r['panels'] for r in records))

    def test_layered_roundabout_diagrams_only_face_traffic_on_their_level(self):
        west, south, east, north = (140., 160.), (160., 140.), (180., 160.), (160., 180.)
        upper = road('upper', [west, south, east], direction=1, z=6.)
        lower = road('lower', [east, north, west], direction=1, z=6.)
        approach = road('driving-entry', [(5., 160.), west], z=6.)
        fake_entry = road('underpass', [(160., 3.), south, (160., 157.)], z=0.)
        rows = [approach, fake_entry, road('out-east', [east, (250., 160.)], direction=1, z=6.),
                road('out-north', [north, (160., 250.)], direction=1, z=6.)]
        for height in (0., 6.):
            with self.subTest(ground=height):
                result = directions.add(FRAME, rows, BOX, fr, signmesh.Mesh(), data=[], town_entries=[],
                                        roundabouts={'lower', 'upper'}, context_roads=[upper, lower],
                                        ground=lambda x, y: np.full_like(x, height))
                self.assertEqual([r['kind'] for r in result], ['roundabout-advance'] if height else [])
                if height:
                    self.assertIn('/driving-entry/', result[0]['id'])

    def test_layered_roundabout_keep_right_uses_clear_same_level_island(self):
        west, south, east, north = (140., 160.), (160., 140.), (180., 160.), (160., 180.)
        parts = [road('one', [west, south, east], direction=1, z=6.),
                 road('two', [east, north, west], direction=1, z=6.)]
        approach = road('in', [(5., 160.), west], direction=1, z=6.)
        island = {'inner': {'one': 1, 'two': 1}, 'poly': np.array([west, south, east, north]),
                  'ring': None, 'round': True, 'layered': True}
        underpass = np.array([(138., 160.), (182., 160.)])
        for height, covered, expected in ((6., (), True), (0., (), False), (6., ((underpass, 20.),), False)):
            with self.subTest(height=height, covered=bool(covered)):
                result = directions.add(FRAME, [approach], BOX, fr, signmesh.Mesh(), data=[], town_entries=[],
                                        roundabouts={'one', 'two'}, context_roads=parts, layered_islands=[island],
                                        covered_routes=covered, ground=lambda x, y: np.full_like(x, height))
                self.assertEqual([r['kind'] for r in result], ['fr_roundabout_right'] if expected else [])
                if expected:
                    self.assertGreater(result[0]['into'][0], .95)
                    self.assertEqual(result[0]['pos'][2], 6.)

    def test_skew_roundabout_entry_shows_distinct_unlabelled_exits(self):
        origin = np.array([180., 125.])
        west, southeast, northeast = (-29.8, -5.7), (12.1, -21.2), (17.9, 10.6)
        outline = np.array([west, (-25., -17.), (-13., -26.), (4., -26.), southeast, (21., -.6), northeast,
                            (10., 19.), (-.2, 23.4), (-11.8, 22.7), (-25., 13.), (-30., .5), west])
        roads = [road('ring', outline + origin, direction=1),
                 road('west', np.array([(-155., 65.), (-63., 23.), (-36.2, 5.4), west]) + origin, direction=1),
                 road('north-road', np.array([northeast, (16.6, 24.8), (18.1, 31.7)]) + origin, direction=1),
                 road('east-road', np.array([southeast, (20.8, -22.), (101.3, -51.6)]) + origin, direction=1)]
        for tags in ({}, {'east-road': {'name': 'Allées Marines'}}):
            with self.subTest(tags=tags):
                records = directions.add(FRAME, roads, (0., 0., 290., 256.), fr, signmesh.Mesh(), data=[],
                                         town_entries=[], roundabouts={'ring'}, route_tags=tags)
                record, = [r for r in records if r['kind'] == 'roundabout-advance']
                self.assertEqual(set(record['branches']), {'left', 'straight'})
                self.assertEqual([(panel['turn'], panel['names'][0].casefold()) for panel in record['panels']],
                                 [('straight', 'allées marines')] if tags else [])

    def test_roundabout_deduplicates_mapped_and_inferred_faces_on_the_same_approach(self):
        plan, rows = self.roundabout_case(exit_direction=1)
        mapped = dict(plan, id='mapped', panels=[dict(panel, source='relation') for panel in plan['panels']])
        records = directions.add(FRAME, rows, BOX, fr, signmesh.Mesh(), way_ids=self.ways,
                                 data=[plan, mapped], roundabouts={'ring'})
        approach, = [r for r in records if r['kind'] in ('direction', 'roundabout-advance')]
        self.assertEqual(approach['id'], 'mapped/roundabout')
        self.assertEqual(approach['distance_to_entry_m'], 135)
        self.assertTrue(all(panel['source'] == 'relation' for panel in approach['panels']))
        self.assertTrue(any(r['kind'] == 'direction-exit' for r in records))

    def test_roundabout_short_alias_keeps_the_mapped_board_on_the_complete_approach(self):
        plan, rows = self.roundabout_case(exit_direction=1)
        rows.append(road('clipped-in', [(104., 128.30), (174.2, 128.30)], direction=1))
        self.ways['clipped-in'] = 10
        mapped = dict(plan, id='mapped', panels=[dict(panel, source='relation') for panel in plan['panels']])
        options = dict(way_ids=self.ways, data=[mapped], roundabouts={'ring'},
                       urban_fn=lambda lat, lon: np.ones_like(lat, bool))
        for geometry in (rows, rows[::-1]):
            with self.subTest(reverse=geometry is not rows):
                records = directions.add(FRAME, geometry, BOX, fr, signmesh.Mesh(), **options)
                approach, = [r for r in records if r['kind'] == 'roundabout-advance']
                self.assertEqual(approach['id'], 'mapped/roundabout')
                self.assertEqual(approach['source'], 'relation')
                self.assertEqual(approach['distance_to_entry_m'], 135)
                self.assertTrue(any(r['kind'] == 'direction-exit' for r in records))

    def test_roundabout_groups_three_same_direction_lanes_but_keeps_slip_and_opposing_entries(self):
        roads_at_mouth = [road(f'lane{i}', [(25., y), (175., y)], direction=1, width=3.2)
                          for i, y in enumerate((128., 131.15, 134.3))]
        roads_at_mouth.extend((road('slip', [(25., 126.), (175., 126.)], direction=1, width=3.2, link=True),
                               road('opposing', [(175., 128.), (305., 128.)], direction=-1, width=3.2),
                               road('upper', [(25., 128.), (175., 128.)], direction=1, width=3.2, z=6.)))
        graph = directions.RoadGraph(roads_at_mouth, {}, ())
        arms = [a for a in graph.arms(np.array([175., 130.]), 8.) if a.allows(False)]
        sites = [directions.Site({'id': graph.ids[a.part]}, a, [], True, ring_key=frozenset({99})) for a in arms]
        for ordered in (sites, sites[::-1]):
            records = directions._one_diagram_per_approach(graph, ordered)
            self.assertEqual({site.plan['id'] for site in records}, {'lane0', 'slip', 'opposing', 'upper'})
            chosen = next(site for site in records if site.plan['id'] == 'lane0')
            self.assertEqual(graph.ids[chosen.approach.part], 'lane0')

    def test_roundabout_board_measures_the_connected_bend_at_135_m(self):
        plan, rows = self.roundabout_case(exit_direction=1)
        rows[0] = road('in', [(120., 128.), (175., 128.)])
        rows.append(road('upstream', [(15., 151.), (65., 151.), (120., 128.)]))
        _, records = self.place(rows, plan=plan, roundabouts={'ring'},
                                urban_fn=lambda lat, lon: np.ones_like(lat, bool))
        board, = [r for r in records if r['kind'] == 'roundabout-advance']
        line = np.array([(175., 128.), (120., 128.), (65., 151.), (15., 151.)])
        self.assertEqual(board['distance_to_entry_m'], 135)
        self.assertAlmostEqual(furniture._project(line, np.array([board['pos'][:2]]))[0], 135., places=2)

    def test_reviewed_roundabout_site_keeps_its_lateral_offset_at_exactly_100_m(self):
        plan, rows = self.roundabout_case(exit_direction=1)
        plan.update(junction='roundabout', reviewed=True, advance_site=coordinate(75.3, 121.), advance_only=True)
        self.ways.update(n=4, e=5, s=6)
        for panel, way in zip(plan['panels'], (4, 5, 6)):
            panel.update(source='reviewed', way=way)
        _, records = self.place(rows, plan=plan, roundabouts={'ring'})
        board, = [r for r in records if r['kind'] == 'roundabout-advance']
        self.assertEqual(board['id'], 'ring/1/roundabout')
        self.assertAlmostEqual(board['pos'][0], 75., places=5)
        self.assertAlmostEqual(board['pos'][1], 121., places=1)
        self.assertEqual(board['distance_to_entry_m'], 100)

    def test_urban_roundabout_tries_a_second_shoulder_station(self):
        plan, rows = self.roundabout_case(exit_direction=1)
        original = directions.Clearance.face

        def clear(self, point, *args, **kwargs):
            return abs(point[0] - 40.) > .5 and original(self, point, *args, **kwargs)

        with patch.object(directions.Clearance, 'face', clear):
            _, records = self.place(rows, plan=plan, roundabouts={'ring'},
                                    urban_fn=lambda lat, lon: np.ones_like(lat, bool))
        self.assertTrue(records)
        board, = [r for r in records if r['kind'] == 'roundabout-advance']
        self.assertEqual(board['distance_to_entry_m'], 140)
        self.assertTrue(board['panels'])

    def test_roundabout_owner_is_stable_across_a_tile_seam_with_different_legend_widths(self):
        plan, rows = self.roundabout_case(exit_direction=1)
        panels = [dict(panel, source='relation') for panel in plan['panels']]
        panels[0]['names'] = ['Saint-Michel-Chef-Chef Centre et Parc Municipal']
        mapped = dict(plan, id='mapped', panels=panels)
        signs = []
        for box, data in (((0., 0., 256., 122.1), [mapped]), ((0., 122.1, 256., 256.), [])):
            records = directions.add(FRAME, rows, box, fr, signmesh.Mesh(), way_ids=self.ways, data=data,
                                     roundabouts={'ring'}, urban_fn=lambda lat, lon: np.ones_like(lat, bool))
            signs.extend(r for r in records if r['kind'] == 'roundabout-advance')
        advance, = signs
        self.assertEqual(advance['distance_to_entry_m'], 135)

    def test_roundabout_with_obstructed_station_retries_before_shortening(self):
        plan, rows = self.roundabout_case(exit_direction=1)
        clearance = directions.Clearance.face

        def clear(self, point, *args, **kwargs):
            return abs(point[0] - 40.) > .5 and clearance(self, point, *args, **kwargs)

        with patch.object(directions.Clearance, 'face', clear):
            _, records = self.place(rows, plan=plan, roundabouts={'ring'})
        self.assertTrue(records)
        board, = [r for r in records if r['kind'] == 'roundabout-advance']
        self.assertEqual(board['distance_to_entry_m'], 140)
        self.assertTrue(board['panels'])

    def test_mapped_mini_roundabout_uses_one_100_m_diagram(self):
        plan = dict(self.plan, junction='mini')
        _, (approach,) = self.place(plan=plan)
        self.assertEqual(approach['kind'], 'roundabout-advance')
        self.assertEqual(approach['distance_to_entry_m'], 100)
        self.assertAlmostEqual(approach['pos'][0], 50.0, delta=.1)
        self.assertEqual({p['turn'] for p in approach['panels']}, {'left', 'straight'})

    def test_a_one_way_approach_can_use_the_left_shoulder_at_135_m(self):
        plan, rows = self.roundabout_case(exit_direction=1)
        two_way = rows[0]
        rows[0] = road('in', two_way[2][:, :2], direction=1)
        clearance = directions.Clearance.face

        def clear(self, point, *args, **kwargs):
            return point[1] > 128. and clearance(self, point, *args, **kwargs)

        with patch.object(directions.Clearance, 'face', clear):
            _, records = self.place(rows, plan=plan, roundabouts={'ring'})
            sign, = [r for r in records if r['kind'] == 'roundabout-advance']
            self.assertEqual(sign['distance_to_entry_m'], 135)
            self.assertGreater(sign['pos'][1], 128.)
            rows[0] = two_way
            _, records = self.place(rows, plan=plan, roundabouts={'ring'})
            self.assertFalse(any(r['kind'] == 'roundabout-advance' for r in records))

    def test_display_keeps_estimated_distances_aligned_with_regional_names(self):
        panel = {'source': 'route', 'names': ['Haguenau', 'Saudoy'], 'route_distances': [18_000, 0]}
        self.assertEqual(directions._display(panel, False, '')['display_distance'], ['18', ''])
        self.assertEqual(directions._display(panel, True, '')['display_distance'], ['', ''])

    def test_roundabout_without_a_plan_can_follow_a_labelled_continuation(self):
        _, rows = self.roundabout_case(exit_direction=0)
        rows.append(road('out', [(252., 128.), (319., 128.)]))
        plan = {
            'id': 'downstream',
            'at': coordinate(252., 128.),
            'in': coordinate(232., 128.),
            'way': 3,
            'panels': [{'source': 'road', 'out': coordinate(275., 128.), 'names': ['Éloyes']}],
        }
        _, records = self.place(rows, plan=plan, roundabouts={'ring'})
        exit_sign = next(r for r in records if r['id'].startswith('exit/e/'))
        self.assertEqual(exit_sign['panels'][0]['names'], ['ÉLOYES'])
        self.assertIn(exit_sign['panels'][0]['turn'], ('left', 'right'))
        rows[-1] = road('out', [(252., 128.), (319., 128.)], direction=-1)
        _, records = self.place(rows, plan=plan, roundabouts={'ring'})
        self.assertFalse(any(r['id'].startswith('exit/e/') for r in records))

    def test_roundabout_network_supplements_an_untagged_circle(self):
        _, rows = self.roundabout_case(exit_direction=1)
        rows[2] = road('s', [(190., 113.), (190., 60.)], 'motorway', 1, link=True)
        rows[3] = road('e', [(205., 128.), (252., 128.)], 'trunk', 1)
        rows.append(road('m', [(190., 60.), (190., -100.)], 'motorway', 1))
        tags = {'m': {'ref': 'A 75;E 11'}, 'e': {'ref': 'D 301', 'expressway': True}, 'n': {'ref': 'D 42'}}
        mesh = signmesh.Mesh()
        records = directions.add(FRAME, rows, BOX, fr, mesh, data=[], roundabouts={'ring'}, route_tags=tags)
        board, = [record for record in records if record['kind'] == 'roundabout-advance']
        self.assertEqual(board['kind'], 'roundabout-advance')
        self.assertEqual({p['turn']: p['names'] for p in board['panels']},
                         {'left': ['D 42'], 'straight': ['D 301'], 'right': ['A75', 'E 11']})
        exits = [record['panels'][0] for record in records if record['kind'] == 'direction-exit']
        self.assertEqual([(p['names'], p.get('colour'), p.get('symbol')) for p in exits],
                         [(['A75'], 'blue', 'motorway'), (['D 301'], None, None), (['D 42'], None, None)])
        self.assertIn(signmesh.print_ink(signmesh.BLUE), mesh.tm)

    def test_roundabout_network_requires_a_drivable_outlet(self):
        _, rows = self.roundabout_case(exit_direction=1)
        tags = {'e': {'ref': 'D 301', 'expressway': True}}
        mesh = signmesh.Mesh()
        options = dict(data=[], roundabouts={'ring'}, route_tags=tags)
        boards = directions.add(FRAME, rows, BOX, fr, mesh, **options)
        self.assertEqual({r['kind']: r['name'] for r in boards},
                         {'direction-exit': 'D 301', 'roundabout-advance': 'D 301'})
        self.assertNotIn(signmesh.print_ink(signmesh.BLUE), mesh.tm)

        for direction, z in ((-1, 0.), (1, 6.)):
            rows[3] = road('e', [(205., 128.), (252., 128.)], 'trunk', direction, z=z)
            topology, = directions.add(FRAME, rows, BOX, fr, signmesh.Mesh(), **options)
            self.assertEqual(topology['panels'], [])
            self.assertEqual(set(topology['branches']), {'left', 'right'})

    def test_urban_feeder_motorway_legend_requires_the_exact_signed_direction(self):
        _, rows = self.roundabout_case(exit_direction=1)
        rows[3] = road('e', [(205., 128.), (252., 128.)], 'primary', 0)
        route_info = {'e': {'motorway_destinations': {1: ('A63',), -1: ('A64',)}}}
        graph = directions.RoadGraph(rows, {}, {'ring'}, route_info)
        outlet = next(arm for arm in graph.arms(np.array([205., 128.]), .1) if graph.ids[arm.part] == 'e')
        label = directions._network_panel(FRAME, graph, outlet, route_info)
        self.assertEqual((label['names'], label['symbol']), (['A63'], 'motorway'))
        route_info['e']['motorway_destinations'].pop(1)
        self.assertIsNone(directions._network_panel(FRAME, graph, outlet, route_info))

    def test_roundabout_adds_a_verified_motorway_to_the_existing_signed_exit(self):
        plan, rows = self.roundabout_case(exit_direction=1)
        plan['junction'] = 'roundabout'
        plan['panels'][2].update(source='road', names=['TOUTES DIRECTIONS', 'Gare'], colour='green')
        rows[2] = road('s', [(190., 113.), (190., 60.)], 'motorway', 1, link=True)
        tags = {'s': {'linked_route': {'kind': 'motorway', 'ref': 'A16;A26'}}}
        _, records = self.place(rows, plan=plan, roundabouts={'ring'}, route_tags=tags)
        board, = [r for r in records if r['kind'] == 'roundabout-advance']
        turns = {p['turn']: p for p in board['panels']}
        self.assertEqual(turns['left']['names'], ['Épinal'])
        self.assertEqual(turns['straight']['names'], ['Éloyes'])
        self.assertEqual(turns['right']['names'], ['A16-A26', 'TOUTES DIRECTIONS', 'Gare'])
        self.assertEqual([(r['colour'], r['symbol']) for r in turns['right']['registers']],
                         [('blue', 'motorway'), ('green', 'motorway'), ('green', '')])

        rows[2] = road('s', [(190., 113.), (190., 60.)], 'motorway', -1, link=True)
        _, records = self.place(rows, plan=plan, roundabouts={'ring'}, route_tags=tags)
        self.assertFalse(any('A16-A26' in r.get('name', '') for r in records))

    def test_urban_exit_arrow_combines_motorway_and_green_city_without_recolouring_mapped_white(self):
        plan, rows = self.roundabout_case(exit_direction=1)
        plan['junction'] = 'roundabout'
        ramp = plan['panels'][2]
        ramp.update(source='route', names=['Clermont-Ferrand', 'Gare'])
        plan['panels'].append(dict(ramp, source='road', names=['Lyon'], colour='white'))
        rows[2] = road('s', [(190., 113.), (190., 60.)], 'motorway', 1, link=True)
        options = dict(roundabouts={'ring'}, route_tags={'s': {'linked_route': {'kind': 'motorway', 'ref': 'A71'}}},
                       urban_fn=lambda lat, lon: np.ones_like(lat, bool))
        _, records = self.place(rows, plan=plan, **options)
        sign, = [r for r in records if r['kind'] == 'direction-exit' and r['id'].startswith('exit/s/')]
        self.assertEqual([(p['names'], p.get('colour', 'white')) for p in sign['panels']],
                         [(['A71'], 'blue'), (['CLERMONT-FERRAND'], 'green'), (['LYON'], 'white')])
        self.assertEqual(len({p['turn'] for p in sign['panels']}), 1)

        ramp.update(source='road', names=['A 71'], colour='blue', symbol='motorway')
        _, records = self.place(rows, plan=plan, **options)
        sign, = [r for r in records if r['kind'] == 'direction-exit' and r['id'].startswith('exit/s/')]
        blue, = [p for p in sign['panels'] if p.get('colour') == 'blue']
        self.assertEqual((blue['names'], blue['source']), (['A 71'], 'road'))

    def test_urban_junction_position_arrow_keeps_explicit_motorway_access_in_the_signed_direction(self):
        self.plan['panels'][0].update(source='road', names=['Clermont-Ferrand', 'Gare'])
        tags = {'n': {'motorway_destinations': {1: ('A71',), -1: ('A75',)}}}
        _, (sign,) = self.place(route_tags=tags, urban_fn=lambda lat, lon: np.ones_like(lat, bool))
        self.assertEqual([(p['names'], p['turn'], p.get('colour', 'white')) for p in sign['panels']],
                         [(['A71'], 'left', 'blue'), (['CLERMONT-FERRAND'], 'left', 'green'),
                          (['GARE'], 'left', 'white')])

    def test_mapped_register_colours_are_preserved_on_a_position_arrow(self):
        plan, rows = self.roundabout_case(exit_direction=1)
        plan['junction'] = 'roundabout'
        panel = plan['panels'][2]
        colours = {'A 719': 'blue', 'Riom': 'green', 'Clermont-Ferrand': 'green',
                   'Vichy': 'green', 'Bègues': 'white', 'Ébreuil': 'white'}
        panel.update(source='road', names=list(colours), colours_by_name=colours)
        _, records = self.place(rows, plan=plan, roundabouts={'ring'})
        sign, = [r for r in records if r['kind'] == 'direction-exit' and r['id'].startswith('exit/s/')]
        actual = {name: p.get('colour', 'white') for p in sign['panels'] for name in p['names']}
        self.assertEqual(actual, {name.upper(): paint for name, paint in colours.items()})
        self.assertEqual(sign['panels'][0]['symbol'], 'motorway')

    def test_a_wider_motorway_arrow_preserves_the_named_position_board_tile_owner(self):
        plan, rows = self.roundabout_case(exit_direction=1)
        plan['junction'] = 'roundabout'
        plan['panels'] = [dict(plan['panels'][2], source='road', names=['Gare'], colour='white')]
        rows[2] = road('s', [(190., 113.), (190., 60.)], 'motorway', 1, link=True)
        boxes = [(0., 0., 185.4, 256.), (185.4, 0., 256., 256.)]
        tags = {'s': {'linked_route': {'kind': 'motorway', 'ref': 'A16;A26;A71;A75'}}}
        options = dict(roundabouts={'ring'}, urban_fn=lambda lat, lon: np.ones_like(lat, bool))

        def exits(route_tags):
            return [(index, record) for index, box in enumerate(boxes)
                    for record in self.place(rows, box, plan, route_tags=route_tags, **options)[1]
                    if record['kind'] == 'direction-exit']

        (before_owner, before), = exits({})
        (after_owner, after), = exits(tags)
        self.assertEqual((before_owner, before['id']), (after_owner, after['id']))
        self.assertIn('A16-A26-A71-A75', after['name'])

    def test_roundabout_uses_the_existing_board_if_the_extra_panels_exceed_clearance(self):
        plan, rows = self.roundabout_case(exit_direction=1)
        rows[2] = road('s', [(190., 113.), (190., 60.)], 'motorway', 1, link=True)
        tags = {'s': {'linked_route': {'kind': 'motorway', 'ref': 'A16;A26'}}}
        position = directions._position
        widths = []

        def place(*args, **opts):
            if opts.get('advance') and opts.get('owner_width') is not None:
                widths.append((args[4], opts['owner_width']))
                if args[4] > opts['owner_width']:
                    return None
            return position(*args, **opts)

        with patch.object(directions, '_position', side_effect=place):
            _, records = self.place(rows, plan=plan, roundabouts={'ring'}, route_tags=tags)
        board, = [r for r in records if r['kind'] == 'roundabout-advance']
        self.assertEqual({name for p in board['panels'] for name in p['names']}, {'Épinal', 'Éloyes', 'Gare'})
        self.assertEqual(len(widths), 2)
        self.assertGreater(widths[0][0], widths[0][1])
        self.assertEqual(widths[1][0], widths[1][1])

    def test_roundabout_recovers_a_missing_mainline_number_from_the_exact_link(self):
        plan, rows = self.roundabout_case(exit_direction=1)
        rows[2] = road('s', [(190., 113.), (190., 60.)], 'motorway', 1, link=True)
        rows.append(road('m', [(190., 60.), (190., -100.)], 'motorway', 1))
        tags = {'s': {'linked_route': {'kind': 'motorway', 'ref': 'A 630', 'way': 20}}, 'm': {'ref': ''}}

        def right_labels(way):
            self.ways['m'] = way
            _, records = self.place(rows, plan=plan, roundabouts={'ring'}, route_tags=tags)
            board, = [r for r in records if r['kind'] == 'roundabout-advance']
            return next(p['names'] for p in board['panels'] if p['turn'] == 'right')

        self.assertCountEqual(right_labels(20), ['A630', 'Gare'])
        self.assertCountEqual(right_labels(21), ['AUTOROUTE', 'Gare'])

    def test_existing_rural_stack_adds_a_connected_route_and_tourist_arrow(self):
        import frscenery_signs

        plan = dict(self.plan, panels=[dict(self.plan['panels'][0], names=['Montgon', 'Musée du Canal']),
                                       self.plan['panels'][1]])
        motorway = road('m', [(150., 238.), (150., 350.)], 'motorway', 1)
        rows = [self.incoming, self.north, self.east, motorway]
        mesh, records = self.place(rows, plan=plan, route_tags={'m': {'ref': 'A 75'}})
        stack = next(record for record in records if record['id'] == plan['id'] and record['kind'] == 'direction')
        self.assertEqual(stack['route'], 'D 25')
        self.assertEqual([name for panel in stack['panels'] for name in panel['names']],
                         ['A75', 'MONTGON', 'Musée du Canal'])
        self.assertIn(signmesh.BLUE, mesh.tm)
        self.assertIn(mesh.materials.index(frscenery_signs.BROWN), mesh.tm)

    @staticmethod
    def entry(x, y, name, way, direction):
        lat, lon, _ = FRAME.enu_to_geodetic(x, y, 0.)
        return dict(lat=lat, lon=lon, name=name, way=way, direction=direction, kind='begin')

    def test_unlisted_rural_junction_recovers_straight_names_in_both_driving_directions(self):
        roads = [self.incoming, self.north, road('e', [(150., 120.), (305., 120.)])]
        entries = [self.entry(77., 120., 'Valmont', 1, 'E'), self.entry(240., 120., 'Montbois', 3, 'W')]
        records = directions.add(FRAME, roads, BOX, fr, signmesh.Mesh(), self.ways, data=[], town_entries=entries)
        boards = [r for r in records if r['kind'] == 'direction-advance']
        self.assertEqual(len(boards), 2)
        self.assertCountEqual([(p['turn'], p['names'][0]) for r in boards for p in r['panels']],
                              [('straight', 'MONTBOIS'), ('straight', 'VALMONT')])
        self.assertTrue(all(r['distance_to_entry_m'] == 100 for r in boards))
        self.assertTrue(any(r['into'][0] < -.95 for r in boards))
        self.assertTrue(any(r['into'][0] > .95 for r in boards))

    def test_partial_rural_stack_keeps_signed_names_and_fills_only_the_missing_branch(self):
        plan = dict(self.plan, junction='intersection', panels=self.plan['panels'][:1])
        entries = [self.entry(225., 120., 'Semuy', 3, 'W'), self.entry(150., 196., 'Other place', 2, 'S')]
        _, records = self.place(plan=plan, town_entries=entries)
        stack = next(r for r in records if r['kind'] == 'direction-advance' and r['id'].startswith(plan['id']))
        names = [n for p in stack['panels'] for n in p['names']]
        self.assertCountEqual(names, ['MONTGON', 'LE CHESNE', 'SEMUY'])
        _, reviewed = self.place(plan=dict(plan, reviewed=True), town_entries=entries)
        self.assertNotIn('SEMUY', {n for r in reviewed if r['id'].startswith(plan['id'])
                                    for p in r['panels'] for n in p['names']})

        def narrow(*args, **opts):
            previous = opts.get('owner_width')
            if previous is not None and args[4] > previous:
                return None
            return mount(*args, **opts)

        mount = directions._position
        entries = [self.entry(225., 120., 'Montbois-les-Jardins', 3, 'W')]
        with patch.object(directions, '_position', side_effect=narrow):
            _, cramped = self.place(plan=plan, town_entries=entries)
        board = next(r for r in cramped if r['kind'] == 'direction-advance')
        self.assertEqual([n for p in board['panels'] for n in p['names']], ['MONTGON', 'LE CHESNE'])

    def test_roundabout_single_verified_town_gets_a_diagram_and_exit_legend(self):
        _, rows = self.roundabout_case(exit_direction=1)
        options = dict(data=[], roundabouts={'ring'}, town_entries=[self.entry(238., 128., 'Altwiller', 3, 'W')])
        boards = directions.add(FRAME, rows, BOX, fr, signmesh.Mesh(), self.ways, **options)
        advance, = [r for r in boards if r['kind'] == 'roundabout-advance']
        self.assertEqual([(p['turn'], p['names']) for p in advance['panels']], [('straight', ['Altwiller'])])
        exit_board, = [r for r in boards if r['kind'] == 'direction-exit']
        self.assertEqual(exit_board['panels'][0]['names'], ['ALTWILLER'])
        # A nearby entry on a different OSM way or for the opposite direction
        # cannot supply a name even if it projects onto the same geometry.
        for way, heading in ((99, 'W'), (3, 'E')):
            rejected = dict(options, town_entries=[self.entry(238., 128., 'Altwiller', way, heading)])
            topology, = directions.add(FRAME, rows, BOX, fr, signmesh.Mesh(), self.ways, **rejected)
            self.assertEqual(topology['panels'], [])

    def test_corsican_territorial_ref_is_a_verified_numbered_outlet(self):
        self.assertEqual(directions._route_refs('E 25;T20'), (('E', '25'), ('T', '20')))
        self.assertEqual(directions._network_legend('secondary', 'E 25;T20')[1], 'T 20')


class SplitExitTest(unittest.TestCase):
    def test_follows_split_parts_and_continues_after_obstructed_gore(self):
        rows = [
            road('in', [(0.0, 130.0), (30.0, 130.0)], 'motorway', 1),
            road('a', [(30.0, 130.0), (58.0, 130.0)], 'motorway', 1),
            road('b', [(58.0, 130.0), (243.0, 130.0)], 'motorway', 1),
            road('first', [(30.0, 130.0), (48.0, 125.5)], 'motorway', 1, width=4.0, link=True),
            road(
                'second',
                [(48.0, 125.5), (145.0, 99.0), (220.0, 86.0)],
                'motorway',
                1,
                width=4.0,
                link=True,
            ),
        ]
        (early,) = frgore.place(FRAME, rows, BOX, fr)
        x, y = early[1:3]
        obstruction = signplacement.Context(
            [[(x - 2, y - 2), (x + 6, y - 2), (x + 6, y + 2), (x - 2, y + 2)]]
        )
        (late,) = frgore.place(FRAME, rows, BOX, fr, obstacles=obstruction)
        self.assertGreater(late[1], x + 6.0)


if __name__ == '__main__':
    unittest.main()
