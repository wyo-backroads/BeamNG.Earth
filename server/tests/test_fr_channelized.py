"""Public-road decisions absent from the static French sign inventories."""
import unittest
from types import SimpleNamespace

import numpy as np

import frlocaldirections as local
import frrouteinfo
import geodesy
import roads
import signmesh


FRAME = geodesy.EnuFrame(49.48723, .21570)
BOX = (-220., -220., 220., 220.)


def road(fid, pts, cls='tertiary', *, z=0., link=False, direction=1):
    spec = roads.Spec(6., 'paved', True, cls, bool(direction), dir=direction, kmh=50, link=link, lanes=2)
    return fid, spec, np.c_[pts, np.full(len(pts), z)], FRAME.lon0


def run(rows, tags, box=BOX, french=True):
    mesh, report = signmesh.Mesh(), []
    records = local.add(FRAME, rows, box, lambda *_: french, mesh, data=[], route_tags=tags,
                        town_entries=[], diagnostics=report)
    return records, report, mesh


class TestChannelizedDirections(unittest.TestCase):
    def setUp(self):
        self.rows = [road('in', [(-170, 0), (0, 0)]),
                     road('direct', [(0, 0), (200, 0)]),
                     road('split', [(0, 0), (35, -5), (80, -36)], link=True),
                     road('port', [(80, -36), (150, -170)], 'secondary')]
        self.tags = {'direct': {'ref': 'D 4'}, 'port': {'name': 'Route du Port'}}

    def test_shallow_branch_reaches_a_named_road_without_a_town_or_catalogue(self):
        boards, audit, mesh = run(self.rows, self.tags)
        self.assertTrue(mesh.tm)
        self.assertEqual(len(boards), 1)
        self.assertEqual(audit[0]['junction'], 'channelized')
        self.assertEqual(audit[0]['emitted'], boards)
        self.assertEqual({p['turn']: p['names'][0] for p in boards[0]['panels']},
                         {'straight': 'D 4', 'right': 'ROUTE DU PORT'})
        self.assertGreater(boards[0]['into'][0], .8)
        self.assertFalse(run(self.rows, self.tags, french=False)[0])
        self.assertEqual(sum((run(self.rows, self.tags, b)[0] for b in
                              [(-220., -220., -2., 220.), (-2., -220., 220., 220.)]), []), boards)

    def test_no_guidance_through_an_undrivable_branch(self):
        for term in (road('port', [(80, -36), (150, -170)], z=8),
                     road('port', [(80, -36), (150, -170)], direction=-1)):
            boards, audit, _ = run([*self.rows[:3], term], self.tags)
            self.assertFalse(boards)
            self.assertIn('destination', audit[0]['reason'])
        self.assertFalse(run(self.rows, {**self.tags, 'split': {'roundabout_restricted': True}})[0])

    def test_five_arms_do_not_collapse_into_a_four_arm_limit(self):
        rows = [self.rows[0], self.rows[1], road('n', [(0, 0), (0, 180)]),
                road('s', [(0, 0), (0, -180)]), road('oneway_in', [(140, 170), (0, 0)])]
        boards, report, mesh = run(rows, {'n': {'name': 'Quai Nord'}, 's': {'name': 'Quai Sud'}, **self.tags})
        self.assertTrue(mesh.tm)
        incoming = next(r for r in report if r['incoming']['fid'] == 'in')
        self.assertEqual({b['turn'] for b in incoming['branches']}, {'left', 'right', 'straight'})
        self.assertEqual(len(incoming['emitted'][0]['panels']), 3)
        self.assertNotIn('oneway_in', {b['fid'] for b in incoming['branches']})

    def test_directed_lane_destinations_require_the_matching_approach(self):
        attrs = {'osm_turn_lanes': ['through|right'], 'osm_destination_lanes': ['Centre|Docks']}
        source = {'in': (SimpleNamespace(attrs=attrs), 0, self.rows[0][1])}
        mapped = frrouteinfo.collect(source, source, {}, roundabout_names=True)
        boards, report, _ = run(self.rows, dict(self.tags, **mapped))
        self.assertEqual({b['turn']: b['lanes'] for b in report[0]['branches']}, {'straight': [1], 'right': [2]})
        self.assertEqual({p['turn']: p['names'][0] for p in boards[0]['panels']},
                         {'straight': 'CENTRE', 'right': 'DOCKS'})

    def test_ambiguous_or_private_intersection_remains_unsigned(self):
        boards, audit, _ = run(self.rows, {'in': {'name': 'Rue des Docks'}})
        self.assertFalse(boards)
        self.assertEqual(audit[0]['reason'], 'missing_destination')
        self.assertFalse(run(self.rows, {**self.tags, 'in': {'roundabout_restricted': True}})[0])

    def test_existing_priority_fork_assigns_shallow_exit_and_renders_crossroads_diagram(self):
        rows = [(fid, spec._replace(urban=False, cls='secondary', kmh=70), line, lon)
                for fid, spec, line, lon in self.rows]
        def at(x, y):
            lat, lon, _ = FRAME.enu_to_geodetic(x, y, 0.)
            return [round(lon * 1e7), round(lat * 1e7)]

        plan = dict(id='priority/approach', at=at(0., 0.), way=1, junction='intersection',
                    panels=[dict(source='route', names=['Centre'], way=2, out=at(100., 0.), legacy_priority=True),
                            dict(source='route', names=['Docks'], way=3, out=at(35., -5.), legacy_priority=True)])
        plan['in'] = at(-100., 0.)
        mesh, diagnostics = signmesh.Mesh(), []
        records = local.add(FRAME, rows, BOX, lambda *_: True, mesh, data=[plan], route_tags=self.tags,
                            town_entries=[], way_ids={'in': 1, 'direct': 2, 'split': 3}, diagnostics=diagnostics)
        self.assertTrue(mesh.tm)
        self.assertEqual(len(records), 2)
        board = next(r for r in records if r['kind'] == 'direction-advance')
        self.assertEqual(board['family'], 'D42a')
        self.assertEqual(board['distance_to_entry_m'], 88)
        for r in records:
            self.assertEqual({p['turn']: p['names'][0].upper() for p in r['panels']},
                             {'straight': 'CENTRE', 'right': 'DOCKS'})

    def test_densified_merge_vertices_are_not_legal_forks(self):
        rows = [road('a', [(-100., 0.), (-.3, 0.), (0., 0.)]),
                road('b', [(-50., -20.), (-.4, -.3), (0., 0.)]),
                road('c', [(0., 0.), (.5, 0.), (100., 0.)])]
        _, report, _ = run(rows, {k: {'name': k} for k in ('a', 'b', 'c')})
        self.assertEqual(report, [])

    def test_common_route_qualified_only_after_the_split(self):
        rows = [self.rows[0], self.rows[1], self.rows[2], road('neck', [(80, -36), (82, -38)]),
                road('south', [(82, -38), (88, -140)]), road('east', [(82, -38), (195, -40)])]
        records, audit, _ = run(rows, {**self.tags, 'south': {'name': 'Quai du Port'},
                                      'east': {'name': 'Quai du Port'}})
        self.assertIn('QUAI DU PORT', records[0]['name'])
        branches = next(a for a in audit if a['incoming']['fid'] == 'neck')['branches']
        self.assertEqual({b['names'][0] for b in branches}, {'Quai du Port Est', 'Quai du Port Sud'})

    def test_short_island_channel_uses_only_a_unique_through_feeder(self):
        rows = [road('feeder', [(0., -160.), (0., -8.)]), road('merge', [(-50., -8.), (0., -8.)]),
                road('neck', [(0., -8.), (0., 0.)]), road('left', [(0., 0.), (-100., 20.)]),
                road('ahead', [(0., 0.), (0., 120.)])]
        tags = {'left': {'name': 'Port'}, 'ahead': {'name': 'Centre'}}
        records, _, _ = run(rows, tags)
        board, = [r for r in records if r['kind'] == 'direction-advance']
        self.assertEqual(board['family'], 'D42a')
        self.assertAlmostEqual(board['distance_to_entry_m'], -board['pos'][1])
        self.assertGreater(board['into'][1], .9)
        for replacement in (road('merge', [(6., -80.), (0., -8.)]),
                            road('merge', [(-50., -8.), (0., -8.)], direction=0)):
            also_turns = run([rows[0], replacement, *rows[2:]], tags)[0]
            self.assertFalse([r for r in also_turns if r['kind'] == 'direction-advance'])

    def test_batched_wear_decals_never_form_a_phantom_pavement(self):
        # The renderer draws two isolated quads. Closing the packed vertex
        # buffer instead would join opposite sides of the entire approach.
        spots = np.array([[-155., -15.], [-150., -15.], [-150., -14.], [-155., -14.],
                          [14., 4.], [15., 4.], [15., 5.], [14., 5.]])
        real = np.array([[-30., -10.], [-4., -10.], [-4., 1.], [-30., 1.]])
        wear = dict(poly=spots, wear=1, puddle=1, quads=1)
        self.assertEqual(list(roads._sign_pavement_rings([wear])), [])
        self.assertEqual([p.tolist() for p in roads._sign_pavement_rings([dict(poly=spots, quads=1)])],
                         [spots[:4].tolist(), spots[4:].tolist()])
        def signs(chunks):
            return local.add(FRAME, self.rows, BOX, lambda *_: True, signmesh.Mesh(), data=[],
                             route_tags=self.tags, town_entries=[], pavement_rings=roads._sign_pavement_rings(chunks))
        self.assertEqual(signs([wear]), signs([]))
        self.assertTrue(signs([wear]))
        self.assertNotEqual(signs([wear, dict(poly=real)]), signs([wear]))
