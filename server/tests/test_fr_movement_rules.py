"""Passenger-car movement restrictions used by the offline direction index."""
import importlib.util
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
import extract_fr_movement_rules as rules


def traffic(restriction, via, **tags):
    members = [('w', 10, 'from'), *via, ('w', 30, 'to')]
    return ('r', 121, dict(type='restriction', restriction=restriction, **tags), members)


WAYS = [(10, (9, 1)), (20, (1, 2)), (30, (2, 3)), (40, (2, 4)), (50, (5, 1))]


def build(*events, overrides=None):
    road = dict(highway='motorway', oneway='yes')
    old = [(i, path, road) for i, path in WAYS]
    rows = [('w', i, dict(road, **(overrides or {}).get(i, {})), path) for i, path in WAYS]
    return rules.MovementRules(rules.collect(old, [*rows, *events], 'fixture'))


class MovementTest(unittest.TestCase):
    def test_restriction_direction_and_exceptions(self):
        via = [('n', 2, 'via')]
        r = ('r', 123, dict(type='restriction', restriction='no_left_turn'),
             [('w', 20, 'from'), *via, ('w', 30, 'to')])
        self.assertFalse(build(r).allows(20, 2, 30))
        self.assertTrue(build(r).allows(20, 2, 40))
        self.assertTrue(build(r).allows(30, 2, 20))
        exempt = (*r[:2], dict(r[2], **{'except': 'bus;motorcar'}), r[3])
        self.assertTrue(build(exempt).allows(20, 2, 30))
        specific = (*r[:2], dict(r[2], **{'restriction:motorcar': 'only_right_turn'}), r[3])
        self.assertTrue(build(specific).allows(20, 2, 30))
        self.assertFalse(build(specific).allows(20, 2, 40))

    def test_via_way_restriction_has_origin(self):
        r = build(traffic('no_left_turn', [('w', 20, 'via')]))
        self.assertTrue(r.allows(10, 1, 20))
        self.assertFalse(r.allows(20, 2, 30, (10, 20)))
        self.assertFalse(r.allows(20, 2, 30, (10,)))
        self.assertTrue(r.allows(20, 2, 30, (50, 20)))
        self.assertTrue(r.allows(20, 2, 40, (10, 20)))
        only = build(traffic('only_straight_on', [('w', 20, 'via')]))
        self.assertTrue(only.allows(10, 1, 20))
        self.assertFalse(only.allows(10, 1, 50))
        self.assertFalse(only.allows(20, 2, 40, (10, 20)))

    def test_motorcar_access_and_revisions(self):
        data = build(('n', 1, {'barrier': 'gate', 'motorcar': 'yes'}),
                     ('n', 2, {'barrier': 'bollard'}),
                     overrides={10: {'access': 'private', 'motorcar': 'yes'},
                                30: {'motor_vehicle': 'destination'},
                                40: {'motorcar:conditional': 'no @ (Fr)'},
                                50: {'oneway': '-1'}})
        self.assertTrue(data.allows(10, 1, 20))
        self.assertFalse(data.allows(20, 2, 30))
        self.assertEqual({30, 40, 50}, data.blocked)
        self.assertEqual({2}, data.barriers)

    def test_sign_roles_and_directional_tags_retained(self):
        relation = ['r', 57, {'type': 'destination_sign', 'destination': 'Cité',
                             'destination:symbol': 'airport'},
                    [('w', 20, 'from'), ('n', 2, 'intersection'), ('w', 30, 'to')]]
        data = build(relation, overrides={30: {'destination:lanes:forward': 'A|B'}})
        self.assertEqual(data.signs[0][1:], relation[2:])
        self.assertEqual(data.ways[30]['destination:lanes:forward'], 'A|B')

    def test_changed_or_removed_tags_and_unmatched_ways(self):
        tags = dict(highway='motorway')
        old = [(10, [1, 2], dict(tags, destination='Ancien', **{'destination:ref': 'A 1'})),
               (20, [2, 3], tags), (30, [3, 4], tags)]
        events = [('w', 10, dict(tags, destination='Nouveau', maxspeed='90'), [1, 2]),
                  ('w', 20, dict(tags, destination='Wrong road'), [2, 5])]
        data = rules.collect(old, events, 'release')
        with TemporaryDirectory() as tmp:
            first, second = Path(tmp) / 'a.gz', Path(tmp) / 'b.gz'
            rules.write(data, first)
            rules.write(rules.collect(old[::-1], events[::-1], 'release'), second)
            self.assertEqual(first.read_bytes(), second.read_bytes())
            loaded = rules.MovementRules(second)
        self.assertEqual(loaded.source, 'release')
        self.assertEqual(loaded.changes[10], {'destination': ['Ancien', 'Nouveau'],
                                              'destination:ref': ['A 1', None]})
        self.assertEqual(loaded.block_reasons, {20: 'geometry_changed', 30: 'missing_in_snapshot'})
        self.assertNotIn(20, loaded.ways)
        self.assertEqual(loaded.supplement(10, old[0][2]), dict(tags, destination='Nouveau', maxspeed='90'))
        self.assertEqual(old[0][2]['destination:ref'], 'A 1')

    def test_motorway_direction_and_multi_step_access(self):
        data = build(overrides={10: {'motor_vehicle:forward': 'private'},
                                20: {'motorcar:backward': 'no'},
                                30: {'oneway:motorcar': '-1'}})
        self.assertEqual(data.blocked, {10, 30})
        data = build(traffic('no_left_turn', [('w', 20, 'via')]))
        self.assertFalse(data.allows(20, 2, 30, traversed=(10, 20, 20)))
        self.assertTrue(data.allows(20, 2, 30, traversed=(10, 50, 20)))

    def test_motorway_return_and_public_feeder_share_the_same_transfer(self):
        # Topology excerpt from relation 6995433, © OpenStreetMap contributors
        # via Geofabrik France 2026-12-12, ODbL 1.0. Intermediate nodes omitted.
        junction = 1299228240
        exit_way, access, entrance = 114770155, 114770162, 114770159
        links = dict(highway='motorway_link', oneway='yes')
        graph = [(exit_way, [1299228372, junction], links),
                 (access, [587348091, junction], dict(links, oneway='no')),
                 (entrance, [junction, 1299228233, 291577171], links)]
        events = [('w', way, tags, nodes) for way, nodes, tags in graph]
        events.append(('r', 6995433, dict(type='restriction', restriction='no_u_turn'),
                       [('w', exit_way, 'from'), ('n', junction, 'via'), ('w', entrance, 'to')]))
        data = rules.MovementRules(rules.collect(graph, events, 'Geofabrik France 2026-12-12'))
        self.assertFalse(data.allows(exit_way, junction, entrance))
        self.assertTrue(data.allows(access, junction, entrance))

    def test_required_via_way_outside_graph_is_not_a_legal_detour(self):
        data = build(traffic('only_straight_on', [('w', 703, 'via')]))
        self.assertFalse(data.allows(10, 1, 20))
        self.assertTrue(data.allows(50, 1, 20))

    def test_new_shape_vertices_preserve_ordered_topology_only(self):
        tags = dict(highway='motorway')
        old = [(10, [1, 2, 3], tags), (20, [4, 5], tags)]
        def check(first, second=(4, 5), extra=()):
            roads = [('w', 10, tags, first), ('w', 20, tags, second)]
            return rules.MovementRules(rules.collect(old, [*roads, *extra], 'release'))
        self.assertTrue(check([1, 6, 2, 7, 3]).allows(10, 3, 20))
        self.assertIn(10, check([1, 6, 2, 3], [4, 6, 5]).blocked)
        self.assertIn(10, check([1, 6, 2, 3], extra=[('n', 6, {'barrier': 'block'})]).blocked)
        self.assertIn(10, check([1, 6, 2, 3], extra=[traffic('no_left_turn', [('n', 6, 'via')])]).blocked)
        for nodes in ([1, 3], [1, 4, 2, 3], [1, 2, 3, 6], [1, 6, 3, 2], [1, 6, 2, 6, 3]):
            self.assertIn(10, check(nodes).blocked)

    @unittest.skipUnless(importlib.util.find_spec('osmium'), 'pyosmium data builder not installed')
    def test_pbf_preserves_restriction_members_and_directional_sign_roles(self):
        import osmium
        from osmium.osm.mutable import Node, Relation, Way
        tags = dict(highway='motorway_link', oneway='yes')
        graph = [(w, nodes, tags) for w, nodes in WAYS]
        with TemporaryDirectory() as tmp:
            source = Path(tmp, 'movement.osm.pbf')
            with osmium.SimpleWriter(str(source)) as writer:
                access = {3: dict(barrier='lift_gate', motorcar='yes'), 5: dict(vehicle='private')}
                for n in [1, 2, 3, 4, 5, 9]:
                    writer.add_node(Node(id=n, location=(n / 1000, 49), tags=access.get(n, {})))
                for w, nodes in WAYS:
                    writer.add_way(Way(id=w, nodes=nodes, tags=tags))
                writer.add_relation(Relation(id=70, tags={'type': 'restriction',
                                                          'restriction:motor_vehicle': 'no_left_turn'},
                                             members=[('w', 20, 'from'), ('n', 2, 'via'), ('w', 30, 'to')]))
                writer.add_relation(Relation(id=80, tags=dict(type='destination_sign', destination='Cité'),
                                             members=[('w', 20, 'from'), ('n', 2, 'intersection'), ('w', 40, 'to')]))
            data = rules.MovementRules(rules.collect(graph, rules._entities(source, graph), 'sample'))
        self.assertFalse(data.allows(20, 2, 30))
        self.assertTrue(data.allows(20, 2, 40))
        self.assertEqual(data.barriers, {5})
        self.assertEqual(data.signs[0][1]['destination'], 'Cité')
        self.assertEqual(data.signs[0][2], [('w', 20, 'from'), ('n', 2, 'intersection'), ('w', 40, 'to')])
