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
import signmesh
import signroads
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
        by_tile = [(-1000., -150., -725., 150.), (-725., -150., 0., 150.)]
        with mock.patch.object(euguardrails, 'country_at', return_value='FR'), mock.patch.object(
                frservices, 'draw', wraps=frservices.draw) as draw:
            for box in by_tile:
                frservices.build(FRAME, [obj], context, box, flat, (), False, [], (0., 0., 0.))
        self.assertEqual(draw.call_count, 1)
        sign = draw.call_args.args[1]
        self.assertEqual(sign['distance'], '800 m')
        self.assertEqual(sign['icons'], ('food',))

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
        self.assertIsNone(frroaddecor.plan(FRAME, row, context, box, flat, [deck]))
        mesh = signmesh.Mesh()
        frroaddecor.draw(mesh, gantry)
        self.assertTrue(np.isfinite(mesh.p).all())
        self.assertIn(signmesh.BLACK, mesh.tm)
        self.assertTrue(frroaddecor.competes(gantry, dict(gantry, centre=[15., 0., 0.])))
        self.assertFalse(frroaddecor.competes(gantry, dict(gantry, centre=[50., 0., 0.])))

    def test_bundled_equipment_has_both_mapped_kinds(self):
        records = [row for rows in frroaddecor.index().values() for row in rows]
        self.assertTrue(any(r.get('heads') and r.get('osm_nodes') for r in records))
        self.assertTrue(any(r.get('display') and r.get('osm_nodes') for r in records))
        self.assertEqual(len(records), len({r['id'] for r in records}))
