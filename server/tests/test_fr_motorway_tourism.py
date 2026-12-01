"""French motorway tourist registers use exact posted legends and shared brown paint."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import frhighwaysigns as signs
import frinterchange
import frmediansigns
import highwaysigns
import signmesh as sm
from test_french_motorway_layout import BOX, FRAME, flat, french_fixture


class MotorwayTourismTest(unittest.TestCase):
    def test_reviewed_chambord_ramp_keeps_only_its_posted_destination_brown(self):
        label = dict(ref='16', names=['Chambord', 'Mer'], routes=[])
        obj = dict(exit=dict(ramp_id=1135558978, label=label))
        revised = signs.with_tourist_destinations(obj)['exit']['label']
        self.assertEqual(signs.tourist_names(revised), {'Chambord': 'castle'})
        self.assertEqual(signs.tourist_names(label), {})
        self.assertIs(signs.with_tourist_destinations(dict(exit=dict(ramp_id=1123, label=label)))['exit']['label'], label)
        self.assertEqual([(r['colour'], r['names']) for r in signs.registers(revised, exit=True)],
                         [('white', ['MER']), ('brown', ['CHAMBORD'])])
        unknown = dict(obj, exit=dict(obj['exit'], label=dict(label, names=['Mer'])))
        self.assertIs(signs.with_tourist_destinations(unknown), unknown)

    def test_exact_ramp_catalogue_and_distance_pairing(self):
        label = dict(names=['Gouffre de Padirac', 'Gramat', 'Rocamadour'], distances=['24', '12', '31'], routes=['A20'])
        obj = dict(exit=dict(ramp_id=72037366, label=label))
        revised = signs.with_tourist_destinations(obj)['exit']['label']
        regular, tourism = signs.registers(revised)
        self.assertEqual((regular['colour'], regular['names'], regular['distances']), ('blue', ['GRAMAT'], ['12']))
        self.assertEqual((tourism['colour'], tourism['distances'], tourism['symbols']),
                         ('brown', ['24', '31'], ['', 'monument']))
        self.assertEqual(signs.refs(revised), ['A20'])
        plan = signs.compose(revised, lanes=2)
        self.assertEqual([(p['colour'], p['arrow_lanes']) for p in plan['panels']], [('blue', 2), ('brown', 0)])

    def test_directed_raw_symbols_only_map_to_the_corresponding_posted_name(self):
        label = dict(names=['Le Site', 'Ville de Départ'], routes=[])
        tags = {'oneway': '-1', 'destination:forward': 'Ville de Départ;Le Site',
                'destination:symbol:forward': 'historic;', 'destination:backward': 'Le Site;Ville de Départ',
                'destination:symbol:backward': 'castle;'}
        obj = dict(exit=dict(ramp_id=1123, ramp_tags=tags, label=label))
        self.assertEqual(signs.tourist_names(signs.with_tourist_destinations(obj)['exit']['label']),
                         {'Le Site': 'castle'})
        tags['destination:symbol:backward'] = 'castle'
        self.assertIs(signs.with_tourist_destinations(obj), obj)
        del tags['destination:symbol:backward']
        tags.update({'destination': 'Ville de Départ;Le Site', 'destination:symbol': 'historic;'})
        self.assertIs(signs.with_tourist_destinations(obj), obj)

    def test_through_way_evidence_and_reviewed_palette(self):
        label = dict(names=['Le Site', 'Château de Chambord'], routes=['A10'])
        main = {'42': {'direction': -1, 'destinations': {'Le Site': ['historic']}}}
        with patch.object(signs, '_tourist_catalogue', return_value=('test', {}, main)):
            source = dict(through=dict(label=label, main_ids=[42]))
            found = signs.with_tourist_destinations(source)['through']['label']
            self.assertEqual(signs.tourist_names(found), {'Le Site': 'monument', 'Château de Chambord': 'castle'})
            source['through']['main_tags'] = {'oneway': 'yes'}
            self.assertIs(signs.with_tourist_destinations(source), source)
            source['through'].update(main_ids=[42, 43], main_tags={})
            self.assertIs(signs.with_tourist_destinations(source), source)
        reviewed = dict(label, fr_blocks=[dict(colour='green', names=['Château de Chambord']),
                                         dict(colour='brown', names=['Le Site'])])
        self.assertEqual(signs.tourist_names(reviewed), {'Le Site': 'tourism'})
        self.assertEqual([(r['colour'], r['names']) for r in signs.registers(reviewed)],
                         [('green', ['CHÂTEAU DE CHAMBORD']), ('brown', ['LE SITE'])])

    def test_placed_advance_and_gantry_export_brown_and_normal_legends(self):
        (obj,), _, context = french_fixture()
        obj['exit']['label']['names'] = ['Meaux-Est', 'Château de Chambord']
        roadside, frames = highwaysigns.guide_layout(FRAME, [obj], context, BOX, flat, mph=False, french=True)
        adv = next(s for s in roadside if s['kind'] == 'advance')
        gantry, = frames
        self.assertTrue(any(p['colour'] == 'brown' for p in signs.roadside_stacks(adv)[0][0]['panels']))
        self.assertTrue(any(p['colour'] == 'brown' for r in gantry['panels'] for p in r['fr_plan']['panels']))
        for roadside, frames in (([adv], []), ([], [gantry])):
            vertices, _, _, materials, ink = signs.build(roadside, frames, (0., 0., 0.))
            self.assertTrue(np.isfinite(vertices).all())
            self.assertEqual(materials[signs.BROWN], signs.SCENIC_BROWN)
            self.assertEqual(materials[signs.CREAM], signs.SCENIC_CREAM)
            self.assertTrue({signs.BROWN, signs.CREAM, sm.WHITE, sm.print_ink(sm.GLYPH_WHITE)} <= set(ink))

    def test_median_stack_and_two_side_schematic_keep_their_normal_face(self):
        label = dict(names=['Houdain', 'Château de Villandry'], routes=['D301'])
        median = frmediansigns._registers(label, SimpleNamespace(cls='trunk'))
        self.assertEqual([p['colour'] for p in median['fr_blocks']], ['white', 'brown'])
        through = (('A10',), ('TOURS', 'CHÂTEAU DE VILLANDRY'))
        branch = dict(side=1, routes=('D112',), names=('MER', 'CHAMBORD'), number='16', tourist={'CHAMBORD'})
        width, height = frinterchange._size('D42', [branch], through)
        sign = dict(centre=(0., 0., 0.), travel=(0., 1.), width=width, height=height, through=through,
                    through_tourist={'CHÂTEAU DE VILLANDRY'}, distance='1500 m', branches=[branch], bottom=1.5,
                    post_offsets=(-.31, .31), bases=(0., 0.), interchange='D42')
        vertices, triangles, _, _, ink = frinterchange.mesh([sign], (0., 0., 0.))
        self.assertTrue({signs.BROWN, signs.CREAM, signs.BLUE} <= set(ink))
        points = vertices[triangles[ink == signs.BROWN]].reshape(-1, 3)
        self.assertLessEqual(max(abs(points[:, 0])), width/2.-frinterchange.PRINT_INSET_M+1e-6)
        self.assertTrue(any(points[:, 0] < 0) and any(points[:, 0] > 0))
