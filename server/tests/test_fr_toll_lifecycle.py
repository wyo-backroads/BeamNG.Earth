"""An active collection point, evidence of past use and a canopy have separate owners."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import buildings
import frfreeflow
import frtolls
import frtollsites
import frtollsource
import signplacement
import signroads
from test_fr_toll_sites import FRAME, BOX, flat


class TollLifecycleTests(unittest.TestCase):
    def setUp(self):
        spec = signroads.Spec(9.6, 'trunk', True, 1, kmh=50., drive_width=9.3, lanes=2)
        line = np.asarray([[-100., -1., 0.], [0., 0., 0.], [100., 0., 0.]])
        self.pavement = signroads.Pavements([('osm:w801:test', spec, line, spec.width)])
        self.tags = {'operator': 'example', 'osm_toll_ways': [801], 'osm_toll_mainline': True}
        self.nodes = [(0., 0., 'toll_booth', self.tags, 'crossing')]

    def test_verified_uncovered_crossing_fits_same_passage_as_surveyed_neighbour(self):
        site, = frtollsites.plans(FRAME, BOX, flat, self.pavement, self.nodes)
        pad, = site.pads
        self.assertTrue(pad.divider)
        self.assertFalse(site.unmatched_equipment)
        for lane in site.lanes:
            x, width = lane.passage
            self.assertAlmostEqual(width, 4.)
            self.assertGreater(abs(x-pad.x), width/2 + pad.width/2)
            self.assertLess(abs(x)+width/2, 4.8)
        self.tags['osm_toll_ways'] = [802]
        unsupported, = frtollsites.plans(FRAME, BOX, flat, self.pavement, self.nodes)
        self.assertFalse(unsupported.pads)
        self.assertEqual(unsupported.unmatched_equipment, ('crossing',))

    def test_blocked_equipment_retains_shelter_without_green_lane_signal(self):
        blocked = signplacement.pavement([(.16, np.asarray([[-20., 0.], [20., 0.]]))])
        site, = frtollsites.plans(FRAME, BOX, flat, self.pavement, self.nodes, barriers=blocked)
        self.assertFalse(site.pads)
        self.assertTrue(site.unmatched_equipment)
        (mesh, _), = frtollsites.add_plazas(None, [site], (0., 0., 0.))
        actual = {mesh.materials[i] for i in mesh.tm}
        self.assertIn(frtolls.TOLL_MATERIALS['roof'], actual)
        self.assertNotIn(frtolls.TOLL_MATERIALS['green'], actual)
        self.assertNotIn(frtolls.TOLL_MATERIALS['glass'], actual)

    def test_retired_or_uncertain_objects_cannot_claim_a_stock_canopy(self):
        roof = frtollsites.Roof(np.asarray([[-6., -8.], [6., -8.], [6., 8.], [-6., 8.]]), '123', 'survey')
        for expected, evidence in (
            ('inactive', {'disused:barrier': 'toll_booth'}), ('inactive', {'disused:highway': 'toll_gantry'}),
            ('inactive', {'abandoned': 'yes'}), ('inactive', {'toll': 'no'}),
            ('demolished', {'demolished:barrier': 'toll_booth'}), ('demolished', {'removed': 'yes'}),
            ('unknown', {'status': 'unknown'}), ('unknown', {'construction': 'yes'}),
        ):
            tags = {**self.tags, **evidence}
            self.assertEqual(frtollsource.status(tags), expected)
            self.assertFalse(frtollsource.public(tags))
            self.assertFalse(frtollsites.plans(FRAME, BOX, flat, self.pavement,
                                                [(0., 0., 'toll_booth', tags, 'x')], [roof]))
            self.assertFalse(frtollsites.free_flow_plans(FRAME, BOX, flat, self.pavement,
                                                          [(0., 0., 'toll_gantry', tags, 'x')]))

    def test_history_is_separate_and_nothing_claims_an_inactive_reader(self):
        rows = [r for group in frtollsource._load(frtollsource.HISTORY)[1].values() for r in group]
        self.assertEqual({r[3]['status'] for r in rows}, {'inactive', 'demolished', 'unknown'})
        self.assertTrue(all(not frtollsource.public(r[3]) for r in rows))
        tags = {'operator': 'SANEF', 'highway:ref': 'A 4'}
        self.assertTrue(frfreeflow.deadline(tags))
        self.assertIsNone(frfreeflow.operator(tags))  # A local terminal does not imply a Nirio agreement.
        self.assertFalse(frfreeflow.deadline(dict(tags, disused='yes')))

    def test_retired_open_shelter_still_has_stock_slab_and_posts(self):
        ring = np.asarray([[-8., -12.], [8., -12.], [8., 12.], [-8., 12.]])
        roads = np.array([[-100., 0., 100., 0.]]) - np.tile(BOX[:2], 2)
        nodes = [(0., 0., 'toll_booth', {'disused:barrier': 'toll_booth'}, 'retired')]
        roof = frtollsites.Roof(ring, '123', 'survey')
        self.assertFalse(frtollsites.plans(FRAME, BOX, flat, self.pavement, nodes, [roof]))
        # The ordinary current building, independent of the retired point,
        # remains as a safely supported open shell with no toll materials.
        (spec, bottom, top), = buildings._compact_toll_fallbacks(
            FRAME, BOX, flat, {'survey': (ring, 7.)}, (roads, np.array([4.8])), ())
        self.assertGreaterEqual(len(spec.toll_posts), 4)
        self.assertTrue(all(abs(y + BOX[1]) >= 4.8 for _, y, _ in spec.toll_posts))
        mesh = buildings.Mesh()
        buildings._canopy(mesh, spec, bottom, top, (0, (128,)*4), (1, (128,)*4))
        self.assertEqual(set(mesh.arrays()[3]), {0, 1})

    def test_open_passage_digest_changes_only_structural_cache_key(self):
        with TemporaryDirectory() as directory:
            path = Path(directory, 'records.csv')
            path.write_text('node,roof,passage,cell_x,cell_y\n2,w3@1,w4@1,2,3\n')
            first = frtollsource._passages(path)
            path.write_text('node,roof,passage,cell_x,cell_y\n2,w3@1,w4@2,2,3\n')
            second = frtollsource._passages(path)
        self.assertNotEqual(first[0], second[0])
        self.assertEqual(first[1], second[1])
        with (patch('railtags.SIGNS_ON', True), patch('euguardrails.enabled', return_value=True),
              patch('frtollsource.nodes', return_value=self.nodes), patch('frtollsource.gantries', return_value=[])):
            with patch('frtollsource.OPEN_CANOPY_VERSION', first[2]):
                before = frtollsites.cache_parts(FRAME, BOX)
            with patch('frtollsource.OPEN_CANOPY_VERSION', second[2]):
                self.assertNotEqual(before, frtollsites.cache_parts(FRAME, BOX))
