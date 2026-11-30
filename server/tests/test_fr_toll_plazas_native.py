"""French toll structures share the permanent scenery tile with regional signs."""
from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase, mock

import numpy as np

import euguardrails
import frtollsites
import frtolls
import railtags
import signmesh
import signroads
from test_fr_toll_sites import BOX, FRAME, flat, station


class PermanentTollPlazasTest(TestCase):
    def test_exact_stock_swap_requires_a_complete_permanent_module(self):
        roads, nodes, roofs = station()
        roof = replace(roofs[0], way='2417', id='mapped-generic-roof')
        context = SimpleNamespace(pavements=lambda *_: roads)
        md = SimpleNamespace(highway_signs=SimpleNamespace(context=lambda *_: context))
        with (mock.patch.object(railtags, 'SIGNS_ON', True),
              mock.patch.object(euguardrails, 'enabled', return_value=True),
              mock.patch.object(euguardrails, 'country_at', return_value='FR'),
              mock.patch.object(frtollsites.frtollsource, 'nodes', return_value=nodes),
              mock.patch.object(frtollsites, '_source', return_value=(nodes, [roof])) as source):
            modules = []
            self.assertEqual(frtollsites.building_plazas(md, FRAME, BOX, flat, [], modules), {roof.id})
            self.assertEqual(len(modules), 1)
            self.assertTrue(modules[0].replaces_roof)
            toll, records = frtollsites.add_plazas(None, modules, (*BOX[:2], 0.))[0]
            self.assertEqual(records, [])
            self.assertIn(frtolls.TOLL_MATERIALS['roof'], {toll.materials[i] for i in toll.tm})

            other = signmesh.Mesh((*BOX[:2], 0.))
            other.face(signmesh.BLACK, [(0., 0., 0.), (1., 0., 0.), (1., 1., 0.)])
            saved = [{'code': 'regional marker'}]
            combined, records = frtollsites.add_plazas([(other, saved)], modules, (*BOX[:2], 0.))[0]
            self.assertIs(combined, other)
            self.assertIs(records, saved)
            self.assertEqual(combined.tm[0], signmesh.BLACK)

            source.side_effect = RuntimeError('transient map read')
            extra = []
            self.assertFalse(frtollsites.building_plazas(md, FRAME, BOX, flat, [], extra))
            self.assertEqual(extra, [])

    def test_grounded_wide_roof_and_modules_use_only_rendered_lanes(self):
        roads, nodes, _ = station()
        ring = np.array([[-9., -85.], [9., -85.], [9., 85.], [-9., 85.]])
        roof = frtollsites.Roof(ring, '2417', 'wide-roof', 'Péage')
        site, = frtollsites.plans(FRAME, BOX, flat, roads, nodes, [roof])
        self.assertEqual(site.style, 'wave')
        self.assertGreater(site.width, 160.)
        self.assertGreater(len(site.supports), 6)
        self.assertTrue(site.replaces_roof)

        retained, = frtollsites.plans(FRAME, BOX, flat, roads, nodes, [replace(roof, replaceable=False)])
        self.assertFalse(retained.replaces_roof)
        bridge = {'deck': True, 'n': np.array([[-100., 40.], [100., 40.]]), 'w': 5.}
        split, = frtollsites.plans(FRAME, BOX, flat, roads, nodes, [roof], [bridge])
        self.assertTrue(split.replaces_roof)
        self.assertEqual(len(split.modules), 2)
        self.assertTrue(all(module.replaces_roof and module.footprint[:, 1].max() < 37.5
                            for module in split.modules))

        bridge_over_lane = dict(bridge, n=np.array([[-100., 7.], [100., 7.]]))
        self.assertEqual(frtollsites.plans(FRAME, BOX, flat, roads, nodes, [roof], [bridge_over_lane]), [])

        first = nodes[0]
        oversize = [(*first[:3], dict(first[3], osm_toll_lanes={'193': 21}), first[4]), nodes[1]]
        modular, = frtollsites.plans(FRAME, BOX, flat, roads, oversize, [roof])
        self.assertTrue(modular.replaces_roof)
        self.assertEqual([len(module.lanes) for module in modular.modules], [2, 2])

    def test_exact_source_road_precedes_the_nearest_parallel_route(self):
        spec = signroads.Spec(7., 'motorway', True, 1, drive_width=6., lanes=2)
        roads = signroads.Pavements([
            ('osm:w41:farther', spec, np.array([[-20., -2.], [20., -2.]]), 7.),
            ('osm:w42:nearer', spec, np.array([[-20., 1.], [20., 1.]]), 7.),
        ])
        def match(way):
            return frtollsites._crossings([(0., .1, 'toll_booth', {'osm_toll_ways': [way]}, '100')], roads)

        match_exact, = match(41)
        self.assertEqual(match_exact.fid, 'osm:w41:farther')
        match_near, = match(999)
        self.assertEqual(match_near.fid, 'osm:w42:nearer')
