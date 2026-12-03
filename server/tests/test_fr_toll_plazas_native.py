"""French toll structures share the permanent scenery tile with regional signs."""
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, mock

import numpy as np

import buildings
import euguardrails
import frtollsites
import frtolls
import mapgeom
import railtags
import roadrecovery
import roads as roadmeshes
import signmesh
import signplacement
import signroads
from test_fr_toll_sites import BOX, FRAME, flat, station


class PermanentTollPlazasTest(TestCase):
    def test_combined_sign_export_failure_still_publishes_toll_geometry(self):
        roads, nodes, roofs = station(5., 9.8)
        (site,) = frtollsites.plans(FRAME, BOX, flat, roads, nodes, roofs)
        origin = (*roadmeshes.tile_bbox(0, 0)[:2], 0.)
        failed = mock.Mock()
        failed.write.side_effect = ValueError('combined sign mesh exceeded its vertex budget')
        with TemporaryDirectory() as folder, roadrecovery.scope('test') as omitted:
            path, _ = roadmeshes.write_tile(folder, '/v', 0, 0, 0, [], decals=False,
                                            signs=[(failed, ['stale marker'])], toll_plazas=[site])
            data = json.loads(Path(folder, Path(path).name).read_text())
            self.assertEqual(omitted, ['regional sign mesh'])
            self.assertEqual(data['regionalSigns'], [])
            actual = Path(folder, Path(data['signs']['shape']).name)
            expected = Path(folder, 'toll.cdae')
            (toll, _), = frtollsites.add_plazas(None, [site], origin)
            self.assertTrue(toll.write(expected))
            self.assertIn(frtolls.TOLL_MATERIALS['glass'], {toll.materials[i] for i in toll.tm})
            self.assertEqual(actual.read_bytes(), expected.read_bytes())

    def test_failed_toll_module_leaves_other_modules_visible(self):
        roads, nodes, roofs = station(5., 9.8)
        (site,) = frtollsites.plans(FRAME, BOX, flat, roads, nodes, roofs)
        origin = (*BOX[:2], 0.)
        (healthy, _), = frtollsites.add_plazas(None, [site], origin)
        draw = frtolls.draw

        def flaky(mesh, *args, name='', **kwargs):
            if name == 'invalid':
                mesh.face(signmesh.BLACK, [(0., 0., 0.), (1., 0., 0.), (0., 1., 0.)])
                raise ValueError('malformed canopy')
            return draw(mesh, *args, name=name, **kwargs)

        with mock.patch.object(frtolls, 'draw', flaky), roadrecovery.scope('test') as omitted:
            (actual, _), = frtollsites.add_plazas(None, [replace(site, name='invalid'), site], origin)
        self.assertEqual(omitted, ['toll canopy module'])
        np.testing.assert_array_equal(actual.p, healthy.p)
        self.assertEqual(actual.t, healthy.t)
        self.assertEqual(actual.tm, healthy.tm)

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

    def test_far_items_drop_only_the_roof_over_an_indexed_toll(self):
        toll_roof = np.array([[122., 72.], [134., 72.], [134., 184.], [122., 184.]])
        other_roof = toll_roof + (60., 0.)
        nodes = [(128., 128., 'toll_booth', {}, '42')]

        def polygon(ring):
            closed = np.vstack((ring, ring[0]))
            lat, lon, _ = FRAME.enu_to_geodetic(*closed.T, 0.)
            return mapgeom.POLYGON, [[np.column_stack((lon, lat))]]

        layer = mapgeom.build('buildings', np.array(['mapped-toll-roof', 'ordinary-roof']),
                              [polygon(ring) for ring in (toll_roof, other_roof)])
        layer.attrs['class'] = np.array(['roof', 'roof'])
        layer.attrs['name'] = np.array(['Péage de Test', 'Péage Service Hall'])
        layer.attrs['height'] = np.array([5., 5.])
        layer.attrs['min_height'] = np.array([np.nan, np.nan])
        cell = SimpleNamespace(layers={'buildings': layer})
        md = SimpleNamespace(cell=lambda *_, **__: cell)
        with (mock.patch.object(railtags, 'SIGNS_ON', True),
              mock.patch.object(euguardrails, 'enabled', return_value=False) as enabled,
              mock.patch.object(frtollsites.frtollsource, 'nodes', return_value=nodes)):
            original, _, _ = buildings.far_items(FRAME, 0, 0, md, flat)
            enabled.return_value = True
            revised, _, _ = buildings.far_items(FRAME, 0, 0, md, flat)
            layer.attrs['min_height'][0] = 1.2
            retained, _, _ = buildings.far_items(FRAME, 0, 0, md, flat)

        original_roof_x = {round(spec.ring[:, 0].mean()) for spec, *_ in original}
        self.assertEqual(original_roof_x, {128, 188})
        self.assertEqual({round(spec.ring[:, 0].mean()) for spec, *_ in revised}, {188})
        self.assertEqual({round(spec.ring[:, 0].mean()) for spec, *_ in retained}, original_roof_x)

    def test_small_stock_roof_recovers_only_with_clear_grounded_posts(self):
        roof = np.array([[120., 120.], [136., 120.], [136., 136.], [120., 136.], [120., 120.]])
        lat, lon, _ = FRAME.enu_to_geodetic(*roof.T, 0.)
        layer = mapgeom.build('buildings', np.array(['small-stock-roof']),
                              [(mapgeom.POLYGON, [[np.column_stack((lon, lat))]])])
        layer.attrs['class'] = np.array(['roof'])
        layer.attrs['height'] = np.array([5.])
        east, north = np.array([128., 128.]), np.array([50., 210.])
        rlat, rlon, _ = FRAME.enu_to_geodetic(east, north, 0.)
        street = mapgeom.build('roads', np.array(['local-road']),
                               [(mapgeom.LINE, [[np.column_stack((rlon, rlat))]])])
        street.attrs['class'] = np.array(['secondary'])
        cell = SimpleNamespace(layers={'buildings': layer, 'roads': street})
        md = SimpleNamespace(cell=lambda *_, **__: cell)
        nodes = [(128., 128., 'toll_booth', {'osm_toll_ways': [501]}, '42')]
        with (mock.patch.object(railtags, 'SIGNS_ON', True),
              mock.patch.object(euguardrails, 'enabled', return_value=True),
              mock.patch.object(frtollsites.frtollsource, 'nodes', return_value=nodes),
              mock.patch.object(frtollsites, 'building_plazas', return_value=frozenset()) as planner):
            old, _ = buildings.road_tile_items(FRAME, 0, 0, md, flat)
            near, _ = buildings.road_tile_items(FRAME, 0, 0, md, flat, toll_plazas=[])
            far, _, _ = buildings.far_items(FRAME, 0, 0, md, flat)
            bridge = [(np.column_stack((east, north)), np.full(2, 6.), 10.)]
            elevated, _ = buildings.road_tile_items(FRAME, 0, 0, md, flat, toll_plazas=[], decks=bridge)
            all_posts_in_road = (np.array([[128., 50., 128., 210.]]), np.array([12.]))
            with mock.patch.object(buildings, 'carriageway_segments', return_value=all_posts_in_road):
                blocked, _ = buildings.road_tile_items(FRAME, 0, 0, md, flat, toll_plazas=[])
            planner.return_value = {'small-stock-roof'}
            replaced, _ = buildings.road_tile_items(FRAME, 0, 0, md, flat, toll_plazas=[])
        self.assertEqual(len(old), 1)
        spec, _, _ = near[0]
        self.assertEqual(len(near), 1)
        self.assertEqual(spec.min_h, 0.)
        self.assertGreaterEqual(spec.height - buildings.CANOPY_SLAB_M, 5.7)
        self.assertGreaterEqual(len(spec.toll_posts), 4)
        self.assertTrue(np.all(np.abs(spec.toll_posts[:, 0] - 128.) > 4.5))
        self.assertIsNotNone(buildings.collision_mesh(near))
        self.assertEqual(far, [])
        self.assertEqual(elevated, [])
        self.assertEqual(blocked, [])
        self.assertEqual(replaced, [])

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
        retained, = frtollsites.plans(FRAME, BOX, flat, roads, nodes, [roof], [bridge_over_lane])
        self.assertFalse(retained.replaces_roof)
        safe, = retained.modules
        self.assertFalse(safe.replaces_roof)
        self.assertEqual(safe.centre[1], -7.)
        self.assertEqual([lane.width for lane in safe.lanes], [4., 4.])
        hidden = replace(roof, stock_slab=True)
        partial, = frtollsites.plans(FRAME, BOX, flat, roads, nodes, [hidden], [bridge_over_lane])
        self.assertTrue(partial.replaces_roof)
        safe, = partial.modules
        self.assertTrue(safe.replaces_roof)
        self.assertEqual(safe.centre[1], -7.)

        first = nodes[0]
        oversize = [(*first[:3], dict(first[3], osm_toll_lanes={'193': 21}), first[4]), nodes[1]]
        modular, = frtollsites.plans(FRAME, BOX, flat, roads, oversize, [roof])
        self.assertTrue(modular.replaces_roof)
        self.assertEqual([len(module.lanes) for module in modular.modules], [2, 2])

    def test_unavailable_auxiliary_approach_keeps_grounded_mainline_modules(self):
        paths, nodes, _ = station(offset=18.)
        roads = signroads.Pavements([(ident, spec._replace(link=False), line, width)
                                     for ident, spec, line, width in paths])
        east = nodes[0]
        nodes[0] = (*east[:3], dict(east[3], osm_toll_lanes={'193': 21}), east[4])
        aux_node = (0., 64., 'toll_booth', {'name': nodes[0][3]['name'], 'osm_toll_ways': [777]}, 'auxiliary')
        ring = np.array([[-9., -85.], [9., -85.], [9., 85.], [-9., 85.]])
        roof = frtollsites.Roof(ring, '2417', 'wide-roof', 'Péage')

        aux_path = np.array([[-90., 64., 0.], [90., 64., 0.]])
        aux_spec = signroads.Spec(5.5, 'motorway', True, 1, True, 30., drive_width=4., lanes=1)
        aux = ('osm:w777:link', aux_spec, aux_path, aux_spec.width)
        deck = {'deck': True, 'n': aux_path, 'w': 5.5}
        for name, pavement, decks in [('missing', roads, ()), ('under bridge', signroads.Pavements([*roads, aux]), [deck])]:
            with self.subTest(approach=name):
                sites = frtollsites.plans(FRAME, BOX, flat, pavement, [*nodes, aux_node], [roof], decks)
                self.assertEqual(len(sites), 1)
                (site,) = sites
                self.assertTrue(site.replaces_roof)
                self.assertEqual(site.roof_id, roof.id)
                self.assertEqual(sorted(module.centre[1] for module in site.modules), [-18., 18.])
                clear = signplacement.pavement([(width / 2., line) for _, _, line, width in pavement])
                for module in site.modules:
                    self.assertTrue(module.replaces_roof)
                    self.assertEqual([lane.width for lane in module.lanes], [4., 4.])
                    self.assertFalse(signplacement.inside(aux_node[:2], module.footprint))
                    centre = np.asarray(module.centre[:2])
                    forward = np.asarray(module.travel)
                    right = np.array([forward[1], -forward[0]])
                    for foot in module.supports:
                        self.assertTrue(clear.clear(centre + foot.x * right + foot.y * forward, .52))

    def test_exact_two_way_plaza_keeps_rendered_directions_and_omits_unverified_payment_details(self):
        source = 'osm:w271:secondary'
        spec = signroads.Spec(10.8, 'secondary', False, 0, drive_width=9.2, lanes=2)
        road = np.array([[-120., 0.], [0., 0.], [120., 0.]])
        nodes = [(0., 0., 'toll_booth', {'osm_toll_ways': [271], 'payment:telepeage': 'yes'}, '117')]
        roads = signroads.Pavements([(source, spec, road, spec.width)])
        site, = frtollsites.plans(FRAME, BOX, flat, roads, nodes)

        self.assertEqual([lane.direction for lane in site.lanes], [-1, 1])
        np.testing.assert_allclose([lane.x for lane in site.lanes], [-2.3, 2.3])
        np.testing.assert_allclose([lane.width for lane in site.lanes], [4.6, 4.6])
        self.assertTrue(all(lane.options == ('arrow',) for lane in site.lanes))
        self.assertEqual({pad.direction for pad in site.pads}, {-1, 1})
        for pad in site.pads:
            self.assertTrue(pad.booth)
            self.assertEqual(pad.side, -pad.direction)
            self.assertGreater(abs(pad.x) - pad.width / 2., spec.drive_width / 2.)

        unverified = [(*nodes[0][:3], {'osm_toll_ways': [272]}, nodes[0][4])]
        neutral, = frtollsites.plans(FRAME, BOX, flat, roads, unverified)
        self.assertFalse(neutral.pads)
        self.assertEqual(neutral.lanes, site.lanes)

        unclear = signroads.Pavements([(source, spec._replace(lanes=3), road, spec.width)])
        self.assertEqual(frtollsites.plans(FRAME, BOX, flat, unclear, nodes), [])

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
