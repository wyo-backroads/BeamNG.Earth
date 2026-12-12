"""Mapped French service amenities use a directed source and preserve live exit data."""
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

import frroadmesh
import frservices
import railtags
import signmesh
import signshards
from test_sign_layout import FRAME, fixture, flat, ll

_builder_spec = importlib.util.spec_from_file_location(
    'build_fr_service_areas', Path(__file__).resolve().parents[2] / 'tools/build_fr_service_areas.py')
_builder = importlib.util.module_from_spec(_builder_spec)
_builder_spec.loader.exec_module(_builder)

COUNTDOWN = ('1000 m', '750 m', '500 m', '250 m')


class FrenchServiceAreasTest(unittest.TestCase):
    def setUp(self):
        objects, _, self.context = fixture()
        self.exit = objects[0]
        self.exit['exit']['label'] = {'ref': '15', 'names': ['Test town'], 'routes': []}
        extra = self.exit['exit']
        self.row = {
            'ramp_id': extra['ramp_id'], 'junction': extra['approach'][-1], 'travel': [1., 0.],
            'main_ids': extra['main_ids'], 'name': 'Aire de Test', 'icons': ['fuel', 'toilets'],
        }

    def test_enrich_requires_exact_directed_geometry(self):
        extra = self.exit['exit']
        original = extra['label']
        other_way = dict(self.exit, exit=dict(extra, main_ids=[911]))
        reverse = dict(self.exit, exit=dict(extra, approach=[ll(100., 0.), ll(0., 0.)]))
        new_junction = dict(self.exit, exit=dict(extra, approach=[ll(-500., 0.), ll(-120., 0.)]))
        with patch.object(frservices, '_catalogue', return_value=({}, {self.row['ramp_id']: self.row})):
            applied, *unrelated = frservices.enrich(
                [self.exit, other_way, reverse, new_junction], FRAME, (-500., -500., 500., 500.))
        self.assertEqual(unrelated, [other_way, reverse, new_junction])
        self.assertEqual(set(original), {'ref', 'names', 'routes'})
        self.assertEqual(applied['exit']['approach'], extra['approach'])
        self.assertEqual(applied['exit']['label']['names'], ['Test town'])
        self.assertEqual(frservices.names(applied['exit']['label']), ['Aire de Test'])
        self.assertEqual(frservices.icons_for(applied['exit']['label']), ('fuel', 'toilets'))

    def test_service_metadata_survives_a_mainline_id_split_only_on_the_same_approach(self):
        extra = self.exit['exit']
        path = extra['approach']
        split = dict(self.exit, exit=dict(extra, main_ids=[911]))
        other_ramp = dict(split, exit=dict(split['exit'], ramp_id=extra['ramp_id']+1))
        parallel = dict(split, exit=dict(split['exit'], approach=[ll(-600., 5.), ll(0., 5.)]))
        confluent = dict(split, exit=dict(split['exit'], approach=[ll(-600., 14.), ll(-40., 12.), ll(0., 0.)]))
        reversed_source = dict(split, exit=dict(split['exit'], approach=path[::-1]))
        bundle = ({}, {self.row['ramp_id']: self.row})
        with (patch.object(frservices, '_catalogue', return_value=bundle),
              patch.object(frservices, '_approach_index', return_value={str(self.row['ramp_id']): path})):
            live, *skipped = frservices.enrich([split, other_ramp, parallel, confluent, reversed_source],
                                              FRAME, (-600., -100., 100., 100.))
        self.assertEqual(skipped, [other_ramp, parallel, confluent, reversed_source])
        self.assertEqual(live['exit']['main_ids'], [911])
        self.assertIs(live['exit']['approach'], path)
        self.assertEqual(frservices.names(live['exit']['label']), ['Aire de Test'])
        self.assertEqual(live['exit']['label']['ref'], '15')

    def test_verified_fallback_draws_full_countdown_once_across_tile_edges(self):
        row = dict(self.row, fallback=dict(self.exit['exit'], main_tags={'highway': 'motorway'}))
        tile = signshards.tile(*reversed(row['junction']))
        box = (-1200., -150., 0., 150.)
        boundaries = (-1200., -980., -650., -350., 0.)
        index = ({tile: [row]}, {row['ramp_id']: row})
        with patch.object(frservices, '_catalogue', return_value=index), patch(
                'euguardrails.country_at', return_value='FR'):
            full = frservices.placements(FRAME, [], self.context, box, flat, (), False, [])
            tiled = [sign for a, b in zip(boundaries[:-1], boundaries[1:])
                     for sign in frservices.placements(FRAME, [], self.context, (a, -150., b, 150.),
                                                       flat, (), False, [])]
            self.assertEqual(list(frservices._fallbacks([self.exit], FRAME, box)), [])
        self.assertEqual([s['distance'] for s in full], list(COUNTDOWN))
        self.assertEqual(tiled, full)
        self.assertTrue(all(s['icons'] == ('fuel', 'toilets') for s in full))
        for sign, at in zip(full, (1000., 750., 500., 250.)):
            self.assertAlmostEqual(sign['advance_m'], at)
            self.assertAlmostEqual(sign['road_point'][0], -at, delta=.1)
        self.assertIsNotNone(frservices.mesh(full, (0., 0., 0.)))

    def test_duplicate_live_ramp_owns_one_countdown_and_displays_mapped_exit(self):
        self.exit['exit']['label']['fr_services'] = ['Aire de Test']
        duplicate = dict(self.exit, id=-991)
        box = (-1200., -150., 0., 150.)
        with patch('euguardrails.country_at', return_value='FR'):
            signs = frservices.placements(FRAME, [self.exit, duplicate, self.exit], self.context, box, flat, (),
                                          False, [])
        self.assertEqual([sign['distance'] for sign in signs], list(COUNTDOWN))
        self.assertEqual([sign['exit_ref'] for sign in signs], ['15'] * 4)
        shape = signmesh.Mesh()
        with patch.object(shape, 'text', wraps=shape.text) as lettering:
            frservices.draw(shape, signs[0])
        rows = {call.args[0]: call for call in lettering.call_args_list}
        self.assertEqual(rows['Sortie 15'].args[1], rows['1000 m'].args[1])
        self.assertLess(rows['Sortie 15'].kwargs['x_offset'], rows['1000 m'].kwargs['x_offset'])

    def test_only_supported_mapped_amenities_are_posted(self):
        self.assertEqual(frservices.icons_for({}), ())
        self.assertEqual(frservices.icons_for({'fr_service_icons': ['made up']}), ())
        self.assertEqual(frservices.icons_for({'fr_service_icons': ['toilets', 'toilets']}), ('toilets',))
        self.assertEqual(frservices.icons_for({'fr_service_icons': ['coffee']}), ('coffee',))

    def test_rest_areas_do_not_acquire_facilities_from_their_class(self):
        self.assertEqual(_builder.park_icons({'highway': 'rest_area'}), set())
        self.assertEqual(_builder.park_icons({'highway': 'services'}), set())
        self.assertEqual(_builder.park_icons({'amenity': 'cafe'}), {'coffee'})
        self.assertEqual(_builder.park_icons({'amenity': 'parking', 'hgv': 'designated'}), {'truck_parking'})
        self.assertEqual(_builder.park_icons({'amenity': 'parking', 'access': 'private'}), set())
        tags = {'amenity': 'fuel', 'shop': 'convenience', 'toilets': 'yes'}
        self.assertEqual(_builder.park_icons(tags), {'fuel', 'shop', 'toilets'})
        self.assertEqual(_builder.primary(tags, _builder.park_icons(tags)), 'fuel')

    def test_next_area_class_tracks_the_inventory_and_node_fallback(self):
        sites, _, _ = frservices._inventory()
        ident = next(k for k, v in sites.items() if v['kind'] == 'rest_area')
        self.assertEqual(frservices.facility_kind(ident, 'services'), 'rest_area')
        self.assertEqual(frservices.facility_kind('missing', 'services'), 'services')
        self.assertTrue(all(set(site['icons']) <= frservices.ICONS.keys() for site in sites.values()))
        self.assertTrue(all(k in site['icons'] for site in sites.values() for k, x, y in site['pois']))

    def test_site_inventory_is_shared_by_approaches_and_buildings(self):
        from geodesy import EnuFrame

        frame = EnuFrame(45.16088, 1.44215)
        area, = frservices.areas(frame, (-500., -350., 500., 350.))
        self.assertEqual(area['kind'], 'services')
        self.assertTrue({'food', 'fuel', 'shop', 'truck_parking', 'toilets'}.issubset(area['icons']))
        self.assertIn('food', [poi[0] for poi in area['pois']])
        _, ramps = frservices._catalogue()
        for rid in (498333313, 772614098):
            row = ramps[rid]
            self.assertEqual(row['osm_site'], area['osm_site'])
            self.assertEqual(tuple(row['icons']), area['icons'])
            label = frservices._label({'fr_service_icons': ['coffee']}, row)
            self.assertEqual(frservices.icons_for(label), area['icons'])

    def test_opposite_service_areas_keep_distinct_pois_across_tiles(self):
        from geodesy import EnuFrame

        frame = EnuFrame(47.977, 1.859)
        areas = frservices.areas(frame, (-450., -600., 450., 600.))
        self.assertEqual(len(areas), 2)
        _, ramps = frservices._catalogue()
        for rid in (628028539, 1227215342):
            row = ramps[rid]
            area, = [a for a in areas if a['osm_site'] == row['osm_site']]
            self.assertEqual(tuple(row['icons']), area['icons'])
            self.assertTrue({'fuel', 'food', 'shop', 'truck_parking'}.issubset(area['icons']))
            self.assertEqual('charging' in area['icons'], rid == 1227215342)
            for y0, y1 in ((-600., 0.), (0., 600.)):
                part = frservices.areas(frame, (-450., y0, 450., y1))
                same, = [a for a in part if a['osm_site'] == row['osm_site']]
                np.testing.assert_array_equal(same['ring'], area['ring'])
                self.assertEqual(same['pois'], area['pois'])

    def test_blocked_advance_moves_to_one_neighbouring_tile_with_nominal_label(self):
        self.exit['exit']['label']['fr_services'] = ['Aire de Test']
        bridge = {'deck': True, 'n': [[-1000., -60., 7.], [-1000., 60., 7.]], 'w': 12.}
        boxes = [(-1200., -150., -990., 150.), (-990., -150., 0., 150.)]
        with patch('euguardrails.country_at', return_value='FR'):
            a, b = [frservices.placements(FRAME, [self.exit], self.context, box, flat, (bridge,), False, [])
                    for box in boxes]
        self.assertEqual(a, [])
        self.assertEqual([sign['distance'] for sign in b], list(COUNTDOWN))
        self.assertAlmostEqual(b[0]['advance_m'], 975.)
        self.assertAlmostEqual(b[0]['road_point'][0], -975., delta=.1)

    def test_fully_blocked_countdown_station_keeps_later_safe_positions(self):
        self.exit['exit']['label']['fr_services'] = ['Aire de Test']
        bridge = {'deck': True, 'n': [[-1000., -80., 7.], [-1000., 80., 7.]], 'w': 120.}
        with patch('euguardrails.country_at', return_value='FR'):
            actual = frservices.placements(FRAME, [self.exit], self.context, (-1200., -150., 0., 150.), flat,
                                           (bridge,), False, [])
        self.assertEqual([sign['distance'] for sign in actual], list(COUNTDOWN[1:]))
        self.assertEqual([sign['advance_m'] for sign in actual], [750., 500., 250.])

    def test_countdown_is_lower_and_relocates_with_a_measured_legend(self):
        self.exit['exit']['label']['fr_services'] = ['Aire de Test']
        box = (-1200., -150., 0., 150.)
        with patch('euguardrails.country_at', return_value='FR'):
            unblocked = frservices.placements(FRAME, [self.exit], self.context, box, flat, (), False, [])
            signs = frservices.placements(FRAME, [self.exit], self.context, box, flat, (), False, [unblocked[0]])
        self.assertEqual([sign['distance'] for sign in signs], ['925 m', *COUNTDOWN[1:]])
        self.assertEqual([sign['advance_m'] for sign in signs], [925., 750., 500., 250.])
        self.assertFalse(frservices.sightline_conflict(signs[0], unblocked[0]))
        self.assertAlmostEqual(signs[0]['bottom']-max(signs[0]['bases']), 1.30, delta=.02)

    def test_close_guides_keep_a_physically_clear_countdown_if_full_gap_cannot_fit(self):
        self.exit['exit']['label']['fr_services'] = ['Aire de Test']
        box = (-1200., -150., 0., 150.)
        with patch('euguardrails.country_at', return_value='FR'):
            initial, *_ = frservices.placements(FRAME, [self.exit], self.context, box, flat, (), False, [])
            other = [dict(initial, centre=[initial['centre'][0]+dx, *initial['centre'][1:]],
                          road_point=[initial['road_point'][0]+dx, initial['road_point'][1]])
                     for dx in (-90., -30., 30., 90.)]
            retained = frservices.placements(FRAME, [self.exit], self.context, box, flat, (), False, other)
        self.assertEqual([s['distance'] for s in retained], list(COUNTDOWN))

    def test_n118_fuel_and_exit_eight_keep_distinct_advance_stations(self):
        import exitsigns
        from geodesy import EnuFrame

        root = Path(frservices.__file__).with_name('data') / 'fr_signs'
        regional = railtags.SignTags(None, None, local=root)
        rows = regional.query(2.14, 48.69, 2.20, 48.75, kinds=('exit',))
        by_ramp = {row['exit']['ramp_id']: row for row in rows}
        fuel, city = [by_ramp[ramp] for ramp in (370956708, 718973719)]
        frame = EnuFrame(48.72, 2.17)
        changes = frservices.space_guide_stations(frame, [fuel, city], (-2500., -2500., 2500., 2500.))
        self.assertEqual(set(changes), {fuel['id'], city['id']})

        def station(row, distance):
            path = exitsigns._xy(frame, row['exit']['approach'])
            length = exitsigns._station(path, 1e12)[2]
            point, travel, _ = exitsigns._station(path, length - distance)
            return dict(centre=point, road_point=point, travel=travel)

        for city_d in changes[city['id']]:
            for fuel_d in (0., exitsigns.DECISION_M, *changes[fuel['id']]):
                self.assertFalse(frservices.sightline_conflict(station(city, city_d), station(fuel, fuel_d)))
        self.assertFalse(frservices.space_guide_stations(frame, [city], (-2500., -2500., 2500., 2500.)))

    def test_two_separate_raised_guides_can_gain_clearance_across_a_tile_edge(self):
        import exitsigns
        import frmotorway_layout
        import signlayout

        extra = self.exit['exit']
        oid = self.exit['id']
        path = exitsigns._xy(FRAME, extra['approach'])
        last = exitsigns._station(path, 1e12)
        point, travel, _ = exitsigns._station(path, last[2]-1000.)
        guide = dict(id=oid, kind='advance', label=extra['label'], road_point=point, travel=travel,
                     centre=[*point, 0.], advance_m=1000., distance='1000 m')
        neighbour = dict(guide, id=-42, centre=[point[0]+53., point[1], 0.],
                         road_point=[point[0]+53., point[1]], panels=[])

        def mounted(_, sign, *args, **kw):
            return dict(sign, centre=[*sign['road_point'], 0.], fr_advance_arm={})

        with (patch.object(frmotorway_layout, '_advance_sources', return_value=([guide], {oid: (path, last)})),
              patch.object(frmotorway_layout, '_share_advance_arms', return_value=[guide]),
              patch.object(frmotorway_layout, '_raise_advance', side_effect=mounted)):
            moved, = frmotorway_layout.advance_cantilevers(FRAME, [guide], [neighbour], {oid: self.exit}, {oid: []},
                                                          flat, (), area=(-1300., -100., -700., 100.))
        self.assertEqual((moved['distance'], moved['advance_m']), ('1050 m', 1050.))
        self.assertFalse(frservices.sightline_conflict(moved, neighbour))
        self.assertTrue(signlayout.owns((point[0]-10., -5., point[0]+10., 5.), moved))
        self.assertFalse(signlayout.owns((point[0]-70., -5., point[0]-10., 5.), moved))

    def test_all_known_amenities_fit_the_three_icon_rows(self):
        known = tuple(frservices.ICONS)
        self.assertEqual(frservices.icons_for({'fr_service_icons': known}), known)
        self.assertLess(frservices.size('Aire de Test', known)[1], 4.3)

    def test_offekerque_curly_apostrophe_draws_the_same_board_as_a_straight_one(self):
        def render(service):
            icons = ('parking', 'coffee', 'fuel')
            width, height = frservices.size(service, icons)
            sign = dict(service=service, distance='925 m', icons=icons, width=width, height=height,
                        centre=(0., 0., 3.), travel=(0., 1.), bottom=5., post_offsets=(-.32, .32),
                        bases=(3., 3.18))
            return frservices.mesh([sign], (0., 0., 0.))

        curly = render('Aire d’Offekerque')
        straight = render("Aire d'Offekerque")
        for actual, expected in zip(curly, straight):
            np.testing.assert_array_equal(actual, expected)

    def test_amenity_rows_are_mounted_to_grounded_uprights(self):
        def intersects(a, b):
            return all(abs(x-y) < h+k for x, y, h, k in zip(a[0], b[0], a[1], b[1]))

        for icons in (('toilets',), tuple(frservices.ICONS)):
            with self.subTest(icons=icons):
                name = 'Aire de Test'
                width, height = frservices.size(name, icons)
                sign = dict(service=name, distance='800 m', icons=icons, width=width, height=height,
                            centre=(0., 0., 3.), travel=(0., 1.), bottom=5., post_offsets=(-.32, .32),
                            bases=(3., 3.18))
                shape = signmesh.Mesh(sign['centre'])
                with (patch.object(shape, 'box', wraps=shape.box) as boxes,
                      patch.object(frservices, '_plate_icon', wraps=frservices._plate_icon) as plates):
                    frservices.draw(shape, sign)
                hardware = [call.args[1:] for call in boxes.call_args_list if call.args[0] == signmesh.METAL]
                posts = [part for part in hardware if part[1][2] > 1.]
                rails = [part for part in hardware if part[1][2] < .04]
                self.assertEqual(len(posts), 2)
                for (centre, extent), ground in zip(posts, sign['bases']):
                    self.assertAlmostEqual(centre[2]-extent[2], ground-sign['centre'][2]-.24)
                self.assertEqual([call.args[1] for call in plates.call_args_list],
                                 sorted(icons, key=lambda key: key != 'accessible'))
                for call in plates.call_args_list:
                    _, key, x, z, wide = call.args
                    panel = ((x, 0., z), (wide/2., frservices.PANEL_BACK_Y, .316))
                    brackets = [r for r in rails if abs(abs(r[0][2]-z)-.17) < 1e-7 and intersects(r, panel)]
                    self.assertEqual(len(brackets), 2)
                    if key == 'accessible':
                        mast, = [part for part in hardware if part not in posts and part not in rails]
                        self.assertTrue(all(intersects(rail, mast) for rail in brackets))
                        self.assertTrue(any(intersects(rail, mast) and all(intersects(rail, p) for p in posts)
                                            for rail in rails if rail not in brackets))
                    else:
                        self.assertTrue(all(intersects(rail, p) for rail in brackets for p in posts))

    def test_wc_is_closed_with_metal_edges_and_back(self):
        shape = signmesh.Mesh()
        frservices._plate_icon(shape, 'toilets', .75, 1., .94)
        metal = [shape.p[j] for i, tri in enumerate(shape.t) if shape.tm[i] == signmesh.METAL for j in tri]
        self.assertEqual(len(metal), 30)
        self.assertEqual({round(v[1], 5) for v in metal}, {frroadmesh.BOARD_FACE_Y, frservices.PANEL_BACK_Y})
        self.assertIn(signmesh.BLUE, shape.tm)
        self.assertIn(signmesh.print_ink(signmesh.WHITE), shape.tm)

    def test_multi_link_access_requires_one_directed_connection_into_area(self):
        coords = {1: (0., 0.), 2: (.001, 0.), 3: (.0015, .0004), 4: (.002, .0008), 5: (.002, .0003)}
        point = coords[4]
        ring = [(.0019, .0007), (.0021, .0007), (.0021, .0009), (.0019, .0009), (.0019, .0007)]
        index = {_builder.block(point): [('w40', point, ring, 'Aire de Test', 'rest_area', {'toilets'})]}
        main = [(10, (1, 2), {'highway': 'motorway'})]
        tags = {'highway': 'motorway_link', 'oneway': 'yes'}
        ramp = (20, (2, 3), tags)
        reverse_geometry = (30, (4, 3), dict(tags, oneway='-1'))
        result = _builder.connected_sites(index, main, [ramp, reverse_geometry], coords)
        hit, path = result[20]
        self.assertEqual((hit[2], path), ('w40', [2, 3, 4]))
        for links in ([reverse_geometry, (31, (3, 5), tags)], [(30, (4, 3), tags)],
                      [(30, (3, 2, 4), tags)]):
            self.assertEqual(_builder.connected_sites(index, main, [ramp, *links], coords), {})
