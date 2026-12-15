"""Native placement of the add-on's reviewed French approaches."""
from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import exitsigns
import frgantries
import frhighway_refs
import frhighwaysigns
import frroaddecor
import geodesy
import highwaysigns
import signmesh
import signroads


SIZE = (-1400., -1400., 1400., 1400.)


def flat(lat, lon):
    return np.zeros_like(lat)


def exit_site(ramp_id):
    return next(site for site in frhighway_refs.addon_catalogue()['exits']
                if site['review']['ramp_id'] == ramp_id)


class FrenchAddonReferenceTest(unittest.TestCase):
    def test_a40_reviewed_advance_gantry_loads_at_its_station(self):
        for ramp_id, lat, lon, metres, ref, through in (
            (652402708, 46.1285549, 5.5557175, 1000, '8', 'STRASBOURG'),
            (652402696, 46.1598618, 5.6512312, 150, '9', None),
        ):
            with self.subTest(ramp=ramp_id):
                site = exit_site(ramp_id)
                frame = geodesy.EnuFrame(lat, lon)
                box = (-65., -65., 65., 65.)
                raw = next(o for o in frhighway_refs.supplement([], frame, box) if o['id'] == -ramp_id)
                obj, = frhighway_refs.enrich([raw])
                source = obj['exit']
                way = site['review'].get('main_aliases', [source['main_id']])[0]
                self.assertIn(way, source['main_ids'])
                path = exitsigns._xy(frame, source['approach'])
                pavement = (f'osm:w{way}:0', signroads.Spec(13., 'motorway', True, 1, False),
                            np.c_[path, np.zeros(len(path))], 13.)
                context = SimpleNamespace(pavements=lambda *_: [pavement])
                sides, raised = highwaysigns.guide_layout(frame, [obj], context, box, flat, mph=False, french=True)
                sign, = [s for s in raised if s['distance'] == f'{metres} m']
                self.assertFalse([s for s in sides if s['distance'] == f'{metres} m'])
                main = [p for p in sign['panels'] if not p['exit']]
                if through:
                    self.assertIn(through, main[0]['label']['names'])
                    self.assertEqual(main[0]['fr_plan']['lane_distance'], '1000 m')
                else:
                    self.assertFalse(main)
                    self.assertEqual(sign['fr_lane_control'], 2)
                    self.assertEqual(sign['fr_lane_speeds'], (110, 110))
                exit_panel, = [p for p in sign['panels'] if p['exit']]
                self.assertEqual(exit_panel['label']['ref'], ref)
                mesh = frhighwaysigns.build([], [sign], (0., 0., 0.))
                self.assertIsNotNone(mesh)
                if not through:
                    materials, index = mesh[3:]
                    self.assertIn(materials.index(frroaddecor.LED_RED), index)
                    self.assertIn(materials.index(frroaddecor.LED_AMBER), index)
                    self.assertLess(index.max(), len(materials))
                    # Force the photographed side-by-side assembly to exceed
                    # the safe width, then check the shorter stacked mount.
                    fit_ground = frgantries.fit_ground

                    def narrow(frame, pave, match, elev, chunks, faces, **options):
                        if faces[1] <= 6.:
                            return fit_ground(frame, pave, match, elev, chunks, faces, **options)

                    with patch.object(frgantries, 'fit_ground', side_effect=narrow):
                        _, raised = highwaysigns.guide_layout(frame, [obj], context, box, flat,
                                                              mph=False, french=True)
                    compact, = [s for s in raised if s['distance'] == '150 m']
                    panel, = compact['panels']
                    self.assertTrue(panel['fr_lane_stacked'])
                    self.assertAlmostEqual(panel['height'], panel['fr_plan']['height']+frhighwaysigns.LANE_STACK_RISE_M)
                    mesh = frhighwaysigns.build([], [compact], (0., 0., 0.))
                    rings = mesh[1][mesh[4] == mesh[3].index(frroaddecor.LED_RED)]
                    self.assertGreater(len(rings), 0)
                    self.assertLess(mesh[0][rings, 2].max(), compact['bottom'] + frhighwaysigns.LANE_STACK_RISE_M)

    def test_a40_eastbound_has_two_distinct_roadside_boards_on_the_same_way(self):
        frame = geodesy.EnuFrame(46.128389, 5.5554524)
        box = (-65., -65., 65., 65.)
        sources = [obj for obj in frhighway_refs.supplement([], frame, box) if 'through' in obj]
        self.assertEqual(len(sources), 2)
        source = sources[0]['through']
        path = exitsigns._xy(frame, source['approach'])
        spec = signroads.Spec(13., 'motorway', True, 1, False)
        pavement = ('osm:w156266182:0', spec, np.c_[path, np.zeros(len(path))], spec.width)
        context = SimpleNamespace(pavements=lambda *_: [pavement])
        roadside, overhead = highwaysigns.guide_layout(frame, sources, context, box, flat, mph=False, french=True)
        self.assertFalse(overhead)
        self.assertEqual(len(roadside), 2)
        advance, = [s for s in roadside if s['label'].get('fr_advance_distance')]
        plan, _ = frhighwaysigns.roadside_stacks(advance)[0]
        self.assertEqual((plan['panels'][0]['ref'], plan['panels'][0]['distance']), ('9', '8'))
        self.assertLess(plan['width'], 3.5)
        distance, = [s for s in roadside if s['id'] != advance['id']]
        self.assertEqual(distance['label']['distances'], ['391', '67', '69'])

    def test_a6_exit_29_is_a_three_post_northbound_advance_stack(self):
        frame = geodesy.EnuFrame(46.1088398, 4.7589250)
        box = (-65., -65., 65., 65.)
        obj, = [obj for obj in frhighway_refs.supplement([], frame, box)
                if obj.get('through', {}).get('label', {}).get('fr_advance_distance') == '20']
        source = obj['through']
        xy = exitsigns._xy(frame, source['approach'])
        spec = signroads.Spec(15., 'motorway', True, 1, False)
        self.assertIn(665397526, source['main_ids'])

        def place(path):
            pavement = ('osm:w665397526:0', spec, np.c_[path, np.zeros(len(path))], spec.width)
            context = SimpleNamespace(pavements=lambda *_: [pavement])
            return highwaysigns.guide_layout(frame, [obj], context, box, flat, mph=False, french=True)

        roadside, overhead = place(xy)
        sign, = roadside
        self.assertFalse(overhead)
        self.assertEqual(sign['post_offsets'], [-.32, 0., .32])
        self.assertEqual(len(sign['bases']), 3)
        self.assertGreater(sign['travel'][1], .75)
        self.assertEqual(place(xy[::-1]), ([], []))

        plan, _ = frhighwaysigns.roadside_stacks(sign)[0]
        header, green, white = plan['panels']
        self.assertEqual((header['ref'], header['distance'], header['numbered_badge']), ('29', '20', True))
        self.assertEqual([p['colour'] for p in plan['panels']], ['white', 'green', 'white'])
        self.assertEqual(green['names'], ['BOURG ᴱᴺ B.', 'MOULINS', 'MÂCON-CENTRE'])
        self.assertEqual(white['names'], ['CHAROLLES', 'PONT ᴰᴱ VEYLE', 'CHARNAY ᴸᴱˢ MÂCON'])
        self.assertEqual(green['symbols'], white['symbols'])
        self.assertEqual(green['symbols'].count('motorway'), 1)
        glyphs, *_ = frhighwaysigns.legend_shape(green['names'][-1], 'fr_motorway', green['italic_suffix'])
        self.assertEqual([glyph[-1] for glyph in glyphs], [False]*6 + [True]*6)
        self.assertFalse(plan['route_rows'])
        self.assertIsNotNone(frhighwaysigns.build(roadside, overhead, (0., 0., 0.)))

    def test_a6_exit_29_short_advance_restores_the_mapped_six_legends(self):
        source = dict(ramp_id=554955920, approach=[[4.788509, 46.280362], [4.789156, 46.283364]],
                      main_ids=[665391143], label=dict(ref='29', names=['Bourg-en-Bresse', 'Moulins', 'Mâcon-centre'],
                                                     routes=[]))
        obj = dict(id=-554955920, exit=source)
        got, = frhighway_refs.enrich([obj])
        label = got['exit']['label']
        self.assertEqual(len(label['names']), 6)
        face = frhighwaysigns.compose(label, True, '500 m', roadside=True)
        header, green, white = face['panels']
        self.assertEqual(header['distance'], '500 m')
        self.assertEqual([(p['colour'], len(p['names'])) for p in (green, white)], [('green', 3), ('white', 3)])
        for change in (dict(ramp_id=1426200183), dict(approach=source['approach'][::-1])):
            other = dict(obj, exit=dict(source, **change))
            self.assertEqual(frhighway_refs.enrich([other]), [other])

    def test_dijon_guides_use_the_verified_westbound_carriageway(self):
        expected = {
            1482090049: 'ZAE Bois Guillaume',
            1482395468: 'Couternon',
            1482090054: 'Varois-et-Chaignot',
        }
        for ramp, name in expected.items():
            with self.subTest(ramp=ramp):
                site = exit_site(ramp)
                source = site['source']
                lon, lat = site['review']['junction']
                frame = geodesy.EnuFrame(lat, lon)
                obj = next(o for o in frhighway_refs.supplement([], frame, SIZE) if o['id'] == -ramp)
                obj, = frhighway_refs.enrich([obj])
                self.assertEqual(obj['exit']['label']['names'], [name])
                self.assertEqual(obj['exit']['label']['ref'], '')
                self.assertEqual(obj['exit']['side'], 1)

                def row(way, path, link):
                    xy = exitsigns._xy(frame, path)
                    spec = signroads.Spec(10. if not link else 6., 'trunk', True, 1, link)
                    return f'osm:w{way}:0', spec, np.c_[xy, np.zeros(len(xy))], spec.width

                main = row(source['main_id'], source['approach'], False)
                link = row(ramp, source['ramp'], True)
                toward = main[2][-1, :2] - main[2][-2, :2]
                left = 11. * np.array([-toward[1], toward[0], 0.]) / np.linalg.norm(toward)
                opposite = ('osm:w9000:0', main[1], main[2][::-1] + left, main[3])
                context = SimpleNamespace(pavements=lambda *_: [main, opposite, link])
                _, raised = highwaysigns.guide_layout(frame, [obj], context, SIZE, flat, mph=False, french=True)
                decisions = [s for s in raised if any(p.get('kind') == 'decision' for p in s['panels'])]
                sign, = decisions
                self.assertLess(sign['travel'][0], 0.)

                wrong = (main[0], main[1], main[2][::-1], main[3])
                context = SimpleNamespace(pavements=lambda *_: [wrong, opposite, link])
                _, raised = highwaysigns.guide_layout(frame, [obj], context, SIZE, flat, mph=False, french=True)
                self.assertFalse(raised)

                mapped = dict(obj, exit=dict(source, label=dict(source['label'], names=['Mapped destination'])))
                merged = frhighway_refs.supplement([mapped], frame, SIZE)
                current, = [o for o in merged if o.get('exit', {}).get('ramp_id') == ramp]
                self.assertIs(current, mapped)
                self.assertEqual(frhighway_refs.enrich([current]), [mapped])
                country = SimpleNamespace(codes_at=lambda points: ['FR'] * len(points))
                self.assertEqual(highwaysigns._merge_french([obj], [mapped], country), [mapped])

    def test_couternon_spelling_correction_matches_the_existing_legend(self):
        site = exit_site(4954700)
        source = site['source']
        for before, after in ((['Courternon'], ['Couternon']),
                              (['Couternon', 'Another mapped destination'], ['Couternon', 'Another mapped destination'])):
            obj = dict(id=-4954700, exit=dict(source, label=dict(source['label'], names=before)))
            corrected, = frhighway_refs.enrich([obj])
            self.assertEqual(corrected['exit']['label']['names'], after)

    def test_d941_uses_exact_directed_ramp_and_retains_industrial_panel(self):
        site = exit_site(192012422)
        source = site['source']
        obj = dict(id=-192012422, exit=deepcopy(source))
        got, = frhighway_refs.enrich([obj])
        self.assertEqual(got['exit']['fr_reference'], 'd301-d941-east')
        self.assertEqual(got['exit']['label']['fr_blocks'][-1]['names'], ['Z.I. DE RUITZ'])
        for change in (
            dict(ramp_id=192012423),
            dict(approach=source['approach'][::-1]),
        ):
            other = dict(obj, exit=dict(obj['exit'], **change))
            self.assertEqual(frhighway_refs.enrich([other]), [other])
        self.assertNotIn('fr_blocks', obj['exit']['label'])

    def test_live_ramp_wins_and_fallback_uses_real_source_pavement(self):
        site = exit_site(192012422)
        lon, lat = site['review']['junction']
        frame = geodesy.EnuFrame(lat, lon)
        source = site['source']
        live = dict(id=987, exit=source)
        supplemented = frhighway_refs.supplement([live], frame, SIZE)
        matching = [obj for obj in supplemented if obj.get('exit', {}).get('ramp_id') == source['ramp_id']]
        self.assertEqual(matching, [live])

        def row(way, path, link):
            xy = exitsigns._xy(frame, path)
            width = 6. if link else 10.
            spec = signroads.Spec(width, 'trunk', True, 1, link)
            return f'osm:w{way}:0', spec, np.c_[xy, np.zeros(len(xy))], width

        rows = [row(source['main_ids'][-1], source['approach'], False), row(source['ramp_id'], source['ramp'], True)]
        obj = next(o for o in frhighway_refs.supplement([], frame, SIZE) if o['id'] == -192012422)
        obj, = frhighway_refs.enrich([obj])
        context = SimpleNamespace(pavements=lambda *_: rows)
        roadside, raised = highwaysigns.guide_layout(frame, [obj], context, SIZE, flat, mph=False, french=True)
        sign, = raised
        self.assertEqual(sign['fr_support'], 'cantilever')
        self.assertFalse(any(s['kind'] == 'decision' for s in roadside))
        self.assertGreaterEqual(sign['bottom'] - sign['centre'][2], 6.)
        plan = sign['panels'][0]['fr_plan']
        self.assertEqual(plan['panels'][0]['route_ref'], 'D941')
        self.assertEqual(plan['panels'][-1]['names'], ['Z.I. DE RUITZ'])

        rows[0] = ('osm:w9999:0', *rows[0][1:])
        missing, raised = highwaysigns.guide_layout(frame, [obj], context, SIZE, flat, mph=False, french=True)
        self.assertFalse(any(s['kind'] == 'decision' for s in missing))
        self.assertFalse(raised)

    def test_a5_reference_updates_same_way_and_respects_published_distances(self):
        site = next(site for site in frhighway_refs.addon_catalogue()['through']
                    if site['name'] == 'a5-verrieres-east-distance')
        through = site['source']
        lon, lat = through['point']
        frame = geodesy.EnuFrame(lat, lon)
        current_label = dict(ref='', names=['Mulhouse', 'Lyon', 'Dijon'], routes=['A5', 'E54'])
        live = dict(id=1, through=dict(through, label=current_label))
        unrelated = dict(id=2, through=dict(through, label=dict(current_label, names=['Paris']),
                                           main_ids=[2]))
        actual = frhighway_refs.supplement([live, unrelated], frame, SIZE)
        self.assertEqual(len(actual), 2)
        self.assertEqual(actual[0]['through']['label']['distances'], ['370', '355', '165', '225', '85'])
        self.assertIs(actual[1], unrelated)

        current_label['distances'] = ['367', '350', '160']
        self.assertIs(frhighway_refs.supplement([live], frame, SIZE)[0], live)
        fallback, = frhighway_refs.supplement([], frame, SIZE)
        self.assertEqual(fallback['through']['main_ids'], [413385630])

    def test_calais_split_uses_two_through_and_two_branch_arrows(self):
        site = exit_site(4133387)
        obj = dict(id=-4133387, exit=site['source'])
        got, = frhighway_refs.enrich([obj])
        extra = got['exit']
        panels = frhighwaysigns.planned_panels(extra['through_label'], extra['label'],
                                              int(extra['main_tags']['lanes']), '', 1)
        plan = frhighwaysigns.finalize(dict(panels=panels))
        left, right = plan['panels']
        self.assertLess(left['offset'], 0.)
        self.assertGreater(right['offset'], 0.)
        self.assertEqual(left['fr_plan']['panels'][-1]['arrow_lanes'], 2)
        self.assertEqual(right['fr_plan']['panels'][-1]['arrow_lanes'], 2)
        self.assertTrue(all(block['toll'] for block in right['fr_plan']['panels']))

        mesh = signmesh.Mesh()
        with patch.object(mesh, 'text', wraps=mesh.text) as text:
            frhighwaysigns.draw(mesh, left['fr_plan'])
            self.assertFalse(any(call.args[0] == 'péage' for call in text.call_args_list))
            frhighwaysigns.draw(mesh, right['fr_plan'])
        fees = [call for call in text.call_args_list if call.args[0] == 'péage']
        self.assertEqual(len(fees), 3)
        self.assertTrue(all(call.args[3] >= .28 and call.kwargs['white'] for call in fees))
        triangles = np.asarray(mesh.p)[np.asarray(mesh.t)]
        printed = np.all(np.isclose(triangles[:, :, 1], frhighwaysigns.INSET_LEGEND_Y), axis=1)
        self.assertNotIn(frhighwaysigns.BLUE_INK, np.asarray(mesh.tm)[printed])
        glyph = printed & (np.asarray(mesh.tm) == signmesh.print_ink(signmesh.GLYPH_WHITE))
        for call, panel in zip(fees, right['fr_plan']['panels']):
            z = call.args[1]
            height = frhighwaysigns.TOLL_BADGE_HEIGHT
            self.assertGreater(z-height/2, panel['bottom']+(.90 if panel['arrow_lanes'] else 0.))
            self.assertLess(z+height/2, panel['top']-panel['margin']-panel['cap'])
            vertices = triangles[glyph & (np.abs(triangles[:, :, 2].mean(axis=1)-z) < .20)]
            self.assertGreater(len(vertices), 0)
            winding = np.cross(vertices[:, 1]-vertices[:, 0], vertices[:, 2]-vertices[:, 0])
            self.assertTrue(np.all(winding[:, 1] < 0.))

    def calais_geometry(self):
        split, port = (exit_site(ramp) for ramp in (4133387, 529047049))
        lon, lat = split['review']['junction']
        frame = geodesy.EnuFrame(lat, lon)
        a, b = split['source'], port['source']
        i = b['approach'].index(split['review']['junction'])

        def row(wid, path, width, link=False):
            points = exitsigns._xy(frame, path)
            spec = signroads.Spec(width, 'motorway', True, 1, link)
            return f'osm:w{wid}:0', spec, np.c_[points, np.zeros(len(points))], width

        rows = [row(322160222, a['approach'], 19.), row(238852059, b['approach'][i:], 12.),
                row(4133387, a['ramp'], 12., True), row(529047049, b['ramp'], 6., True)]
        context = SimpleNamespace(pavements=lambda *_: rows)
        objects = frhighway_refs.enrich(frhighway_refs.supplement([], frame, SIZE))
        approach = exitsigns._xy(frame, b['approach'])
        length = exitsigns._station(approach, 1e12)[2]
        point, direction, _ = exitsigns._station(approach, length-500.)
        return frame, objects, context, point, direction

    def test_calais_advance_and_both_lane_stacks_share_the_measured_support(self):
        frame, objects, context, point, direction = self.calais_geometry()
        across = np.array([direction[1], -direction[0]])

        def bank(lat, lon):
            x, y, _ = frame.geodetic_to_enu(lat, lon, 0.)
            offset = (np.c_[x, y]-point) @ across
            return np.where((offset > 2.5) & (offset < 5.5), 4., 0.)

        roadside, gantries = highwaysigns.guide_layout(frame, objects, context, SIZE, bank, mph=False, french=True)
        shared = next(sign for sign in gantries if sign['id'] == -4133387)
        self.assertEqual(shared['fr_pavement'], 'osm:w322160222:0')
        np.testing.assert_allclose(shared['centre'][:2], point, atol=.03)
        self.assertGreater(shared['bottom']-shared['centre'][2], 9.9)
        left, right = shared['panels']
        self.assertEqual([panel['fr_plan']['panels'][-1]['arrow_lanes'] for panel in (left, right)], [2, 2])
        self.assertEqual(left['fr_advance_plan']['panels'][0]['ref'], '47')
        self.assertEqual(left['fr_advance_plan']['panels'][0]['distance'], '500 m')
        self.assertFalse(left['fr_advance_plan']['panels'][0]['exit_arrow'])
        self.assertGreater(left['fr_advance_raise'], left['fr_plan']['height'])
        self.assertTrue(any(sign['id'] == -529047049 for sign in gantries))
        self.assertFalse(any(sign['id'] == -529047049 and sign['distance'] == '500 m' for sign in roadside))

        west = (-1400., -1400., point[0], 1400.)
        east = (point[0], -1400., 1400., 1400.)
        tiles = [highwaysigns.guide_layout(frame, list(reversed(objects)), context, box, bank, mph=False, french=True)
                 for box in (west, east)]
        self.assertEqual(sum('fr_advance_plan' in s['panels'][0] for tile in tiles for s in tile[1]), 1)
        self.assertFalse(any(sign['id'] == -529047049 and sign['distance'] == '500 m' for tile in tiles for sign in tile[0]))

    def test_calais_span_blockage_keeps_separate_advance_and_lane_supports(self):
        frame, objects, context, point, direction = self.calais_geometry()
        across = np.array([direction[1], -direction[0]])
        a, b = point+across*7.-direction*6., point+across*7.+direction*6.
        deck = {'deck': True, 'n': [[*a, 8.], [*b, 8.]], 'w': 1.}
        roadside, gantries = highwaysigns.guide_layout(frame, objects, context, SIZE, flat,
                                                       chunks=[deck], mph=False, french=True)
        self.assertFalse(any('fr_advance_plan' in panel for sign in gantries for panel in sign['panels']))
        self.assertTrue(any(sign['id'] == -4133387 for sign in gantries))
        self.assertTrue(any(sign['id'] == -529047049 and sign['distance'] == '500 m' for sign in roadside))
        retained, = [s for s in roadside if s['distance'] == '500 m' and s['id'] == -529047049]
        np.testing.assert_allclose(retained['road_point'][:2], point, atol=.03)
        self.assertNotIn('fr_advance_arm', retained)
        self.assertEqual(retained['fr_sight']['lanes'], 4)
        self.assertGreaterEqual(retained['fr_sight']['seconds'], 2.)


if __name__ == '__main__':
    unittest.main()
