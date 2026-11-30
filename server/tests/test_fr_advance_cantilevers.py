"""One-sided French exit-advance supports and the clear-ground fallback."""
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from test_sign_layout import BOX, FRAME, fixture, flat, ll
import exitsigns
import frhighway_refs
import frhighwaysigns
import frmotorway_layout
import geodesy
import highwaysigns
import signmesh
import signroads


class AdvanceCantileverTest(unittest.TestCase):
    def setUp(self):
        objs, self.rows, self.context = fixture()
        self.source = objs[1]
        self.source['exit']['main_tags'] = {'highway': 'motorway', 'ref': 'A630'}

    def layout(self, *, box=BOX, chunks=()):
        return highwaysigns.guide_layout(FRAME, [self.source], self.context, box, flat,
                                         chunks=chunks, mph=False, french=True)

    def test_numbered_advance_uses_one_clear_right_post_and_raised_face(self):
        self.source['exit']['label'] = {'ref': '18', 'names': [
            'LÉOGNAN', 'CADAUJAC', "VILLENAVE D'ORNON"], 'routes': []}
        roadside, _ = self.layout()
        signs = [s for s in roadside if s['kind'] == 'advance']
        self.assertEqual({s['distance'] for s in signs}, {'500 m', '1000 m'})
        for s in signs:
            arm = s['fr_advance_arm']
            centre = np.asarray(s['centre'][:2])
            direction = np.asarray(s['travel'])
            right = np.array([direction[1], -direction[0]])
            post = centre+right*arm['post']
            self.assertFalse(exitsigns._clear(centre, 0., exitsigns._outlines(self.rows)))
            self.assertTrue(exitsigns._clear(post, .8, exitsigns._outlines(self.rows)))
            self.assertGreaterEqual(s['bottom']-exitsigns._ground_z(FRAME, flat, s['road_point']), 6.-1e-6)
            self.assertGreater(arm['post'], s['width']/2)
            self.assertLess(arm['post']-arm['left'], 10.01)
            pts, _, _, _, mats = frhighwaysigns.build([s], [], (0., 0., 0.))
            self.assertIn(signmesh.METAL, mats)
            ground = pts[pts[:, 2] < s['bottom']-1.]
            self.assertTrue(len(ground))
            self.assertTrue(np.all(np.linalg.norm(ground[:, :2]-post, axis=1) < .8))

    def test_unnumbered_service_area_keeps_legend_and_single_tile_owner(self):
        self.source['exit']['label'] = {'ref': '', 'names': ['AIRE DE THOUARS NORD'], 'routes': []}
        sides, _ = self.layout()
        sign = next(s for s in sides if s['distance'] == '1000 m')
        self.assertIn('fr_advance_arm', sign)
        panel = frhighwaysigns.compose(sign['label'], True, sign['distance'], roadside=True)['panels'][0]
        self.assertEqual(panel['ref'], '')
        self.assertEqual(panel['distance'], '1000 m')
        tiled = [s for a, b in ((-1300., -1000.), (-1000., -850.))
                 for s in self.layout(box=(a, -60., b, 60.))[0]
                 if s['distance'] == '1000 m']
        self.assertEqual(tiled, [sign])

    def test_deck_across_arm_keeps_original_shoulder_board(self):
        self.source['exit']['label'] = {'ref': '', 'names': ['Aire de Thouars Nord'], 'routes': []}
        deck = {'deck': True, 'n': [[-503., -3.4, 7.], [-497., -3.4, 7.]], 'w': 1.}
        sides, _ = self.layout(chunks=[deck])
        sign = next(s for s in sides if s['distance'] == '500 m')
        self.assertNotIn('fr_advance_arm', sign)
        self.assertTrue(exitsigns._clear(np.asarray(sign['centre'][:2]), sign['width']/2+.5,
                                         exitsigns._outlines(self.rows)))

    def test_blocked_right_shoulder_uses_a_full_span_with_two_clear_feet(self):
        self.source['exit']['label'] = {'ref': '18', 'names': ['VILLENAVE D’ORNON'], 'routes': []}
        service = signroads.Spec(4., 'service', True, 1)
        self.rows.append(('service-road', service, np.array([[-1200., -9., 0.], [-800., -9., 0.]]), 4.))
        sides, _ = self.layout()
        sign = next(s for s in sides if s['distance'] == '1000 m')
        arm = sign['fr_advance_arm']
        centre = np.asarray(sign['centre'][:2])
        right = np.array([sign['travel'][1], -sign['travel'][0]])
        feet = [centre+right*arm[field] for field in ('left_post', 'post')]
        self.assertTrue(all(exitsigns._clear(p, .65, exitsigns._outlines(self.rows)) for p in feet))
        mesh = frhighwaysigns.build([sign], [], (0., 0., 0.))
        ground = mesh[0][mesh[0][:, 2] < sign['bottom']-1.]
        self.assertTrue(all(np.any(np.linalg.norm(ground[:, :2]-p, axis=1) < .8) for p in feet))

    def test_thouars_fixture_fills_missing_index_row_and_leaves_live_names_alone(self):
        frame = geodesy.EnuFrame(44.78516, -.59265)
        box = (-100., -100., 100., 100.)
        fallback = frhighway_refs.supplement([], frame, box)
        row = next(row for row in fallback if row['exit']['ramp_id'] == 1249930850)
        self.assertEqual(row['exit']['label']['names'], ['Aire de Thouars Nord'])
        live = dict(row, exit=dict(row['exit'], fr_bundled=False))
        self.assertEqual(frhighway_refs.supplement([live], frame, box), [live])
        self.assertEqual(frhighway_refs.enrich([live]), [live])


class SharedAdvanceTest(unittest.TestCase):
    box = (-700., -1100., 700., 700.)

    def setUp(self):
        self.frame = geodesy.EnuFrame(50.94180, 1.90587)
        supplied = frhighway_refs.supplement([], self.frame, self.box)
        self.sources = frhighway_refs.enrich([obj for obj in supplied if obj['id'] in (-27497365, -27497282)])
        tunnel, dunkerque = (next(obj['exit'] for obj in self.sources if obj['id'] == -wid)
                             for wid in (27497365, 27497282))

        def pavement(wid, path, width, link=False):
            xy = exitsigns._xy(self.frame, path)
            return (f'osm:w{wid}:0', signroads.Spec(width, 'motorway', True, 1, link),
                    np.c_[xy, np.zeros(len(xy))], width)

        self.rows = signroads.Pavements([
            pavement(724298542, tunnel['approach'], 10.6),
            pavement(27497163, dunkerque['approach'][3:], 10.6),
            pavement(27497365, tunnel['ramp'], 6., True),
            pavement(27497282, dunkerque['ramp'], 6., True),
        ])
        self.context = SimpleNamespace(pavements=lambda *_: self.rows)
        self.stations = []
        for obj, distance in ((tunnel, 500.), (dunkerque, 1000.)):
            approach = exitsigns._xy(self.frame, obj['approach'])
            _, _, length = exitsigns._station(approach, 1e12)
            point, self.travel, _ = exitsigns._station(approach, length-distance)
            self.stations.append(point)

    def layout(self, box=None, chunks=()):
        return highwaysigns.guide_layout(self.frame, self.sources, self.context, box or self.box, flat,
                                         chunks=chunks, mph=False, french=True)[0]

    def test_calais_pair_keeps_separate_legends_and_shares_one_post(self):
        signs, overheads = highwaysigns.guide_layout(self.frame, self.sources, self.context, self.box, flat,
                                                     mph=False, french=True)
        (shared,) = signs
        self.assertEqual(overheads, [])
        self.assertIn('fr_advance_partners', shared)
        self.assertLess(np.linalg.norm(self.stations[0]-self.stations[1]), 6.)
        self.assertTrue(all(np.linalg.norm(shared['road_point']-point) < 3. for point in self.stations))
        stacks = frhighwaysigns.roadside_stacks(shared)
        self.assertEqual([p['panels'][0]['distance'] for p, _ in stacks], ['1000 m', '500 m'])
        self.assertEqual(stacks[0][0]['routes'], ['A16'])
        self.assertIn('TUNNEL SOUS LA MANCHE', [name for panel in stacks[1][0]['panels'] for name in panel['names']])
        self.assertFalse(any(sign['id'] == -27497365 and sign['distance'] == '500 m' for sign in signs))
        arm = shared['fr_advance_arm']
        right = np.array([shared['travel'][1], -shared['travel'][0]])
        post = np.asarray(shared['centre'][:2])+arm['post']*right
        self.assertTrue(exitsigns._clear(post, .8, exitsigns._outlines(self.rows)))
        points = frhighwaysigns.build([shared], [], (0., 0., 0.))[0]
        low = points[points[:, 2] < shared['bottom']-1.]
        self.assertGreater(len(low), 0)
        self.assertTrue(np.all(np.linalg.norm(low[:, :2]-post, axis=1) < .8))

        seam = shared['centre'][1]
        tiles = [self.layout((-700., a, 700., b)) for a, b in ((-1100., seam), (seam, 700.))]
        self.assertEqual(sum('fr_advance_partners' in s for tile in tiles for s in tile), 1)
        self.assertFalse(any(s['id'] == -27497365 and s['distance'] == '500 m' for tile in tiles for s in tile))

    def test_bridge_under_span_keeps_both_advance_boards(self):
        right = np.array([self.travel[1], -self.travel[0]])
        middle = np.mean(self.stations, axis=0)+4.5*right
        a, b = middle-self.travel*10., middle+self.travel*10.
        deck = {'deck': True, 'n': [[*a, 7.], [*b, 7.]], 'w': 1.}
        signs = self.layout(chunks=[deck])
        self.assertFalse(any('fr_advance_partners' in sign for sign in signs))
        instances = {(sign['id'], sign['distance']) for sign in signs}
        self.assertTrue({(-27497365, '500 m'), (-27497282, '1000 m')} <= instances)

    def test_fallback_records_never_override_matching_live_ramps(self):
        live = [dict(obj, exit=dict(obj['exit'], fr_bundled=False, fr_reference='')) for obj in self.sources]
        for obj in live:
            obj['exit'].pop('fr_advance_only_m')
        supplied = frhighway_refs.supplement(live, self.frame, self.box)
        self.assertEqual([obj for obj in supplied if obj['id'] in (-27497365, -27497282)], live)
        self.assertEqual(frhighway_refs.enrich(live), live)

    def test_three_nearby_faces_share_one_support_and_keep_pairs_when_needed(self):
        def layout(last=8., chunks=()):
            _, rows, _ = fixture()
            rows = rows[:1]
            sources = []
            for i, end in enumerate((0., -492., last)):
                wid = 220+i
                ramp = np.array([[end, 0., 0.], [end+80., -80., 0.], [end+160., -160., 0.]])
                rows.append((f'osm:w{wid}:0', signroads.Spec(6., 'motorway', True, 1, True), ramp, 6.))
                extra = dict(label=dict(ref=str(11+i), names=[f'Destination {i+1}'], routes=[]), side=1,
                             approach=[ll(-1900., 0.), ll(end, 0.)], ramp=[ll(*p[:2]) for p in ramp],
                             main_ids=[100], ramp_id=wid, main_tags={'highway': 'motorway'})
                sources.append(dict(id=-wid, exit=extra))
            context = SimpleNamespace(pavements=lambda *_: rows)
            sides, _ = highwaysigns.guide_layout(FRAME, sources, context, BOX, flat,
                                                chunks=chunks, mph=False, french=True)
            return [s for s in sides if s['kind'] == 'advance'
                    and -1075. < s.get('fr_spacing_owner', s['road_point'])[0] < -925.]

        triple, = layout()
        self.assertIn('fr_advance_arm', triple)
        self.assertEqual(len(triple['fr_advance_partners']), 2)
        expected = {('11', '1000 m'), ('12', '500 m'), ('13', '1000 m')}

        def headers(signs):
            return {(plan['panels'][0]['ref'], plan['panels'][0]['distance'])
                    for sign in signs for plan, _ in frhighwaysigns.roadside_stacks(sign)}

        self.assertEqual(headers([triple]), expected)
        self.assertIsNotNone(frhighwaysigns.build([triple], [], (0., 0., 0.)))
        wider, = layout(last=48.)
        self.assertEqual(headers([wider]), expected)

        # Interrupt the three-station midpoint but leave the close pair at -992 m clear.
        bridge = {'deck': True, 'n': [[-995., -4.4, 7.], [-994.35, -4.4, 7.]], 'w': .4}
        for separate, moved_ref, metres, branch_end in ((layout(chunks=[bridge]), '11', 925., 0.),
                                                        (layout(last=51.), '13', 950., 51.)):
            pair, = [s for s in separate if s.get('fr_advance_partners')]
            moved, = [s for s in separate if 'fr_spacing_owner' in s]
            posted = {ref: distance for ref, distance in expected}
            posted[moved_ref] = f'{metres:g} m'
            self.assertEqual(headers(separate), set(posted.items()))
            self.assertEqual(headers([pair]), {item for item in expected if item[0] != moved_ref})
            self.assertEqual((moved['label']['ref'], moved['advance_m']), (moved_ref, metres))
            self.assertAlmostEqual(moved['road_point'][0], branch_end-metres, delta=.1)
            self.assertGreaterEqual(abs(moved['road_point'][0]-pair['road_point'][0]), 60.)

    def test_alternate_distance_only_appears_on_a_shared_verified_carriageway(self):
        _, rows, _ = fixture()
        rows = [('osm:w150:stale', *rows[0][1:])]
        objects = []
        for wid, end, name, ref in ((201, 0., 'Nîmes-Centre', ''), (202, 252., 'Alès', '25')):
            ramp = np.array([[end, 0., 0.], [end+80., -80., 0.], [end+160., -160., 0.]])
            rows.append((f'osm:w{wid}:0', signroads.Spec(6., 'motorway', True, 1, True), ramp, 6.))
            objects.append(dict(id=-wid, exit=dict(label=dict(ref=ref, names=[name], routes=[]), side=1,
                approach=[ll(-1900., 0.), ll(end, 0.)], ramp=[ll(*p[:2]) for p in ramp], main_ids=[100],
                ramp_id=wid, main_tags={'highway': 'motorway'})))
        context = SimpleNamespace(pavements=lambda *_: rows)
        box = (-550., -50., -450., 50.)
        sides, _ = highwaysigns.guide_layout(FRAME, objects, context, box, flat, mph=False, french=True)
        shared, = [sign for sign in sides if sign['kind'] == 'advance']
        self.assertIn('fr_advance_arm', shared)
        self.assertEqual(shared['distance'], '750 m')
        self.assertEqual(shared['label']['names'], ['Alès'])
        self.assertEqual([(p['label']['names'], p['distance']) for p in shared['fr_advance_partners']],
                         [(['Nîmes-Centre'], '500 m')])

        single, _ = highwaysigns.guide_layout(FRAME, objects[1:], context, box, flat, mph=False, french=True)
        self.assertFalse(any(s['distance'] == '750 m' for s in single))

    def test_group_span_is_inclusive_and_does_not_chain_or_face_both_ways(self):
        heading = np.array([0., 1.])
        signs = [{'id': i} for i in range(3)]

        def groups(end, last_heading=heading):
            stations = [(0, np.array([0., 0.]), heading), (1, np.array([0., 25.]), heading),
                        (2, np.array([0., end]), last_heading)]
            return {indices for _, _, indices, _ in frmotorway_layout._advance_groups(stations, signs)}

        self.assertEqual(groups(50.), {(0, 1, 2), (0, 1), (0, 2), (1, 2)})
        self.assertEqual(groups(50.01), {(0, 1), (1, 2)})
        self.assertEqual(groups(50., -heading), {(0, 1)})

    def test_distant_advance_stations_do_not_search_every_pair_or_triple(self):
        heading = np.array([0., 1.])
        stations = [(i, np.array([0., 60.*i]), heading) for i in reversed(range(150))]
        signs = [{'id': i} for i in range(150)]
        with mock.patch.object(frmotorway_layout.dnp, 'norm', wraps=frmotorway_layout.dnp.norm) as distance:
            self.assertEqual(list(frmotorway_layout._advance_groups(stations, signs)), [])
        distance.assert_not_called()


if __name__ == '__main__':
    unittest.main()
