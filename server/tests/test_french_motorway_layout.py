"""French motorway decision gantries, honest labels and safe tile ownership."""
import copy
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import exitsigns
import fences
import frhighway_refs
import frmotorway_layout
import frroadmesh
import frhighwaysigns
import frsignshoulder
import highwaysigns
import roads
import signlayout
import signroads
import throughsigns
from test_sign_layout import FRAME, BOX, fixture, flat, ll


class FrenchShoulderTest(unittest.TestCase):
    def test_real_road_height_sets_base_and_cliff_span_is_rejected(self):
        road = np.array([0., 0., 0.])
        travel = np.array([1., 0.])
        obj = {'id': 1, 'exit': {'label': {'ref': '25', 'names': ['Arles'], 'routes': []}}}

        def grade(lat, lon):
            _, north, _ = FRAME.geodetic_to_enu(lat, lon, np.zeros_like(lat))
            return 430. - np.maximum(0., -north-10.) * 2.

        sign = exitsigns._make_sign(obj, 'advance', np.array([0., -7.8]), travel, road, FRAME, grade,
                                    1, 3.5, 2., ground_clearance=.45, french_shoulder=True)
        road_z = exitsigns._ground_z(FRAME, grade, road[:2])
        self.assertAlmostEqual(sign['bottom']-road_z, frsignshoulder.PAVEMENT_CLEARANCE_M, places=4)
        self.assertIsNone(exitsigns._make_sign(obj, 'advance', np.array([0., -14.5]), travel, road,
                                               FRAME, grade, 1, 3.5, 2., french_shoulder=True))


    def test_noise_wall_hides_the_legend_only_below_its_opaque_top(self):
        eye = np.array([-20., 0., 1.24])
        target = np.array([0., -11., 2.95])
        start, end = np.array([[-18., -7.]]), np.array([[18., -7.]])
        solid = (start, end, np.array([0.]), np.array([fences.WALL_H]))
        glass = (start, end, np.array([0.]), np.array([fences.FR_WALL_OPAQUE_H]))
        self.assertFalse(frsignshoulder._unobstructed(eye, target, solid))
        self.assertTrue(frsignshoulder._unobstructed(eye, target, glass))
        eye[2] = target[2] = .19
        self.assertFalse(frsignshoulder._unobstructed(eye, target, glass))


class MainlineMetadataTest(unittest.TestCase):
    def test_exact_way_ids_from_real_parquet_cannot_take_a_neighbouring_route(self):
        import duckdb
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'roads.parquet'
            con = duckdb.connect()
            con.execute('CREATE TABLE roads(id BIGINT, highway VARCHAR, ref VARCHAR, '
                        'bbox STRUCT(xmin FLOAT,ymin FLOAT,xmax FLOAT,ymax FLOAT))')
            for wid, route in ((100, 'A4'), (101, 'A35')):
                con.execute('INSERT INTO roads VALUES (?,?,?,?)', [wid, 'motorway', route,
                    dict(xmin=3., ymin=48., xmax=3.1, ymax=48.1)])
            con.execute(f"COPY roads TO '{path.as_posix()}' (FORMAT PARQUET)")
            con.close()
            class Connection:
                def __init__(self): self.con = duckdb.connect()
                def execute(self, sql):
                    return self.con.execute(sql.replace("'test://osm/highways.parquet'", repr(path.as_posix())))
                def close(self): self.con.close()
            fetch = mock.Mock()
            tags = SimpleNamespace(_reader=SimpleNamespace(
                _connect=lambda *a: (Connection(), 'test', []), _fetch=fetch),
                _groups=lambda *a: {0: dict(cols={c: [] for c in ('id', 'bbox', 'highway', 'ref')})},
                _candidates=lambda *a: [0])
            got = frmotorway_layout.read_main_tags(tags, None, (2.9, 47.9, 3.2, 48.2), (100, 999))
            self.assertEqual(got, {100: dict(highway='motorway', ref='A4')})
            self.assertEqual(frmotorway_layout.read_main_tags(tags, None, (4., 48., 4.1, 48.1), (100,)), {})

    def test_old_shards_are_enriched_once_without_mutating_the_shared_source(self):
        source = frmotorway_layout.MainlineTags('unused', None)
        source.tags.version = lambda: ('test', None)
        objects, _, _ = french_fixture({})
        with mock.patch.object(frmotorway_layout, 'read_main_tags',
                return_value={100: dict(highway='motorway', ref='A4')}) as read:
            enriched = source.enrich(objects)
            again = source.enrich(objects)
        self.assertEqual(read.call_count, 1)
        self.assertEqual(objects[0]['exit']['main_tags'], {})
        self.assertEqual(enriched, again)
        self.assertEqual(frmotorway_layout.through_content(enriched[0]['exit'])['names'], ['A4'])

    def test_conflicting_mainline_references_are_not_guessed(self):
        source = frmotorway_layout.MainlineTags('unused', None)
        source.tags.version = lambda: ('test', None)
        objects, _, _ = french_fixture({})
        with mock.patch.object(frmotorway_layout, 'read_main_tags', return_value={
                100: dict(highway='motorway', ref='A4'), 101: dict(highway='motorway', ref='A35')}):
            self.assertEqual(source.enrich(objects), objects)

    def test_mainline_metadata_compares_the_full_destination_list(self):
        source = frmotorway_layout.MainlineTags('unused', None)
        source.tags.version = lambda: ('test', None)
        objects, _, _ = french_fixture({})
        first = dict(highway='motorway', ref='A4', destination='Paris;Meaux;Reims;Épernay')
        second = dict(first, destination='Paris;Meaux;Reims;Soissons')
        with mock.patch.object(frmotorway_layout, 'read_main_tags', return_value={100: first, 101: second}):
            enriched, = source.enrich(objects)
        self.assertEqual(enriched['exit']['main_tags']['ref'], 'A4')
        self.assertNotIn('through_label', enriched['exit'])

    def test_offline_metadata_preserves_existing_signs_and_throttles_retries(self):
        source = frmotorway_layout.MainlineTags('unused', None)
        source.tags.version = mock.Mock(side_effect=OSError('offline'))
        objects, _, _ = french_fixture({})
        with self.assertLogs('earthd.highwaysigns', level='WARNING'):
            self.assertEqual(source.enrich(objects), objects)
            self.assertEqual(source.enrich(objects), objects)
        self.assertEqual(source.tags.version.call_count, 1)

    def test_changed_snapshot_is_retried_against_the_new_version(self):
        import osmtags
        source = frmotorway_layout.MainlineTags('unused', None)
        source.tags.version = mock.Mock(side_effect=[('old', None), ('new', None)])
        source.tags._forget = mock.Mock()
        objects, _, _ = french_fixture({})
        with mock.patch.object(frmotorway_layout, 'read_main_tags', side_effect=[
                osmtags.rangeread.Changed(), {100: dict(highway='motorway', ref='A4')}]):
            self.assertEqual(source.enrich(objects)[0]['exit']['main_tags']['ref'], 'A4')
        source.tags._forget.assert_called_once()


def french_fixture(tags=None):
    objects, rows, context = fixture()
    objects = objects[1:]
    objects[0]['exit'].update(main_tags=tags if tags is not None else
        dict(highway='motorway', oneway='yes', ref='A4', destination='Paris;Meaux-Centre'))
    objects[0]['exit']['label'] = dict(ref='18', names=['Meaux-Est', 'Trilport'], routes=[])
    return objects, rows, context


class FrenchMotorwayTest(unittest.TestCase):
    def layout(self, objects, context, **kw):
        return highwaysigns.guide_layout(FRAME, objects, context, BOX, flat, mph=False, french=True, **kw)

    def test_mainline_fallback_preserves_posted_legends_and_rejects_a_conflict(self):
        _, rows, _ = french_fixture()
        match = throughsigns._candidate(rows, np.array([0., 0.]), np.array([1., 0.]), [100])

        def candidate(ident, names, x, inferred=False):
            return dict(id=ident, through=dict(main_ids=[100], point=ll(x, 0.),
                        approach=[ll(x-40., 0.), ll(x+40., 0.)],
                        label=dict(names=[names], routes=['A4']), fr_inferred_destination=inferred))

        inferred = candidate(1, 'Inferred', -20., True)
        posted = candidate(2, 'Posted', -400.)
        conflict = candidate(3, 'Conflict', -300.)
        for objects, expected in (([inferred], ['Inferred']), ([inferred, posted], ['Posted']),
                                  ([inferred, posted, conflict], None)):
            labels = frmotorway_layout.index_through_labels(objects)
            result = frmotorway_layout.mapped_through_label(FRAME, rows, match, labels)
            self.assertEqual(result['names'] if result else None, expected)

    def test_mainline_fallback_fits_a_divided_secondary_expressway(self):
        extra = dict(main_ids=[100], point=ll(0., 0.), approach=[ll(-80., 0.), ll(80., 0.)],
                     label=dict(names=['Beauvais'], routes=['D6'], ref=''),
                     main_tags=dict(highway='secondary', oneway='yes', motorroad='yes'),
                     fr_bundled=True, fr_inferred_destination=True)
        spec = signroads.Spec(10., 'secondary', True, 1, False)
        line = np.array([[-500., 0., 0.], [500., 0., 0.]])
        rows = [('osm:w100:0', spec, line, 10.), ('osm:w101:0', spec, line[::-1]+[0., 15., 0.], 10.)]
        obj = dict(id=50, through=extra)
        roadside, raised = frmotorway_layout.place_through(FRAME, obj, rows, BOX, flat)
        self.assertEqual(len(roadside), 1)
        self.assertEqual(roadside[0]['travel'][0], 1.)
        self.assertTrue(roadside[0]['label']['fr_d62a'])
        self.assertFalse(raised)
        self.assertEqual(frmotorway_layout.place_through(FRAME, obj, rows[:1], BOX, flat), ([], []))

    def test_a_recovered_board_cannot_move_an_existing_gantry(self):
        _, rows, context = french_fixture()
        extra = dict(main_ids=[100], point=ll(-200., 0.), approach=[ll(-280., 0.), ll(-120., 0.)],
                     label=dict(ref='', names=['Posted'], routes=['A4']))
        posted = dict(id=1, through=extra)
        inferred = dict(id=2, through=dict(extra, label=dict(extra['label'], names=['Recovered']),
                                           fr_inferred_destination=True))
        wanted = self.layout([posted], context)
        self.assertEqual(len(wanted[1]), 1)
        self.assertEqual(self.layout([posted, inferred], context), wanted)

    def test_nearby_same_fork_decisions_join_only_on_the_same_pavement(self):
        objects, rows, _ = fixture()
        signs = []
        for i, obj in enumerate(objects):
            extra = obj['exit']
            panels = frhighwaysigns.planned_panels(None, extra['label'], 2, '', extra['side'])
            for panel in panels:
                panel['kind'] = 'decision'
            signs.append(throughsigns._assembly(FRAME, obj, rows, np.array([-35.+i*20., 0.]),
                         np.array([1., 0.]), BOX, flat, (), None, side=extra['side'], branch_panels=panels))
        self.assertFalse(signlayout.overlap(*signs))
        by_id = {obj['id']: obj for obj in objects}
        contexts = dict.fromkeys(by_id, rows)
        forks = dict.fromkeys(by_id, -201)

        def arranged():
            return signlayout.arrange(FRAME, [], signs, contexts, by_id, flat, (), forks=forks)[1]

        common, = arranged()
        self.assertEqual({tuple(panel['label']['names']) for panel in common['panels']},
                         {('Lansing', 'Grand Rapids'), ('Detroit',)})
        signs[0]['fr_pavement'] = 'osm:w101:0'
        self.assertEqual(len(arranged()), 2)
        signs[0]['fr_pavement'] = 'osm:w100:0'
        forks[objects[0]['id']] = -202
        self.assertEqual(len(arranged()), 2)

    def test_reviewed_shared_gantry_keeps_one_copy_of_the_exact_later_exit_advance(self):
        (split,), rows, context = french_fixture(dict(highway='motorway', ref='A16', lanes='4'))
        extra = split['exit']
        extra.update(fr_reference='split', label=dict(ref='', names=['Reims'], routes=['A26'], fr_branch_lanes=2),
                     through_label=dict(ref='', names=['Dunkerque', 'Lille'], routes=['A16']))
        ramp = np.array([[450., 0., 0.], [490., -50., 0.], [540., -87., 0.]])
        rows.append(('osm:w203:0', rows[2][1], ramp, 6.))
        port = dict(id=-203, exit=dict(extra, fr_reference='port', ramp_id=203,
                    label=dict(ref='47', names=['Calais-Port', 'Car Ferry'], routes=[]),
                    approach=[ll(-1900., 0.), ll(450., 0.)], ramp=[ll(*p[:2]) for p in ramp]))
        catalogue = dict(shared_gantries=[dict(split='split', advance='port', advance_m=500)])
        with mock.patch.object(frhighway_refs, 'addon_catalogue', return_value=catalogue):
            roadsides, gantries = highwaysigns.guide_layout(FRAME, [split, port], context,
                (-2000., -300., 500., 300.), flat, mph=False, french=True)
        shared, = [s for s in gantries if any(p.get('fr_advance_plan') for p in s['panels'])]
        main, exit_panel = shared['panels']
        self.assertEqual(main['label']['names'], ['Dunkerque', 'Lille'])
        self.assertEqual(exit_panel['label']['names'], ['Reims'])
        self.assertEqual(main['fr_advance']['source_id'], port['id'])
        self.assertEqual(main['fr_advance']['distance'], '500 m')
        self.assertEqual({s['distance'] for s in roadsides if s['id'] == port['id'] and s['kind'] == 'advance'},
                         {'1000 m'})
        self.assertTrue(any(s['id'] == port['id'] and not s['distance'] for s in gantries))

    def test_advance_stays_roadside_and_decision_shares_boards_with_clear_columns(self):
        objects, rows, context = french_fixture()
        roadside, overheads = self.layout(objects, context)
        self.assertEqual({s['distance'] for s in overheads}, {''})
        self.assertEqual({s['distance'] for s in roadside if s['kind'] == 'advance'}, {'1000 m', '500 m'})
        self.assertFalse(any(s['kind'] == 'decision' for s in roadside))
        for sign in overheads:
            main, exit_panel = sign['panels']
            self.assertFalse(main['exit'])
            self.assertEqual(main['label']['names'], ['Paris', 'Meaux-Centre'])
            self.assertTrue(exit_panel['exit'])
            self.assertEqual(exit_panel['label']['names'], ['Meaux-Est', 'Trilport'])
            self.assertGreaterEqual(sign['bottom'] - sign['centre'][2], 6.)
            right = np.array([sign['travel'][1], -sign['travel'][0]])
            for pole in sign['poles']:
                self.assertTrue(exitsigns._clear(np.asarray(sign['centre'][:2])+right*pole,
                                                .65, exitsigns._outlines(rows)))
        mesh = frroadmesh.build_highways(roadside, overheads, (0., 0., 0.))
        p, t, uv, materials, mi = mesh
        self.assertTrue(np.isfinite(p).all())
        self.assertEqual(uv.shape, (len(p), 2))
        self.assertLess(t.max(), len(p))
        self.assertLess(mi.max(), len(materials))
        self.assertIn('bne_fr_highway_blue', materials)
        blue = materials.index('bne_fr_highway_blue')
        self.assertTrue(np.any(mi == blue))
        self.assertGreater(p[t[mi == blue]].min(axis=(0, 1))[2], 5.9)

    def test_missing_destinations_do_not_create_a_square_route_only_mainline_board(self):
        objects, _, context = french_fixture(dict(highway='motorway', oneway='yes', ref='A4'))
        roadside, overheads = self.layout(objects, context)
        self.assertEqual(len(overheads), 1)
        self.assertEqual(len(overheads[0]['panels']), 1)
        self.assertTrue(overheads[0]['panels'][0]['exit'])
        self.assertTrue(any(s['kind'] == 'advance' for s in roadside))
        # Neither the ramp nor its destinations describe the continuing road.
        self.assertIsNone(frmotorway_layout.through_content(dict(
            main_tags={'destination:ref': 'A35'}, ramp_tags={'ref': 'A355'},
            label={'names': ['Paris'], 'routes': ['A4']})))

    def test_divided_trunks_and_mapped_secondary_expressways_pair_the_stacks(self):
        for cls, flags, kmh, qualifies, separation in (
            ('trunk', {}, 90., True, 21.),
            ('trunk', {}, 50., False, 16.),
            ('secondary', {'motorroad': 'yes'}, 90., True, 21.),
            ('primary', {'expressway': 'yes'}, 50., True, 21.),
            ('secondary', {}, 90., False, 16.),
            ('trunk', {}, 90., True, 16.),
            ('primary', {'expressway': 'yes'}, 50., True, 16.),
        ):
            with self.subTest(cls=cls, flags=flags, kmh=kmh, separation=separation):
                objects, rows, _ = french_fixture()
                extra = objects[0]['exit']
                extra['main_tags'] = dict(highway=cls, oneway='yes', ref='D 700', lanes='2', **flags)
                extra['through_label'] = dict(names=['Amiens', 'Les Hameaux'], routes=['D 700'])
                rows = [(fid, spec._replace(cls=cls, kmh=kmh), line, width) for fid, spec, line, width in rows]
                _, spec, line, width = rows[0]
                rows.append(('osm:w101:0', spec._replace(dir=-1), line+np.array([0., separation, 0.]), width))
                context = SimpleNamespace(pavements=lambda *_: rows)
                sides, gantries = self.layout(objects, context)
                if not qualifies:
                    self.assertFalse(gantries)
                    continue
                sign, = gantries
                main, exit_panel = sign['panels']
                # Two 12 m carriageways on 16 m centres leave only 4 m
                # for the median restraints, with no room for a column.
                if separation == 16.:
                    self.assertEqual(sign.get('fr_support'), 'cantilever')
                    self.assertEqual(len(frhighwaysigns.support_plan(sign)['posts']), 1)
                else:
                    self.assertNotIn('fr_support', sign, 'a full frame has two uprights')
                    self.assertEqual(len(frhighwaysigns.support_plan(sign)['posts']), 2)
                self.assertEqual(main['fr_plan']['routes'], ['D700'])
                self.assertEqual([p['colour'] for p in main['fr_plan']['panels']], ['green', 'white'])
                self.assertEqual(main['fr_plan']['panels'][-1]['arrow_lanes'], 2)
                self.assertEqual(exit_panel['fr_plan']['panels'][0]['ref'], '18')
                self.assertGreater(exit_panel['offset'], main['offset'])
                self.assertFalse(any(s['kind'] == 'decision' for s in sides))
                right = np.array([sign['travel'][1], -sign['travel'][0]])
                for pole, _ in frhighwaysigns.support_plan(sign)['posts']:
                    self.assertTrue(exitsigns._clear(np.asarray(sign['centre'][:2])+right*pole,
                                                    .65, exitsigns._outlines(rows)))
                self.assertIsNotNone(frroadmesh.build_highways([], [sign], (0., 0., 0.)))
                extra.pop('through_label')
                _, gantries = self.layout(objects, context)
                route, exit_panel = gantries[0]['panels']
                self.assertEqual(route['fr_plan']['route_rows'], [['D700']])
                self.assertFalse(route['fr_plan']['panels'], 'a mapped cartouche does not invent destinations')
                self.assertLess(route['width'], 2.)
                self.assertTrue(exit_panel['exit'])

    def test_mainline_fallback_reads_only_a_posted_same_direction_label(self):
        objects, rows, context = french_fixture(dict(highway='motorway', oneway='yes', ref='A4', lanes='2'))
        label = dict(names=['Paris', 'Reims'], routes=['A4'])
        source = dict(id=-999, through=dict(point=ll(-250., 0.), approach=[ll(-330., 0.), ll(-170., 0.)],
                                            main_ids=[100], label=label))
        for valid, posted in (
            (True, source),
            (False, dict(source, through=dict(source['through'], main_ids=[999]))),
            (False, dict(source, through=dict(source['through'], approach=source['through']['approach'][::-1]))),
        ):
            with self.subTest(valid=valid, posted=posted):
                _, overheads = self.layout(objects+[posted], context)
                decision = next(sign for sign in overheads if sign['id'] == objects[0]['id'])
                main = [panel for panel in decision['panels'] if not panel['exit']]
                self.assertEqual([panel['label'] for panel in main], [label] if valid else [])

    def test_exit_gore_uses_the_separate_beacon_without_a_sortie_tab(self):
        for ref in ('', '26'):
            objects, _, context = french_fixture()
            objects[0]['exit']['label']['ref'] = ref
            with mock.patch.object(exitsigns, '_gore', side_effect=AssertionError('reserved a tab')):
                roadside, gantries = self.layout(objects, context)
            self.assertTrue(any(s['kind'] == 'advance' for s in roadside))
            self.assertTrue(gantries)
            self.assertFalse(any(s['kind'] == 'ramp' for s in roadside))
        self.assertIsNone(frroadmesh.build_highways([dict(kind='ramp')], [], (0., 0., 0.)))

    def test_no_mainline_names_keep_exit_information_without_inventing_cities(self):
        objects, _, context = french_fixture({})
        roadside, overheads = self.layout(objects, context)
        self.assertEqual(len(overheads), 1)
        self.assertTrue(all(p['exit'] for p in overheads[0]['panels']))
        self.assertEqual({s['kind'] for s in roadside}, {'advance'})

    def test_blue_exit_can_be_overhead_without_fabricating_a_mainline_board(self):
        objects, _, context = french_fixture({})
        objects[0]['exit']['label']['routes'] = ['A35']
        _, overheads = self.layout(objects, context)
        self.assertEqual(len(overheads), 1)
        self.assertTrue(all(len(s['panels']) == 1 and s['panels'][0]['exit'] for s in overheads))

    def test_failed_support_planning_keeps_the_roadside_information(self):
        objects, _, context = french_fixture()
        with mock.patch.object(throughsigns, '_assembly', return_value=None):
            roadside, overheads = self.layout(objects, context)
        self.assertFalse(overheads)
        self.assertEqual({s['kind'] for s in roadside}, {'advance', 'decision'})

    def test_decks_are_not_given_ground_based_gantry_columns(self):
        objects, _, context = french_fixture()
        deck = dict(deck=True, n=[[-2000., 0., 8.], [2000., 0., 8.]], w=20.)
        _, overheads = self.layout(objects, context, chunks=[deck])
        self.assertFalse(overheads)

    def test_other_countries_retain_their_layout_and_trunks_are_not_promoted(self):
        objects, _, context = french_fixture()
        roadside, overheads = highwaysigns.guide_layout(FRAME, objects, context, BOX, flat, mph=False)
        self.assertEqual(len(overheads), 1)
        self.assertTrue(any(s['kind'] == 'decision' for s in roadside))
        objects[0]['exit']['main_tags']['highway'] = 'trunk'
        roadside, overheads = self.layout(objects, context)
        self.assertEqual(len(overheads), 0)
        self.assertTrue(any(s['kind'] == 'decision' for s in roadside))

    def test_duplicates_and_adjacent_tiles_own_each_assembly_once(self):
        objects, _, context = french_fixture()
        whole = self.layout(objects, context)
        tiled = [[], []]
        for tx in range(-8, 2):
            for ty in (-1, 0):
                result = highwaysigns.guide_layout(FRAME, copy.deepcopy(objects)*2, context,
                    roads.tile_bbox(tx, ty), flat, mph=False, french=True)
                for a, b in zip(tiled, result):
                    a.extend(b)
        key = lambda s: (s['id'], s['kind'], s['distance'], tuple(s['centre']))
        for a, b in zip(whole, tiled):
            self.assertEqual(sorted(map(key, a)), sorted(map(key, b)))

    def test_two_branches_keep_one_mainline_board_and_both_exit_directions(self):
        objects, _, context = fixture()
        for obj in objects:
            obj['exit']['main_tags'] = dict(highway='motorway', oneway='yes', ref='A4', destination='Paris')
            obj['exit']['label']['routes'] = []
        roadside, overheads = self.layout(objects, context)
        self.assertEqual(len(overheads), 1)
        self.assertTrue(any(s['kind'] == 'advance' for s in roadside))
        for sign in overheads:
            self.assertEqual(len([p for p in sign['panels'] if not p['exit']]), 1)
            self.assertEqual({p['side'] for p in sign['panels'] if p['exit']}, {-1, 1})
        sign = next(s for s in overheads if not s['distance'])
        with mock.patch.object(frhighwaysigns, 'arrow', wraps=frhighwaysigns.arrow) as draw:
            frroadmesh.build_highways([], [sign], (0., 0., 0.))
        self.assertEqual({c.args[4] for c in draw.call_args_list if len(c.args) > 4}, {-1, 1})



if __name__ == '__main__':
    unittest.main()
