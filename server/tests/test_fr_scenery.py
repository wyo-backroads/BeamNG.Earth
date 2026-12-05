"""Procedural French scenery uses sourced roads and real roadside facilities."""
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, mock

import numpy as np

import euguardrails
import exitsigns
import frnextservice
import frregionborders
import frrivercrossings
import frscenery
import frscenery_signs
import geodesy
import signlayout
import signmesh
import signroads
import signstream


FRAME = geodesy.EnuFrame(45.332, 4.82)
BOX = (-150., -65., 275., 65.)
MAIN = signroads.Spec(12., 'motorway', True, 1)


def flat(lat, lon):
    return np.zeros_like(lat)


def ll(x, y):
    lat, lon, _ = FRAME.enu_to_geodetic(x, y, 0.)
    return [float(lon), float(lat)]


def road(fid, spec, points):
    return fid, spec, np.column_stack((points, np.zeros(len(points)))), spec.width


def source(kind='tourist', **fields):
    site = dict(id='verified-test', kind=kind, point=ll(12., -8.), travel=[1., 0.], road_ids=[42],
                route='A 7', name='Château de la Roche-Guyon',
                source=[dict(url='https://www.openstreetmap.org/way/42', feature='mapped reference')])
    return site | fields


def context(*extra):
    rows = signroads.Pavements([
        road('osm:w42:east', MAIN, [(-240., -8.), (350., -8.)]),
        road('osm:w43:west', MAIN._replace(dir=-1), [(-240., 13.), (350., 13.)]),
        *extra,
    ])
    return SimpleNamespace(pavements=lambda *_: rows)


class FrenchSceneryTest(TestCase):
    def setUp(self):
        country = mock.patch.object(euguardrails, 'country_at', return_value='FR')
        country.start()
        self.addCleanup(country.stop)

    def test_reviewed_board_uses_the_directed_source_road_and_only_one_tile(self):
        roads = context()
        record = source()
        (whole,) = frscenery.placements(FRAME, roads, BOX, flat, sites=[record])
        x = whole['centre'][0]
        tiles = [(BOX[0], BOX[1], x, BOX[3]), (x, BOX[1], BOX[2], BOX[3])]
        split = [sign for tile in tiles for sign in frscenery.placements(FRAME, roads, tile, flat, sites=[record])]
        self.assertEqual(len(split), 1)
        self.assertEqual(split[0]['kind'], 'tourist')
        np.testing.assert_allclose(split[0]['centre'], whole['centre'])
        np.testing.assert_allclose(split[0]['travel'], (1., 0.), atol=1e-6)
        self.assertLess(whole['centre'][1], -14.)
        self.assertEqual(frscenery.placements(FRAME, roads, BOX, flat, sites=[source(road_ids=[999])]), [])
        self.assertEqual(frscenery.placements(FRAME, roads, BOX, flat, sites=[source(road_ids=[43])]), [])

    def test_reviewed_trace_recovers_a_recoded_way_only_when_unambiguous(self):
        trace = [ll(x, -8.) for x in (-50., 12., 75.)]
        record = source(road_ids=[999], approach=trace)
        self.assertEqual(len(frscenery.placements(FRAME, context(), BOX, flat, sites=[record])), 1)
        parallel = road('osm:w44:duplicate', MAIN, [(-240., -6.), (350., -6.)])
        self.assertEqual(frscenery.placements(FRAME, context(parallel), BOX, flat, sites=[record]), [])

    def test_default_stream_places_a_generated_crossing_on_a_two_way_local_road(self):
        fid = 'overture-road'
        carrier = road(fid, signroads.Spec(6., 'tertiary', False, 0), [(-210., 0.), (320., 0.)])
        roads = SimpleNamespace(pavements=lambda *_: signroads.Pavements([carrier]))
        east = source('regional_welcome', id='east', point=ll(16., 0.), name='Grand Est',
                      road_ids=[], road_fid=fid, region_codes=['27', '44'])
        west = source('regional_welcome', id='west', point=ll(-16., 0.), travel=[-1., 0.], name='Bourgogne-Franche-Comté',
                      road_ids=[], road_fid=fid, region_codes=['44', '27'])

        def region_at(point):
            x, y = point
            return '44' if x >= 0. and (y >= -1. or x >= 55.) else '27'

        with mock.patch.object(frregionborders, 'records', return_value=[east, west]), \
                mock.patch.object(frregionborders, 'region_lookup', return_value=region_at), \
                mock.patch.object(frscenery, 'records', return_value=[]):
            signs = {sign['id']: sign for sign in frscenery.placements(FRAME, roads, BOX, flat)}
        self.assertEqual(set(signs), {'east', 'west'})
        self.assertLess(signs['east']['centre'][1], -3.)
        self.assertGreater(signs['east']['centre'][0], 55., 'shoulder enters the region after the road centre')
        self.assertGreater(signs['west']['centre'][1], 3.)

    def test_reviewed_welcome_takes_priority_on_the_same_directed_road(self):
        reviewed = source('regional_welcome', point=ll(222., -8.), name='Grand Est')
        inferred = source('regional_welcome', id='inferred', name='Grand Est', point=ll(16., -8.),
                          road_ids=[], road_fid='osm:w42:east', region_codes=['27', '44'])
        market = source('regional_welcome', id='other-road', name='Grand Est', point=ll(16., -48.),
                        road_ids=[], road_fid='other-road', region_codes=['27', '44'])
        local = road('other-road', signroads.Spec(6., 'unclassified', False, 0), [(-200., -48.), (260., -48.)])
        signs = frscenery.placements(FRAME, context(local), BOX, flat, sites=[inferred, market, reviewed])
        self.assertEqual({sign['id'] for sign in signs}, {'verified-test', 'other-road'})

    def test_reviewed_river_board_blocks_only_its_directed_crossing(self):
        reviewed = source('river', point=ll(450., -8.), id='surveyed', name='La Loire')
        east = source('river', point=ll(180., -8.), name='la Loire', id='inferred-east', inferred=True)
        west = source('river', point=ll(180., 13.), name='La Loire', id='inferred-west', inferred=True,
                      travel=[-1., 0.], road_ids=[43])
        parallel = source('river', id='inferred-parallel', point=ll(180., -48.), name='La Loire',
                          inferred=True, road_ids=[44])
        tributary = source('river', id='inferred-tributary', point=ll(85., -8.), name='Le Cher', inferred=True)
        local = road('osm:w44:local', MAIN, [(-200., -48.), (340., -48.)])

        def records(frame, box, halo=frscenery.HALO_M):
            return [east, west, parallel, tributary] + ([reviewed] if halo > frscenery.HALO_M else [])

        with mock.patch.object(frscenery, 'records', side_effect=records), \
                mock.patch.object(frregionborders, 'records', return_value=[]):
            signs = frscenery.placements(FRAME, context(local), BOX, flat)
            split = [sign for box in ((-150., -65., 100., 65.), (100., -65., 275., 65.))
                     for sign in frscenery.placements(FRAME, context(local), box, flat)]
        expected = {'inferred-west', 'inferred-parallel', 'inferred-tributary'}
        self.assertEqual({sign['id'] for sign in signs}, expected)
        self.assertCountEqual([sign['id'] for sign in split], expected)

    def test_bundled_river_boards_reference_a_named_waterway_and_a_bridge(self):
        import json

        data = json.loads(frscenery.RIVER_DATA.read_bytes())
        self.assertGreaterEqual(len({row['route'] for row in data['sites']}), 10)
        for row in data['sites']:
            with self.subTest(ident=row['id']):
                self.assertTrue(row['inferred'])
                evidence = [src.get('tags', {}) for src in row['source']]
                self.assertIn({'waterway': 'river', 'name': row['name']}, evidence)
                self.assertTrue(any(tag.get('bridge') in ('yes', 'viaduct', 'aqueduct', 'movable', 'cantilever')
                                    for tag in evidence))

    def test_live_river_crossing_uses_two_real_continuations_and_only_named_water(self):
        spec = signroads.Spec(8., 'primary', False, 0)
        pavements = signroads.Pavements([road('west', spec, [(-200., 0.), (0., 0.)]),
                                        road('east', spec, [(120., 0.), (320., 0.)])])
        context = SimpleNamespace(pavements=lambda *_: pavements)
        deck = {'bridge_id': 'bridge', 'bridge_road': spec, 'n': np.array([[0., 0.], [120., 0.]])}
        river = np.array([ll(60., -35.), ll(60., 35.)])
        parallel = np.array([ll(-10., 8.), ll(130., 8.)])
        water = SimpleNamespace(ids=['crossing', 'parallel'], kind=[2, 2],
                                attrs={'class': ['river', 'river'], 'name': ['Le Cher', 'La Loire']},
                                parts=lambda i: [[(river, parallel)[i]]])
        md = SimpleNamespace(cell=lambda *_, **__: SimpleNamespace(layers={'water': water}))
        sites = frrivercrossings.records(FRAME, BOX, context, [deck], md)
        self.assertCountEqual([row['road_fid'] for row in sites], ['west', 'east'])
        self.assertTrue(all(row['name'] == 'Le Cher' and row['inferred'] for row in sites))
        placed = frscenery.placements(FRAME, context, BOX, flat, sites=sites)
        self.assertEqual(len(placed), 2)
        west, east = sorted(sign['road_point'][0] for sign in placed)
        self.assertLess(west, 0.)
        self.assertGreater(east, 120.)
        water.attrs['name'][0] = ''
        del water._fr_named_rivers
        self.assertEqual(frrivercrossings.records(FRAME, BOX, context, [deck], md), [])

    def test_collision_and_deck_prevent_overlapping_boards(self):
        roads = context()
        record = source()
        (board,) = frscenery.placements(FRAME, roads, BOX, flat, sites=[record])
        blocked = dict(board, width=50., height=8.)
        result = frscenery.placements(FRAME, roads, BOX, flat, occupied=[blocked], sites=[record])
        self.assertFalse(any(signlayout.overlap(candidate, blocked) for candidate in result))

        deck = {'deck': True, 'n': np.array([[12., -50.], [12., 22.]]), 'w': 36.}
        (shifted,) = frscenery.placements(FRAME, roads, BOX, flat, chunks=[deck], sites=[record])
        self.assertFalse(exitsigns._on_deck(shifted['road_point'], [deck], 2.))
        self.assertFalse(exitsigns._on_deck(np.asarray(shifted['centre'][:2]), [deck], shifted['width'] / 2.))
        self.assertEqual(frscenery.placements(FRAME, roads, BOX, flat, chunks=[deck], sites=[source(distance_m=500)]), [])

    def test_pull_over_needs_a_mapped_compatible_shoulder_pocket(self):
        bay_spec = signroads.Spec(4.5, 'service', False, 0)
        bay = road('osm:w512:layby', bay_spec, [(80., -8.), (115., -23.), (200., -23.), (225., -8.)])
        roads = context(bay)
        record = source('pull_over', name='Refuge', feature_point=ll(150., -23.),
                        source=[dict(url='https://www.openstreetmap.org/way/512', feature='verified-layby',
                                     tags={'highway': 'emergency_bay'})])
        (sign,) = frscenery.placements(FRAME, roads, BOX, flat, sites=[record])
        self.assertEqual(sign['kind'], 'pull_over')
        self.assertLess(sign['road_point'][0], 150.)

        missing = {key: value for key, value in record.items() if key != 'feature_point'}
        self.assertEqual(frscenery.placements(FRAME, roads, BOX, flat, sites=[missing]), [])
        wrong_side = dict(record, feature_point=ll(150., 24.))
        self.assertEqual(frscenery.placements(FRAME, roads, BOX, flat, sites=[wrong_side]), [])
        inferred = dict(record, source=[dict(url='https://www.openstreetmap.org/node/512', feature='roadside phone',
                                             tags={'emergency': 'phone'})])
        self.assertEqual(frscenery.placements(FRAME, roads, BOX, flat, sites=[inferred]), [])
        close_bay = dict(record, feature_point=ll(17., -8.))
        deck = {'deck': True, 'n': np.array([[-140., -8.], [43., -8.]]), 'w': 5.}
        self.assertEqual(frscenery.placements(FRAME, roads, BOX, flat, chunks=[deck], sites=[close_bay]), [])

    def test_refuge_c8_uses_dashed_lane_and_continuous_bay_outline(self):
        shape = signmesh.Mesh()
        with (mock.patch.object(frscenery_signs, '_rect', wraps=frscenery_signs._rect) as dash,
              mock.patch.object(frscenery_signs, '_paint', wraps=frscenery_signs._paint) as outline):
            frscenery_signs._refuge(shape, 0., '')
        dashes = [call.args[2:] for call in dash.call_args_list]
        self.assertEqual(len(dashes), 4)
        self.assertTrue(all(x0 < x1 < 0. for x0, x1, _, _ in dashes))
        self.assertTrue(all(a[3] < b[2] for a, b in zip(dashes, dashes[1:])))
        outline.assert_called_once()
        points = np.asarray(outline.call_args.args[2])
        self.assertGreater(points[:, 0].min(), 0.)
        self.assertGreater(np.ptp(points[:, 1]), .7)

    def test_escape_ramp_entrance_follows_the_same_road_around_a_curve(self):
        main = road('osm:w42:east', MAIN, [(-240., -8.), (35., -8.), (95., -1.), (150., 14.), (350., 38.)])
        ramp_spec = signroads.Spec(4.5, 'service', False, 0)
        escape = road('osm:w98:escape', ramp_spec, [(150., 14.), (180., 5.), (220., 0.)])
        separate = road('osm:w99:separate', ramp_spec, [(150., -23.), (220., -36.)])
        roads = SimpleNamespace(pavements=lambda *_: signroads.Pavements([main, escape, separate]))
        record = source('escape_ramp', name='Voie de détresse', feature_point=ll(150., 14.), feature_road_id=98)
        (sign,) = frscenery.placements(FRAME, roads, BOX, flat, sites=[record])
        self.assertEqual(sign['kind'], 'escape_ramp')
        self.assertLess(sign['centre'][1], sign['road_point'][1])

        upstream = dict(record, feature_point=ll(-90., -8.))
        self.assertEqual(frscenery.placements(FRAME, roads, BOX, flat, sites=[upstream]), [])
        unrelated = dict(record, feature_point=ll(150., -23.), feature_road_id=99)
        self.assertEqual(frscenery.placements(FRAME, roads, BOX, flat, sites=[unrelated]), [])

    def test_long_legend_wraps_within_the_panel_and_mesh_serializes(self):
        legend = 'CHÂTEAU DE LA ROCHE-GUYON ET VALLÉE DE LA SEINE'
        width, cap = 2.10, .24
        lines = frscenery_signs._wrapped(legend, width, cap, 'din')
        self.assertGreater(len(lines), 1)
        self.assertEqual(''.join(lines).replace(' ', ''), legend.replace(' ', ''))
        for line in lines:
            self.assertLessEqual(signmesh.measure(line, 'din')[0] * cap, width + 1e-6)

        mesh = signmesh.Mesh()
        w, h = frscenery_signs.size('tourist', legend)
        self.assertTrue(frscenery_signs.draw(mesh, 'tourist', (0., 0., 0.), (0., 1.), legend=legend, bottom=2.))
        self.assertTrue(np.isfinite(mesh.p).all())
        used = {mesh.materials[material] for material in mesh.tm}
        self.assertTrue({frscenery_signs.BROWN, frscenery_signs.CREAM} <= used)
        vertices = np.asarray(mesh.p)
        self.assertLessEqual(abs(vertices[:, 0]).max(), w / 2. + .1)
        self.assertGreaterEqual(vertices[:, 2].max(), 2. + h - .05)
        self.assertLess(vertices[:, 2].min(), .01)
        geometry = (vertices, np.asarray(mesh.t), np.asarray(mesh.uv), mesh.materials, np.asarray(mesh.tm))
        with TemporaryDirectory() as tmp:
            self.assertEqual(signstream.write_tile(tmp, '/qa', 1, 0, 0, (geometry,))[1], 1)

    def test_regional_hyphenation_and_narrow_tab_mounting(self):
        regional = frscenery_signs._plan('regional_welcome', 'Auvergne-Rhône-Alpes', '', None)
        self.assertEqual(regional.rows, ('AUVERGNE-', 'RHÔNE-ALPES'))

        shape = signmesh.Mesh()
        bottom = 2.
        self.assertTrue(frscenery_signs.draw(shape, 'truck_inspection', (0., 0., 0.), (0., 1.),
                                            distance_m=200, bottom=bottom))
        tab_top = bottom + frscenery_signs.TAB_HEIGHT
        board_bottom = tab_top + frscenery_signs.TAB_GAP
        metal = np.asarray(shape.p)[np.asarray(shape.t)[np.asarray(shape.tm) == signmesh.METAL]]
        self.assertTrue(any(np.max(np.abs(face[:, 0])) < .05 and min(face[:, 1]) > .02
                            and min(face[:, 2]) < tab_top and max(face[:, 2]) > board_bottom
                            for face in metal))

    def test_a43_next_service_uses_bundled_route_metres_and_the_westbound_road(self):
        frame = geodesy.EnuFrame(45.5787321, 5.6195081)
        box = (-45., -45., 45., 45.)
        (row,) = frnextservice.records(frame, box)
        self.assertEqual(row['ref'], 'A43')
        self.assertEqual(row['name'], "Aire de l'Isle d'Abeau Nord")
        self.assertEqual((row['after_ramp'], row['next_ramp'], row['distance_m']), (611966212, 8176217, 33646))
        xy = exitsigns._xy(frame, row['approach'])
        fid = 'osm:w110036466:westbound'
        forward = SimpleNamespace(pavements=lambda *_: [road(fid, MAIN, xy)])
        reverse = SimpleNamespace(pavements=lambda *_: [road(fid, MAIN._replace(dir=-1), xy)])
        (sign,) = frnextservice.placements(frame, forward, box, flat, (), False, ())
        self.assertLess(sign['travel'][0], -.9)
        self.assertGreater(sign['centre'][1], 0.)
        self.assertEqual(sign['distance_m'], 33646)
        self.assertEqual(frnextservice.placements(frame, reverse, box, flat, (), False, ()), [])

        with mock.patch.object(frscenery_signs, '_text_rows', wraps=frscenery_signs._text_rows) as text:
            mesh = frnextservice.mesh([sign], (0., 0., 0.))
        self.assertIsNotNone(mesh)
        self.assertIn(('PROCHAINE AIRE', 'DE SERVICES'), [call.args[1] for call in text.call_args_list])
        self.assertIn(('33,6 km',), [call.args[1] for call in text.call_args_list])

    def test_empty_input_does_not_request_pavement(self):
        roads = SimpleNamespace(pavements=mock.Mock())
        self.assertEqual(frscenery.placements(FRAME, roads, BOX, flat, sites=[]), [])
        roads.pavements.assert_not_called()
