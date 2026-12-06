"""Source and shoulder placement of the photographed A6 PR 411 assembly."""

import gzip
import json
import unittest
from unittest.mock import patch

import numpy as np

import frmotorwaymarkers as motorway
import frradioplaques
import frregulatorysigns
import frroaddecor
import frroadmesh
import geodesy
import roads
import signmesh
import signplacement


class ArdiereMotorwayMarkersTest(unittest.TestCase):
    def setUp(self):
        lon, lat, _, _ = motorway.ARDIERE_OSM_PR
        self.frame = geodesy.EnuFrame(lat * 1e-7, lon * 1e-7)
        self.box = (-30., -50., 30., 50.)
        self.north = np.array([[7.6, -60., 0.], [7.6, 60., 0.]])
        self.south = self.north[::-1] - [14., 0., 0.]
        spec = roads.Spec(14., 'paved', False, 'motorway', True, dir=1)
        self.highways = [('north', spec, self.north, None), ('south', spec, self.south, None)]
        self.way_ids = {'north': motorway.ARDIERE_NORTHBOUND, 'south': 4156276}
        self.pavement = signplacement.pavement([(7., self.north), (7., self.south)])
        self.obstacles = signplacement.Context(ground=lambda x, y: .024*x)

    def scene(self, box=None, way_ids=None, rails=None):
        mesh = signmesh.Mesh()
        records = motorway.add(self.frame, self.highways, box or self.box, lambda *point: True, mesh,
                                self.pavement, self.obstacles, rails or signplacement.Context(),
                                way_ids=self.way_ids if way_ids is None else way_ids)
        return records, mesh

    def test_mapped_station_replaces_ign_median_marker(self):
        # The source pin and the older IGN fix both lie in this large box.
        rows = [tuple(row) for row in motorway.nearby(self.frame, (-80., -80., 80., 80.))
                if row[2:] == ['A 6', 411]]
        self.assertEqual(rows, [motorway.ARDIERE_OSM_PR])
        with patch.object(frroadmesh, 'lettering', wraps=frroadmesh.lettering) as text:
            records, mesh = self.scene()
        self.assertEqual([r['kind'] for r in records], ['motorway-pr', 'motorway-radio'])
        self.assertEqual([r['support'] for r in records], ['right-shoulder-post', 'right-shoulder-post'])
        self.assertEqual(records[0]['pr'], 411)
        self.assertEqual(records[1]['frequency_mhz'], 107.7)
        marker, radio = (r['pos'] for r in records)
        self.assertGreater(marker[0], self.north[0, 0] + 7.)
        self.assertGreater(radio[0], marker[0] + .8)
        self.assertAlmostEqual(radio[1], marker[1], places=5)
        self.assertAlmostEqual(radio[2], .024 * radio[0], places=5)
        self.assertTrue({'A 6', '411', 'FM', '107.7'} <= {call.args[1] for call in text.call_args_list})
        self.assertTrue({signmesh.BLUE, signmesh.RED, signmesh.METAL, signmesh.WHITE,
                         signmesh.print_ink(signmesh.RED)} <= set(mesh.tm))
        self.assertEqual(self.scene(box=(-30., -50., 0., 50.))[0] + self.scene(box=(0., -50., 30., 50.))[0], records)

    def test_no_inference_on_a_different_carriageway_or_through_a_barrier(self):
        self.assertEqual(self.scene(way_ids={'south': motorway.ARDIERE_NORTHBOUND})[0], [])
        self.assertEqual(self.scene(way_ids={})[0], [])
        blocker = np.array([[14., -50.], [21., -50.], [21., 50.], [14., 50.]])
        self.assertEqual(self.scene(rails=signplacement.Context([blocker]))[0], [])

    def test_reviewed_concession_has_an_inferred_radio_board_with_aprr_plaque(self):
        row = next(row for row in motorway.INFERRED_RADIO if row[3] == 379)
        frame = geodesy.EnuFrame(row[1] * 1e-7, row[0] * 1e-7)
        known_way = motorway.INFERRED_RADIO[row][0]
        ramp = [('ramp', self.highways[0][1]._replace(link=True), self.north + [28., 0., 0.], None)]

        def radio(roads_to_test, occupied=()):
            mesh = signmesh.Mesh()
            records = motorway.add(frame, roads_to_test, self.box, lambda *point: True, mesh, self.pavement,
                                    self.obstacles, signplacement.Context(), data=[row],
                                    way_ids={'north': known_way}, occupied=occupied)
            return [r for r in records if r['kind'] == 'motorway-radio']

        with patch.object(frroadmesh, '_italic_label', wraps=frroadmesh._italic_label) as italic:
            emitted, = radio(self.highways)
        self.assertTrue(emitted['inferred'])
        self.assertEqual(emitted['name'], 'FM 107.7 APRR')
        self.assertEqual(emitted['operator'], 'APRR')
        self.assertEqual([call.args[1] for call in italic.call_args_list], ['APRR'])
        self.assertEqual(radio(self.highways, occupied=[emitted['pos']]), [])
        self.assertEqual(radio(self.highways + ramp), [])


class NationalMotorwayRadioTest(unittest.TestCase):
    def configure(self, route, pr):
        schedule = motorway.radio_stations()
        self.row = next(row for row in schedule if row[2:] == (route, pr))
        lon, lat, *_ = self.row
        self.frame = geodesy.EnuFrame(lat*1e-7, lon*1e-7)
        self.travel = np.array(schedule[self.row])
        self.right = self.travel[::-1] * [1., -1.]
        north = np.c_[np.array([-180., 180.])[:, None]*self.travel + self.right*8., [0., 0.]]
        south = north[::-1] - [*(16.*self.right), 0.]
        spec = roads.Spec(14., 'paved', False, 'motorway', True, dir=1)
        self.highways = [('one', spec, north, None), ('two', spec, south, None)]
        self.pavement = signplacement.pavement([(7., north), (7., south)])

    def setUp(self):
        self.configure('A 10', 78)

    def radios(self, box=(-50., -50., 50., 50.), *, roads_to_test=None, mapped=()):
        records = motorway.add(self.frame, self.highways if roads_to_test is None else roads_to_test, box,
                                lambda *point: True, signmesh.Mesh(), self.pavement,
                                signplacement.Context(), signplacement.Context(), data=[self.row], mapped_sites=mapped)
        return [r for r in records if r['kind'] == 'motorway-radio']

    def test_only_one_direction_and_one_tile_own_a_scheduled_board(self):
        board, = self.radios()
        self.assertTrue(board['inferred'])
        self.assertEqual(board['name'], 'FM 107.7 VINCI AUTOROUTES')
        self.assertEqual(board['operator'], 'COFIROUTE')
        self.assertGreater(np.dot(board['pos'][:2], self.right), 15.)
        self.assertEqual(self.radios(roads_to_test=self.highways[::-1]), [board])
        self.assertEqual(self.radios((-50., -50., 0., 50.)) + self.radios((0., -50., 50., 50.)), [board])
        self.assertEqual(self.radios(roads_to_test=self.highways[:1]), [])

    def test_a_mapped_radio_board_wins_across_a_tile_edge(self):
        faces = frregulatorysigns._faces('FR:CE22[101,5 MHz]')
        self.assertEqual([(f.code, f.frequency) for f in faces], [('CE22', '101.5')])
        self.assertEqual(frregulatorysigns._faces('FR:CE22[250]'), ())
        pos = tuple(110.*self.travel + 16.5*self.right)
        pin = frregulatorysigns.Site('n1', pos, faces)
        self.assertEqual(self.radios(mapped=[pin]), [])
        other = frregulatorysigns.Site('n2', tuple(110.*self.travel - 16.5*self.right), faces)
        self.assertEqual(self.radios(mapped=[other]), self.radios())
        mesh = signmesh.Mesh()
        with patch.object(frroadmesh, 'lettering', wraps=frroadmesh.lettering) as text:
            self.assertEqual(frregulatorysigns._draw(mesh, (0., 0., 0.), self.travel, faces, .93), ['CE22'])
        self.assertTrue(any(call.args[1] == '101.5' for call in text.call_args_list))

    def test_national_branding_follows_the_operator_on_each_section(self):
        for route, pr, operator, expected in (
                ('A 75', 9, 'APRR', 'APRR'), ('A 75', 11, None, None),
                ('A 40', 101, 'ATMB', 'ATMB'), ('A 40', 103, 'APRR', 'APRR'),
                ('A 63', 138, 'ATLANDES', 'ATLANDES'), ('A 63', 140, 'ASF', 'VINCI AUTOROUTES'),
                ('A 19', 27, 'APRR', 'APRR'), ('A 19', 29, 'ARCOUR', 'VINCI AUTOROUTES'),
                ('A 150', 13, 'ALBEA', 'SANEF'), ('A 88', 3, 'ALICORNE', 'NORMANDIE TRAFIC')):
            with self.subTest(route=route, pr=pr):
                self.configure(route, pr)
                with patch.object(frradioplaques, 'draw', wraps=frradioplaques.draw) as plaque:
                    board, = self.radios()
                self.assertEqual(board.get('operator'), operator)
                self.assertEqual(board.get('plaque'), expected)
                self.assertEqual([call.args[1] for call in plaque.call_args_list], [expected] if expected else [])

    def test_each_confirmed_operator_has_scheduled_boards(self):
        _, operators = motorway._catalogue()
        eligible = {owners for row in motorway.radio_stations()
                    if frradioplaques.coverage(row[2], owners := operators.get(row))}
        self.assertGreaterEqual(eligible, frradioplaques.OPERATORS.keys())
        self.assertIsNone(frradioplaques.coverage('A 69', 'ATOSCA'))
        self.assertIsNone(frradioplaques.coverage('A 28', 'ALIS'))
        self.assertIsNone(frradioplaques.coverage('A 43', 'DIRCE'))

    def test_mapped_ce22_keeps_its_caption_and_frequency(self):
        for caption, expected in (('VINCI Autoroutes', 'VINCI AUTOROUTES'), ('A’LIÉNOR', "A'LIÉNOR"),
                                  ('SAPN', 'SAPN'), ('Normandie Trafic', 'NORMANDIE TRAFIC')):
            faces = frregulatorysigns._faces(f'FR:CE22[107.7],M9z[{caption}]')
            self.assertEqual((faces[0].frequency, faces[0].plate), ('107.7', ('M9Z', expected)))
            mesh = signmesh.Mesh()
            with patch.object(frradioplaques, 'draw', wraps=frradioplaques.draw) as plaque:
                frregulatorysigns._draw(mesh, (0., 0., 0.), self.travel, faces, .93)
            self.assertEqual(plaque.call_args.args[1], expected)
            self.assertTrue(mesh.p)
        self.assertIsNone(frregulatorysigns._faces('FR:CE22[107.7]')[0].plate)

    def test_radio_snapshot_keeps_mapped_labels_and_frequencies(self):
        snapshot = json.loads(gzip.decompress(frregulatorysigns.RADIO_DATA.read_bytes()))
        self.assertEqual(snapshot['license'], 'ODbL-1.0')
        self.assertEqual(snapshot['source'], 'OpenStreetMap contributors')
        self.assertEqual(len(snapshot['sites']), 39)
        radio_faces = [row for row in frregulatorysigns._source_rows(snapshot, inferred=False)
                       if any(face.code == 'CE22' for face in row[2])]
        self.assertEqual(len(radio_faces), 40)
        for ident, lat, lon, direction, frequency, operator in (
                ('n13208564720', 48.2467856, 3.5447573, 105., '107.7', 'APRR'),
                ('n13751460383', 46.8186997, 1.6246563, 30., '93.5', 'INFO-ROUTE'),
                ('n14117010957', 48.8350914, 2.5758321, 275., '107.7', 'SANEF')):
            frame = geodesy.EnuFrame(lat, lon)
            sites = frregulatorysigns.nearby(frame, (-4., -4., 4., 4.))
            site = next(s for s in sites if s.ident == ident and s.bearing == direction)
            self.assertEqual((site.faces[0].frequency, site.faces[0].plate), (frequency, ('M9Z', operator)))
            mesh = signmesh.Mesh()
            with patch.object(frroadmesh, 'lettering', wraps=frroadmesh.lettering) as label:
                frregulatorysigns._draw(mesh, (0., 0., 0.), self.travel, site.faces, .93)
            self.assertIn(frequency, {call.args[1] for call in label.call_args_list})
            self.assertEqual(signmesh.print_ink(signmesh.RED) in mesh.tm, operator in ('APRR', 'SANEF'))

    def test_overlapping_motorway_shoulders_can_leave_a_clear_verge(self):
        roads_to_test = [(fid, spec._replace(width=16.5), line, s) for fid, spec, line, s in self.highways]
        self.pavement = signplacement.pavement([(spec.width/2., line) for _, spec, line, _ in roads_to_test])
        self.assertIsNone(motorway._median(roads_to_test, np.zeros(3)))
        emitted, = self.radios(roads_to_test=roads_to_test)
        self.assertGreater(np.dot(emitted['pos'][:2], self.right), 16.25)

    def test_procedural_radio_leaves_room_for_an_approaching_ramp(self):
        spec = self.highways[0][1]._replace(link=True)
        ramp = np.c_[np.array([115., 130.])[:, None]*self.travel + 42.*self.right, [0., 0.]]
        self.assertEqual(self.radios(roads_to_test=[*self.highways, ('ramp', spec, ramp, None)]), [])
        farther = ramp + [*(50.*self.travel), 0.]
        self.assertEqual(self.radios(roads_to_test=[*self.highways, ('ramp', spec, farther, None)]), self.radios())

    def test_known_gantry_clears_only_its_own_carriageway(self):
        def anchor(heading, side):
            x, y = self.travel*84. + self.right*8.*side
            lat, lon, _ = self.frame.enu_to_geodetic(x, y, 0.)
            return dict(point=[lon, lat], travel=heading, support='box')

        board = self.radios()
        with patch.object(frroaddecor, 'records', return_value=[anchor(self.travel, 1)]):
            self.assertEqual(self.radios(), [])
        with patch.object(frroaddecor, 'records', return_value=[anchor(-self.travel, -1)]):
            self.assertEqual(self.radios(), board)

    def test_schedule_is_widespread_without_repeating_the_a6_references(self):
        schedule = motorway.radio_stations()
        self.assertGreater(len(schedule), 5500)
        self.assertTrue({'A 4', 'A 10', 'A 16', 'A 40', 'A 64', 'A 75', 'A 89'} <= {row[2] for row in schedule})
        self.assertFalse(any(r in schedule for r in (*motorway.INFERRED_RADIO, motorway.ARDIERE_OSM_PR)))

    def test_schedule_alternates_direction_every_two_kilometres(self):
        stretch = sorted((row[3], direction[1]) for row, direction in motorway.radio_stations().items()
                         if row[2] == 'A 10' and 72 <= row[3] <= 82)
        self.assertEqual([pr for pr, _ in stretch], list(range(72, 83, 2)))
        self.assertEqual([pr for pr, north in stretch if north > .95], [74, 78, 82])
        self.assertEqual([pr for pr, north in stretch if north < -.95], [72, 76, 80])


if __name__ == '__main__':
    unittest.main()
