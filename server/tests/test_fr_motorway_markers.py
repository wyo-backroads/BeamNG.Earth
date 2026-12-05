"""Source and shoulder placement of the photographed A6 PR 411 assembly."""

import unittest
from unittest.mock import patch

import numpy as np

import frmotorwaymarkers as motorway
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

    def test_reviewed_concession_can_have_a_plain_inferred_radio_board(self):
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
        self.assertEqual(emitted['name'], 'FM 107.7')
        self.assertNotIn('operator', emitted)
        italic.assert_not_called()
        self.assertEqual(radio(self.highways, occupied=[emitted['pos']]), [])
        self.assertEqual(radio(self.highways + ramp), [])


if __name__ == '__main__':
    unittest.main()
