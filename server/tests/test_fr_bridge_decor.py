import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import frbridgedecor
import geodesy
import roads
import signmesh


FRAME = geodesy.EnuFrame(*frbridgedecor.NANTUA)
BOX = (-40., -20., 40., 20.)


def bridge(fid, y, z, direction):
    spec = roads.Spec(10., 'paved', False, 'motorway', True, dir=direction)
    return fid, spec, np.array([[-50., y], [50., y]]), np.array([z, z+3.]), 0.


def parapet(y, z, direction, deck):
    outer = np.array([[-50., y], [50., y]])
    return dict(deck=deck, edge=outer, out=np.array([[0., direction], [0., direction]]),
                z=np.array([z, z+3.]), ends=[])


class FrenchBridgeDecorTest(unittest.TestCase):
    def setUp(self):
        self.roads = frbridgedecor.highways([bridge('east', 0., 100., 1), bridge('west', 15., 110., -1)])
        self.parapets = [parapet(-5.45, 100., -1, 0), parapet(5.45, 100., 1, 0),
                         parapet(9.55, 110., -1, 1), parapet(20.45, 110., 1, 1)]

    def test_sos_uses_parallel_right_kerb_at_solved_road_height(self):
        surveyed = [{'id': 100, 'point': np.array([5., -7., 0.])},
                    {'id': 101, 'point': np.array([5., 7., 0.])},
                    {'id': 102, 'point': np.array([5., .5, 0.])}]
        with patch('roadphones.nearby', return_value=surveyed):
            out = frbridgedecor.phones(FRAME, BOX, self.roads, self.parapets, {0})
        self.assertEqual(set(out), {100, 101})
        self.assertEqual(out[100][0], 'fr_sos_phone')
        self.assertTrue(np.allclose(out[100][1:4], (5., -5.38, 101.95)))
        self.assertTrue(np.allclose(out[101][1:4], (5., 5.38, 101.95)))

    def test_reference_plate_can_fit_on_inner_parapet_of_two_staggered_decks(self):
        lat, lon, _ = FRAME.enu_to_geodetic(5., 7., 0.)
        data = [[round(lon*1e7), round(lat*1e7), 'A 40', 118]]
        mesh = signmesh.Mesh()
        placed, leftover = frbridgedecor.markers(FRAME, BOX, self.roads, self.parapets, (), (), data,
                                                lambda *_: True, mesh)
        self.assertFalse(leftover)
        self.assertEqual(placed[0]['support'], 'deck-inner-parapet')
        self.assertAlmostEqual(placed[0]['pos'][1], 5.38, places=2)
        self.assertAlmostEqual(placed[0]['pos'][2], 102.49, places=2)
        self.assertTrue(mesh.t)

    def test_viaduct_name_requires_the_eastbound_source_and_mount(self):
        mesh = signmesh.Mesh()
        self.assertEqual(frbridgedecor.nantua(FRAME, BOX, self.roads, self.parapets, (), {}, mesh), [])
        placed = frbridgedecor.nantua(FRAME, BOX, self.roads, self.parapets, (), {'east': 156266182}, mesh)
        self.assertEqual(placed[0]['length_m'], 1900)
        self.assertLess(placed[0]['pos'][1], -5.45)
        self.assertAlmostEqual(placed[0]['pos'][2], 102.34)
        self.assertIn(signmesh.WINTER_GREY_INK, mesh.tm)
        self.assertIn(signmesh.print_ink(signmesh.GLYPH_WHITE), mesh.tm)
        self.assertNotIn(signmesh.print_ink(signmesh.GLYPH), mesh.tm)

    def test_ardiere_bridge_id_only_uses_its_northbound_outer_parapet(self):
        signature, (site,) = frbridgedecor._bridge_id_catalogue()
        lon, lat = site['point']
        frame = geodesy.EnuFrame(lat, lon)
        axis = np.asarray(site['travel']) / np.linalg.norm(site['travel'])
        right = np.array([axis[1], -axis[0]])
        line = np.outer([-30., 30.], axis)
        spec = roads.Spec(10., 'paved', False, 'motorway', True, dir=1)
        part = ('nb', spec, np.c_[line, [166., 167.]], 0.)
        parapets = [dict(deck=0, edge=line + 5.45 * right, out=np.stack((right, right)),
                         z=np.array([166., 167.]), ends=[])]
        mesh = signmesh.Mesh()
        ways = {'nb': 177808035}
        self.assertEqual(frbridgedecor.bridge_ids(frame, BOX, [part], [], (), ways, mesh), [])
        self.assertEqual(frbridgedecor.bridge_ids(frame, BOX, [part], parapets, (), {'nb': 177808037}, mesh), [])
        reverse = ('nb', spec._replace(dir=-1), part[2], 0.)
        self.assertEqual(frbridgedecor.bridge_ids(frame, BOX, [reverse], parapets, (), ways, mesh), [])
        inferred = dict(site, inferred=True, id='competing-bridge-id')
        with patch.object(frbridgedecor, '_bridge_id_catalogue', return_value=(signature, [inferred, site])):
            (placed,) = frbridgedecor.bridge_ids(frame, BOX, [part], parapets, (), ways, mesh)
        self.assertEqual(placed['id'], site['id'])
        self.assertEqual(placed['name'], 'PI 411.1 ARDIERE')
        self.assertEqual(placed['support'], 'deck-parapet')
        self.assertGreater(np.dot(placed['pos'][:2], right), 5.45)
        self.assertGreater(placed['pos'][2], 166.5)
        self.assertIn(signmesh.BLUE, mesh.tm)

    def test_inferred_plates_use_public_decks_and_do_not_invent_structure_numbers(self):
        part = bridge('local', 0., 110., 0)
        part = (part[0], part[1]._replace(cls='primary', oneway=False), *part[2:])
        parapets = [parapet(-5.45, 110., -1, 0), parapet(5.45, 110., 1, 0)]
        mapped = {'local': (42, 'D 1084', '')}
        mesh = signmesh.Mesh()
        rows = frbridgedecor.inferred_plates(FRAME, BOX, [part], parapets, (), mapped, (), mesh)
        self.assertEqual([row['name'] for row in rows], ['PONT D 1084', 'PONT D 1084'])
        self.assertCountEqual([int(row['into'][0]) for row in rows], [1, -1])
        self.assertTrue(all(row['inferred'] and 'structure_ref' not in row for row in rows))
        self.assertTrue(all(abs(row['pos'][1]) > 5.45 for row in rows))
        self.assertFalse(frbridgedecor.inferred_plates(FRAME, BOX, [part], [], (), mapped, (), mesh))

    def test_plate_source_reads_numbered_roads_and_stays_off_private_bridges(self):
        fields = SimpleNamespace(attrs={'tags': [
            '{"ref":"A40;E62","bridge:name":"Viaduc de Nantua"}',
            '{"ref":"D 1084 bis","access":"private"}',
        ]})
        self.assertEqual(frbridgedecor.plate_source(fields, 0, 42), (42, 'A 40', 'VIADUC DE NANTUA'))
        self.assertIsNone(frbridgedecor.plate_source(fields, 1, 43))


if __name__ == '__main__':
    unittest.main()
