from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from xml.etree import ElementTree

import numpy as np

import frmetro
import geodesy
import signplacement


ABBESSES = (48.8844155, 2.3386362)
MONCEAU = (48.8803846, 2.3095165)
PARIS = geodesy.EnuFrame(*ABBESSES)


def ground(points):
    return np.full(len(points), 19., dtype=float)


def run(frame=PARIS, box=(-5., -5., 5., 5.), *, obstacles=(), traffic=(), z=ground,
        props=(), crossings=(), parking=(), roads=(), walks=()):
    return frmetro.rows(frame, box, roads, walks, z, signplacement.Context(traffic),
                        signplacement.Context(obstacles), props, crossings=crossings, parking=parking)


class ParisMetroEntrances(TestCase):
    def test_catalogue_has_verified_entrance_styles(self):
        _, points = frmetro._inventory()
        by_id = {entry[0]: entry[1:] for entry in points}
        self.assertGreater(len(points), 1000)
        self.assertEqual(sum(entry[3] == 2 for entry in points), 3)
        self.assertEqual(by_id[258885375], [*ABBESSES, 2, 13.1])
        self.assertEqual(by_id[12596143656], [*MONCEAU, 1, 259.9])
        self.assertEqual(by_id[602612813][2], 2)

    def test_pin_is_owned_once_and_orientation_follows_the_stair(self):
        rows, rings = run()
        self.assertEqual(rows, [['fr_metro_canopy', 0., 0., 19., 346.9, 1., 3.18, .16]])
        self.assertEqual(len(rings), 1)
        self.assertEqual(run(box=(-8., -8., 0., 8.))[0], [])
        self.assertEqual(run(box=(0., -8., 8., 8.))[0], rows)
        found, _ = run(geodesy.EnuFrame(*MONCEAU))
        self.assertEqual(found, [['fr_metro_guimard', 0., 0., 19., 100.1, 1., 2.944, .16]])
        self.assertFalse(frmetro.relevant(geodesy.EnuFrame(45.755, 4.827), (-30., -30., 30., 30.)))

    def test_vehicle_and_building_clearance_block_unsafe_stairs(self):
        blocked = [[(-5., 1.), (5., 1.), (5., 6.), (-5., 6.)]]
        self.assertEqual(run(traffic=blocked)[0], [])
        self.assertEqual(run(obstacles=blocked)[0], [])
        self.assertEqual(run(props=[['bench', .0, .9, 19.]])[0], [])
        self.assertEqual(run(parking=[(0., 2., 19., 0.)])[0], [])
        self.assertEqual(run(crossings=[{'a': (-4., 1., 19.), 'b': (4., 1., 19.), 'w': 2.}])[0], [])
        self.assertEqual(run(z=lambda points: points[:, 1]*.12 + 19.)[0], [])

    def test_narrow_pedestrian_strip_cannot_be_blocked_entirely(self):
        row, = run()[0]
        self.assertEqual(row[0], 'fr_metro_canopy')
        narrow = [[(-6., -3.), (-1.65, -3.), (-1.65, 7.), (-6., 7.)],
                  [(2.78, -3.), (7., -3.), (7., 7.), (2.78, 7.)]]
        self.assertEqual(run(obstacles=narrow)[0], [])

    def test_generic_mouth_uses_nearby_street_axis_when_unsurveyed(self):
        _, points = frmetro._inventory()
        _, lat, lon, _, _ = next(p for p in points if p[3:] == [0, None])
        frame = geodesy.EnuFrame(lat, lon)
        spec = SimpleNamespace(cls='residential')
        street = [('street', spec, [[-10., -4.5, 19.], [10., -4.5, 19.]], None)]
        self.assertEqual(run(frame, box=(-2., -2., 2., 2.))[0], [])
        row, = run(frame, box=(-2., -2., 2., 2.), roads=street)[0]
        self.assertEqual((row[0], row[4]), ('fr_metro_stair', 270.))

    def test_all_three_models_include_lods_and_collision(self):
        root = Path(__file__).resolve().parents[2] / 'mod' / 'beamng_earth'
        folder = root / 'levels/beamng_earth/art/shapes/beamngEarth/fr_metro'
        lua = (root / 'lua/ge/extensions/beamngEarth/trees.lua').read_text()
        ns = {'c': 'http://www.collada.org/2005/11/COLLADASchema'}
        for group, half, height in frmetro.ASSETS:
            self.assertIn(f'{group} = {height:g}', lua)
            doc = ElementTree.parse(folder / f'bne_{group}.dae')
            self.assertEqual(len(doc.findall('.//c:geometry', ns)), 3)
            self.assertTrue(any(node.get('name', '').startswith('Colmesh_') for node in doc.findall('.//c:node', ns)))
            for source in doc.findall('.//c:source', ns):
                if not source.get('id', '').endswith('-p'):
                    continue
                positions = np.fromstring(source.find('c:float_array', ns).text, sep=' ').reshape(-1, 3)
                self.assertLessEqual(np.max(np.abs(positions[:, 0])), half+.001)
                self.assertLessEqual(np.max(positions[:, 1]), 3.99)
                self.assertLessEqual(np.max(positions[:, 2]), height+.006)
