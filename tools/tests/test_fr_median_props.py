"""Check the three emitted concrete modules, including the actual collision geometry."""
from collections import Counter
import json
from pathlib import Path
import unittest
import xml.etree.ElementTree as ET

import numpy as np


ASSETS = Path(__file__).resolve().parents[2] / 'mod/beamng_earth/levels/beamng_earth/art/shapes/beamngEarth'


def geometry(node):
    xyz = np.fromstring(node.find('.//{*}float_array').text, sep=' ').reshape(-1, 3)
    indices = np.fromstring(node.find('.//{*}triangles/{*}p').text, sep=' ', dtype=int).reshape(-1, 3)
    return xyz, indices


class FrenchConcreteTest(unittest.TestCase):
    def test_shapes_are_closed_at_both_details_and_collision_matches_the_face(self):
        materials = json.loads((ASSETS / 'fr_road_surfaces.materials.json').read_text())
        for name, half in (('fr_dba', .30), ('fr_dba_end', .30), ('fr_gba', .24)):
            model = 'bne_' + name
            xml = ET.parse(ASSETS / (model + '.dae'))
            mat, = xml.findall('.//{*}material')
            self.assertEqual(materials[mat.get('name')]['mapTo'], mat.get('name'))
            nodes = {s.get('name') for s in xml.findall('.//{*}node')}
            self.assertIn('Colmesh_' + model + '-1', nodes)
            detailed, far, collision = [geometry(g) for g in xml.findall('.//{*}geometry')]
            for near, solid in zip(detailed, collision):
                np.testing.assert_array_equal(near, solid)
            self.assertLessEqual(len(detailed[1]), 28)
            self.assertLessEqual(len(far[1]), 12)
            for xyz, indices in (detailed, far):
                np.testing.assert_allclose(xyz.min(0), (-half, -1.5, 0.))
                np.testing.assert_allclose(xyz.max(0), (half, 1.5, .81))
                front = xyz[xyz[:, 1] == 1.5]
                self.assertEqual(front[:, 2].min(), 0.)
                self.assertAlmostEqual(front[:, 2].max(), .09 if name.endswith('_end') else .81)
                top = xyz[xyz[:, 2] == .81]
                self.assertAlmostEqual(np.ptp(top[:, 0]), .15)
                self.assertAlmostEqual(top[:, 0].max(), 0. if name == 'fr_gba' else .075)
                faces = xyz[indices]
                a, b, c = faces.transpose(1, 0, 2)
                self.assertTrue(np.all(np.linalg.norm(np.cross(b-a, c-a), axis=1) > 1e-6))
                self.assertGreater(np.sum(np.cross(a, b)*c), 0.)
                edges = Counter((tuple(p), tuple(q)) for tri in faces for p, q in zip(tri, np.roll(tri, 1, axis=0)))
                for (p, q), n in edges.items():
                    self.assertEqual((n, edges[q, p]), (1, 1))


if __name__ == '__main__':
    unittest.main()
