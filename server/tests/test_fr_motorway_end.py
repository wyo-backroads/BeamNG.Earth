"""French C208 faces on directed motorway-to-local-road transitions."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import frendmotorway as signs
import signmesh


BOX = (-80., -20., 40., 20.)


def road(fid, cls, points, *, direction=1, link=False, z=0.):
    spec = SimpleNamespace(cls=cls, kind='paved', oneway=direction != 0, dir=direction, width=8., link=link)
    return fid, spec, np.c_[points, np.full(len(points), z)], 1.9


class MotorwayEndTest(unittest.TestCase):
    def setUp(self):
        self.ramp = road('ramp', 'motorway', [(-70., 0.), (0., 0.)], link=True)
        self.local = road('roundabout', 'primary', [(0., 0.), (0., 35.)], direction=0)

    def test_exit_ramp_to_roundabout_gets_one_face_with_red_slash(self):
        mesh = signmesh.Mesh()
        paths = [self.ramp, self.local]
        row, = signs.add(paths, BOX, lambda *_: 'FR', mesh)
        self.assertEqual(row['kind'], 'fr_motorway_end')
        np.testing.assert_allclose(row['xy'], [-24., -5.65])
        self.assertEqual(row['into'], [1., 0.])
        tris = np.asarray(mesh.t)[np.asarray(mesh.tm) == signmesh.RED]
        self.assertEqual(len(tris), 2)
        p = np.asarray(mesh.p)[tris]
        self.assertTrue(np.all(np.cross(p[:, 1]-p[:, 0], p[:, 2]-p[:, 0])[:, 0] < 0.))
        other = signs.add(paths[::-1], (-24., -20., 40., 20.), lambda *_: 'FR', signmesh.Mesh())
        self.assertEqual(other, [row])
        self.assertEqual(signs.add(paths, (-80., -20., -24., 20.), lambda *_: 'FR', signmesh.Mesh()), [])

    def test_no_board_at_motorway_continuation_or_grade_separation(self):
        through = road('through', 'motorway', [(0., 0.), (40., 0.)])
        deck = road('deck', 'primary', [(0., 0.), (0., 40.)], z=5.)
        backwards = road('merge', 'motorway', [(-70., 0.), (0., 0.)], direction=-1, link=True)
        for paths in ([self.ramp, self.local, through], [self.ramp, deck], [backwards, self.local]):
            self.assertEqual(signs.add(paths, BOX, lambda *_: 'FR', signmesh.Mesh()), [])
        self.assertEqual(signs.add([self.ramp, self.local], BOX, lambda *_: 'BE', signmesh.Mesh()), [])

    def test_verified_roundabout_interior_connection(self):
        points = [(15., -20.), (0., -10.), (0., 0.), (0., 10.), (15., 20.), (35., 0.), (15., -20.)]
        ring = road('ring', 'primary', points, direction=-1)
        visible = lambda paths, **options: signs.add(paths, BOX, lambda *_: 'FR', signmesh.Mesh(), **options)
        self.assertEqual(visible([self.ramp, ring]), [])
        placed, = visible([self.ramp, ring], roundabouts={'ring'})
        np.testing.assert_allclose(placed['xy'], [-24., -5.65])
        elevated = road('ring', 'primary', points, z=2.)
        self.assertEqual(visible([self.ramp, elevated], roundabouts={'ring'}), [])
        through = road('through', 'motorway', [(0., 0.), (80., 0.)])
        self.assertEqual(visible([self.ramp, ring, through], roundabouts={'ring'}), [])

    def test_directed_bridge_abutment_is_an_onward_connection(self):
        visible = lambda paths, **options: signs.add(paths, BOX, lambda *_: 'FR', signmesh.Mesh(), **options)
        trunk = road('bridge', 'trunk', [(0., 0.), (40., 0.)])[1]
        motorway = road('bridge', 'motorway', [(0., 0.), (40., 0.)])[1]
        self.assertEqual(len(visible([self.ramp], bridge_ends=[((0., .35), trunk)])), 1)
        self.assertEqual(visible([self.ramp], bridge_ends=[((0., 1.), trunk)]), [])
        self.assertEqual(visible([self.ramp, self.local], bridge_ends=[((0., 0.), motorway)]), [])
        self.assertEqual(visible([], bridge_ends=[((0., 0.), trunk)]), [])


if __name__ == '__main__':
    unittest.main()
