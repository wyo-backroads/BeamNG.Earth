import unittest

import numpy as np

import buildings
import frhistoric_landmarks as gates
from geodesy import EnuFrame


# The 2026-11-18 Overture outline of the reviewed OSM footprint w43899570.
GRENOBLE = np.array([[5.719333291,45.193602187], [5.719429851,45.193522799],
                     [5.719537139,45.193590846], [5.719440579,45.193666453]])
RECTANGLE = np.array([[-7.,-3.], [7.,-3.], [7.,3.], [-7.,3.]])


def render(gate, *, lite=False, collision=False):
    mesh = buildings.Mesh()
    gates.draw(mesh, gate, 100., 100.4, buildings._Looks(.45), lite=lite, collision=collision)
    xyz, uv, tri, materials, _ = mesh.arrays()
    edges = xyz[tri[:,1:]]-xyz[tri[:,0,None]]
    cross = np.cross(edges[:,0], edges[:,1])
    assert np.isfinite(xyz).all() and np.isfinite(uv).all() and (np.linalg.norm(cross, axis=1)>1e-8).all()
    return xyz, tri, materials


def blocked(xyz, tri, gate, x, z):
    """Does any face intersect a line through the vault at this span position and height?"""
    across = (xyz[:,:2]-gate.centre) @ gate.across
    for row in np.column_stack((across,xyz[:,2]))[tri]:
        steps = np.roll(row,-1,axis=0)-row
        area = np.linalg.det(np.array([steps[0], steps[1]]))
        if abs(area) < 1e-9:
            continue
        d = np.array([x,z])-row
        side = steps[:,0]*d[:,1]-steps[:,1]*d[:,0]
        if (side >= -1e-9).all() or (side <= 1e-9).all():
            return True
    return False


class HistoricLandmarksTest(unittest.TestCase):
    def test_selection_requires_evidence(self):
        self.assertEqual(gates.select('w43899570@11', {}), 'grenoble_france')
        self.assertEqual(gates.select('w41497744@12', {'historic':'monument'}), 'dijon_guillaume')
        self.assertEqual(gates.select(None, {'ref:mhs':'pa00117200'}), 'grenoble_laurent')
        self.assertEqual(gates.select(None, {'historic':'city_gate'}), 'city_gate')
        self.assertEqual(gates.select(None, {'class':'triumphal_arch'}), 'triumphal_arch')
        self.assertIsNone(gates.select('w148699766', {'name':'Pont de la Porte de France'}))
        self.assertIsNone(gates.select(None, {'name':'Porte de France','historic':'monument'}))
        self.assertIsNone(gates.select('w43899570@11', {'ruins':'yes'}))

    def test_unknown_square_without_direction_keeps_original(self):
        square = RECTANGLE*np.array((.5, 1.0))
        self.assertIsNone(gates.plan('city_gate', square, {}))
        self.assertIsNotNone(gates.plan('city_gate', square, {}, passage=(0.,1.)))
        self.assertIsNone(gates.plan('city_gate', RECTANGLE, {'_holes': True}))
        self.assertIsNone(gates.plan('city_gate', RECTANGLE, {'min_height': 4.0}))
        wing = np.array([[-7.,-3.], [7.,-3.], [7.,3.], [5.,3.],
                         [5.,2.], [-5.,2.], [-5.,3.], [-7.,3.]])
        self.assertIsNone(gates.plan('city_gate', wing, {}, passage=(0.,1.)))

    def test_grenoble_gate_uses_true_polygon_and_slated_hip(self):
        frame = EnuFrame(*gates.SITES['grenoble_france'].centre)
        east, north, _ = frame.geodetic_to_enu(GRENOBLE[:,1], GRENOBLE[:,0], np.zeros(4))
        ring = np.column_stack((east,north))
        gate = gates.plan('grenoble_france', ring, {})
        self.assertIsNotNone(gate)
        self.assertEqual(gate.height, 21.)
        self.assertLess(gate.through[0], 0.)
        self.assertGreater(gate.through[1], 0.)
        slate = buildings.MATERIALS.index(buildings.ROOF_SLATE_DARK)
        for lite, collision in ((False,False), (True,False), (False,True)):
            xyz, tri, mat = render(gate, lite=lite, collision=collision)
            np.testing.assert_allclose(xyz[:,:2].min(0), ring.min(0), atol=1.e-6)
            np.testing.assert_allclose(xyz[:,:2].max(0), ring.max(0), atol=1.e-6)
            self.assertAlmostEqual(xyz[:,2].max(), 121.4)
            self.assertGreater((mat==slate).sum(), 12)
            self.assertTrue(blocked(xyz, tri, gate, 0., 101.))  # the recessed memorial remains in the old passage
            self.assertFalse(blocked(xyz, tri, gate, 0., 104.5))
            self.assertLess(len(tri), 550 if not (lite or collision) else 170)

    def test_dijon_vault_remains_open_in_far_shape_and_collision(self):
        gate = gates.plan('dijon_guillaume', RECTANGLE, {})
        self.assertIsNotNone(gate)
        self.assertEqual(gate.height, 14.)
        for lite, collision in ((False,False), (True,False), (False,True)):
            xyz, tri, materials = render(gate, lite=lite, collision=collision)
            self.assertFalse(blocked(xyz, tri, gate, 0., 104.))
            self.assertTrue(blocked(xyz, tri, gate, gate.half_opening+.3, 104.))
            self.assertTrue(blocked(xyz, tri, gate, 0., 111.))
            self.assertAlmostEqual(xyz[:,2].max(), 114.4)
            self.assertNotIn(buildings.MATERIALS.index(buildings.ROOF_SLATE_DARK), materials)
