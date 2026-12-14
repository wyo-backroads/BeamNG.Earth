from dataclasses import replace
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import cdae
import frrailapproaches as approach
import frwarningsmesh
import geodesy
import railxing
import roads
import signmesh as sm


def flat(xy):
    return np.zeros(len(xy))


class FrenchRailApproachTest(unittest.TestCase):
    frame = geodesy.EnuFrame(46., 5.)
    line = np.array(((0., -201., 0.), (0., 201., 0.)))
    spec = roads.Spec(6., 'paved', False, 'secondary')
    box = (-220., -220., 220., 220.)

    def plan(self, rows, *, box=None, roads_=None, **kw):
        mesh = sm.Mesh()
        records = approach.add(self.frame, box or self.box, mesh, approaches=rows,
                               roads=roads_ if roads_ is not None else [('D8', self.spec, self.line, 5.)],
                               ground=flat, **kw)
        return mesh, records

    def crossing(self, *, gated=True, automatic=True, ungated=False, spec=None):
        return railxing.FrenchCrossing('D8', spec or self.spec, self.line[:, :2], 198., 204., gated, automatic, ungated)

    def test_automatic_countdown_both_directions_outside_outer_rails(self):
        mesh, result = self.plan([self.crossing()])
        self.assertEqual([r['stripes'] for r in result], [3, 2, 1, 3, 2, 1])
        self.assertEqual([r['distance_m'] for r in result], [150, 100, 50, 150, 100, 50])
        self.assertEqual([r['pos'][1] for r in result], [-153., -103., -53., 153., 103., 53.])
        self.assertGreater(min(r['pos'][0] for r in result[:3]), 3.)
        self.assertLess(max(r['pos'][0] for r in result[3:]), -3.)
        self.assertEqual(result[0]['into'], [0., 1.])
        self.assertEqual(result[3]['into'], [0., -1.])
        self.assertEqual([r['legend'] for r in result], ['SIGNAL AUTOMATIQUE', '', '', 'SIGNAL AUTOMATIQUE', '', ''])
        with TemporaryDirectory() as directory:
            output = Path(directory) / 'rail_warning.cdae'
            self.assertTrue(mesh.write(output))
            self.assertTrue(cdae.read(output))

    def test_explicit_ungated_and_optional_urban_markers(self):
        row = self.crossing(gated=False, automatic=False, ungated=True,
                            spec=self.spec._replace(urban=True, oneway=True, dir=-1))
        _, result = self.plan([row])
        self.assertEqual([(r['code'], r['stripes'], r['distance_m'], r['legend']) for r in result], [('A8', 0, 45, '')])
        self.assertEqual(result[0]['into'], [0., -1.])
        _, unknown = self.plan([self.crossing(gated=False, automatic=False)])
        self.assertEqual(unknown, [])

    def test_tile_seam_ownership_and_occupied_verge(self):
        rows = [self.crossing()]
        _, north = self.plan(rows, box=(-220., 0., 220., 220.))
        _, south = self.plan(rows, box=(-220., -220., 220., 0.))
        _, all_rows = self.plan(rows)
        self.assertEqual(south + north, all_rows)
        _, without_blocked = self.plan(rows, occupied=[south[0]['pos']])
        self.assertEqual(without_blocked, south[1:] + north)

    def test_split_road_follows_oneway_compatible_continuation(self):
        line_a = np.array(((0., -68., 0.), (0., 205., 0.)))
        line_b = np.array(((0., -205., 0.), (0., -68., 0.)))
        row = railxing.FrenchCrossing('D8', self.spec, line_a[:, :2], 68., 68., True, False, False)
        _, output = self.plan([row], roads_=[('D8', self.spec, line_a, 5.)],
                              context_roads=[('D8b', self.spec, line_b, 5.)])
        self.assertEqual([i['pos'][1] for i in output], [-150., -100., -50., 150., 100., 50.])
        opposite = self.spec._replace(oneway=True, dir=-1)
        _, output = self.plan([row], roads_=[('D8', self.spec, line_a, 5.), ('D8b', opposite, line_b, 5.)])
        self.assertEqual([i['pos'][1] for i in output], [-50., 150., 100., 50.])

    def test_inventory_warning_fits_short_urban_approach(self):
        line = np.array(((0., -33., 0.), (0., 10., 0.)))
        spec = self.spec._replace(urban=True)
        road = [('D8', spec, line, 5.)]
        row = railxing.FrenchCrossing('D8', spec, line[:, :2], 33., 33., True, True, False,
                                    inventory_id=123)
        _, output = self.plan([row], roads_=road)
        self.assertEqual([(i['code'], i['distance_m'], i['pos'][1]) for i in output], [('A7', 25, -25.)])
        _, mapped_only = self.plan([replace(row, inventory_id=None)], roads_=road)
        self.assertEqual(mapped_only, [])
        _, rural = self.plan([replace(row, spec=self.spec)], roads_=road)
        self.assertEqual(rural, [])

    def test_original_ink_stays_inside_actual_inner_red_border(self):
        inner = frwarningsmesh._triangle_rings()[-1] * approach.TRIANGLE_WIDTH
        after = np.roll(inner, -1, axis=0)
        edges = after - inner
        for code in ('A7', 'A8'):
            with self.subTest(code=code):
                mesh = sm.Mesh()
                approach._triangle(mesh, code, 0.)
                used = set(i for tri, mat in zip(mesh.t, mesh.tm) if sm.printed_material(sm.MATERIALS[mat]) for i in tri)
                self.assertGreater(len(used), 16)
                ink = np.asarray(mesh.p)[list(used)][:, (0, 2)]
                dx, dz = (ink[:, None, :] - inner).transpose(2, 0, 1)
                clearance = (edges[:, 0]*dz - edges[:, 1]*dx) / np.linalg.norm(edges, axis=1)
                self.assertGreater(float(clearance.min()), .018)

    def test_final_urban_road_overrides_isolated_grass_pixel_and_fits_both_sides(self):
        line = np.array(((0., -80., 0.), (0., 40., 0.)))
        road = [('D8', self.spec._replace(urban=True, width=8.), line, 5.)]
        row = railxing.FrenchCrossing('D8', self.spec, line[:, :2], 80., 80., False, False, False,
                                     inventory_id=123, disused_passive=True)
        grass = lambda lat, lon: np.zeros_like(lat, bool)
        mesh, out = self.plan([row], roads_=road, urban=grass)
        self.assertEqual([(r['code'], r['distance_m'], r['into'][1]) for r in out],
                         [('A8', 45, 1.), ('A8', 25, -1.)])
        for r in out:
            self.assertGreater(abs(r['pos'][0]), 4.)
        _, north = self.plan([row], roads_=road, urban=grass, box=(-220., 0., 220., 220.))
        _, south = self.plan([row], roads_=road, urban=grass, box=(-220., -220., 220., 0.))
        self.assertEqual(south + north, out)
        for tri, mat in zip(mesh.t, mesh.tm):
            if not sm.printed_material(sm.MATERIALS[mat]):
                continue
            a, b, c = np.asarray(mesh.p)[list(tri)]
            normal = np.cross(b-a, c-a)
            self.assertGreater(normal[1]*a[1], 0., "ink faces the approaching driver")

    def test_j10_real_width_and_stripes_descend_to_lane(self):
        for count in (1, 2, 3):
            mesh = sm.Mesh()
            approach._marker(mesh, 1.12, count)
            red = sm.print_ink(sm.RED)
            triangles = [np.asarray(mesh.p)[list(t)] for t, colour in zip(mesh.t, mesh.tm) if colour == red]
            self.assertEqual(len(triangles), 2 * count)
            for triangle in triangles:
                left = triangle[triangle[:, 0] < 0, 2]
                right = triangle[triangle[:, 0] > 0, 2]
                self.assertGreater(min(right), max(left))
                self.assertTrue(math.isclose(np.ptp(triangle[:, 0]), .20))


if __name__ == '__main__':
    unittest.main()
