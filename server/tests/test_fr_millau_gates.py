"""The mapped closure gets two raised arms on its own carriageway."""
from unittest import TestCase

import numpy as np

import frmillaugates
import geodesy
import roads
import signmesh
import signplacement


class MillauClosureGatesTest(TestCase):
    def test_each_bridge_entry_gets_one_pair_on_clear_verges(self):
        for site, pin, way, north, source in frmillaugates.SITES:
            with self.subTest(site=site):
                frame = geodesy.EnuFrame(*pin)
                spec = roads.Spec(10., 'paved', False, 'motorway', True, dir=north)
                adjacent = spec._replace(dir=-north)
                geometry = [('host', spec, np.array([[0., -60., 0.], [0., 60., 0.]]), frame.lon0),
                            ('adjacent', adjacent, np.array([[-14., -60., 0.], [-14., 60., 0.]]), frame.lon0)]
                box = (-25., -40., 25., 40.)
                mesh = signmesh.Mesh()
                elev = lambda lat, lon: np.zeros_like(lat)
                ground = lambda x, y: np.zeros_like(x)
                data = frmillaugates.add(frame, box, geometry, {'host': way}, elev, ground, mesh)
                gates = [r for r in data if r['kind'] == 'millau-closure-gate']
                self.assertEqual({r['side'] for r in gates}, {'outer', 'median'})
                self.assertEqual(len(gates), 2)
                self.assertEqual(len([r for r in data if r['kind'] == 'millau-closure-display']), 1)
                self.assertTrue(all(r['site'] == site and r['source'] == source for r in data))
                self.assertTrue(all(abs(r['pos'][0]) > 5. for r in data))
                self.assertTrue(all(r['into'] == [0., float(north)] for r in data))
                self.assertTrue({signmesh.RED, signmesh.WHITE, signmesh.YELLOW} <= set(mesh.tm))
                self.assertGreater(np.max(np.asarray(mesh.p)[:, 2]), 5.)

                bad = [('host', spec._replace(dir=-north), geometry[0][2], frame.lon0), geometry[1]]
                self.assertEqual(frmillaugates.add(frame, box, bad, {'host': way}, elev, ground, mesh), [])
                west = [(-20., -45.), (-5.1, -45.), (-5.1, 45.), (-20., 45.)]
                east = [(5.1, -45.), (20., -45.), (20., 45.), (5.1, 45.)]
                blocked = signplacement.Context([west, east])
                self.assertEqual(frmillaugates.add(frame, box, geometry, {'host': way}, elev, ground, mesh,
                                                   obstacles=blocked), [])
                blocked_median = signplacement.Context([west if north > 0 else east])
                partial = frmillaugates.add(frame, box, geometry, {'host': way}, elev, ground, mesh,
                                            obstacles=blocked_median)
                self.assertEqual([r['side'] for r in partial if r['kind'] == 'millau-closure-gate'], ['outer'])

                if north > 0:
                    mapped = (0., 0., 'lift_gate', {}, 'osm:n1701002593')
                    other = (0., 22., 'lift_gate', {}, 'other')
                    self.assertEqual(frmillaugates.hide_replaced_gate(frame, [mapped, other], [(mesh, data)]), [other])
                    self.assertEqual(frmillaugates.hide_replaced_gate(frame, [mapped], []), [mapped])
