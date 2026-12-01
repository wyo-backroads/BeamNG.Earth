"""Mapped French sign inputs and driver-facing native placement."""
from types import SimpleNamespace
import unittest

import numpy as np

import frregulatorysigns as signs
import furniture
import geodesy
import mapgeom
import signmesh as sm


FRAME = geodesy.EnuFrame(50.6734, 1.6552)
BOX = (0., 0., 100., 100.)


def roads(direction=0):
    spec = SimpleNamespace(cls='secondary', kind='paved', dir=direction, oneway=bool(direction), width=7.2)
    return [('road', spec, np.asarray(((0., 40., 6.), (92., 40., 6.))), 1.65)]


class FrenchMappedSignsTest(unittest.TestCase):
    def test_mapped_sign_codes_preserve_exact_speed_distance_and_extent(self):
        got = signs._faces('FR:AB7,EB10;FR:B6d,M2[1500m];FR:C4a[70];FR:A17,M1[150]')
        self.assertEqual(got, (signs.Face('AB7'), signs.Face('B6D', plate=('M2', '1500 m')),
                               signs.Face('C4A', 70), signs.Face('A17', plate=('M1', '150 m'))))
        self.assertEqual(signs._faces('DE:B0;B6d,M9z[SAUF RIVERAINS];FR:C4b;FR:B25[²]'), ())
        self.assertEqual(signs._faces('FR:B7a,[Sauf Riverains]'), ())

    def test_vehicle_face_in_bundle_obeys_way_and_carriageway_geometry(self):
        sign = signs.Site('n7', (50., 35.), (signs.Face('B7A'),), side=1, way=20)
        args = dict(country_at=lambda *_: 'FR', sites=[sign])
        mesh = sm.Mesh()
        self.assertFalse(signs.add(FRAME, roads(), BOX, mesh, way_ids={'road': 21}, **args))
        self.assertFalse(signs.add(FRAME, roads(-1), BOX, mesh, way_ids={'road': 20}, **args))
        out, = signs.add(FRAME, roads(1), BOX, mesh, way_ids={'road': 20}, **args)
        self.assertEqual(out['into'], [1., 0.])
        self.assertEqual(out['code'], 'B7A')
        self.assertLess(out['pos'][1], 40.)
        self.assertIn(sm.print_ink(sm.BLACK), mesh.tm)
        self.assertFalse(signs.add(FRAME, roads(1), BOX, mesh, way_ids={'road': 20},
                                   country_at=lambda *_: 'BE', sites=[sign]))

    def test_ambiguous_centerline_sign_needs_direction_and_known_stacks_share_one_post(self):
        faces = (signs.Face('AB6'), signs.Face('B6D', plate=('M2', '250 m')))
        mesh = sm.Mesh()
        no_direction = signs.Site('n8', (50., 40.), faces)
        args = dict(country_at=lambda *_: 'FR', way_ids={})
        self.assertFalse(signs.add(FRAME, roads(), BOX, mesh, sites=[no_direction], **args))
        mapped = signs.Site('n8', (50., 40.), faces, side=1)
        row, = signs.add(FRAME, roads(), BOX, mesh, sites=[mapped], **args)
        self.assertEqual(row['codes'], ['AB6', 'B6D'])
        self.assertEqual(row['pos'][2], 6.)
        self.assertIn(sm.RED, mesh.tm)

    def test_live_nodes_are_collected_from_the_existing_signal_request(self):
        lat, lon, _ = FRAME.enu_to_geodetic(50., 35., 0.)
        feature = mapgeom.build('infrastructure', np.array(['gers-sign']),
                                [(mapgeom.POINT, [[np.array([[lon, lat]])]])])
        feature.attrs.update({'class': np.array(['road_sign']), 'src_record': np.array(['n8551125833@2']),
                              'tags': np.array(['{"traffic_sign":"FR:B6d","direction":"135"}'])})
        md = SimpleNamespace(cell=lambda *_a, **_k: SimpleNamespace(layers={'infrastructure': feature}))
        found = []
        furniture.signals_for(md, FRAME, ['one-cell'], regulatory_signs_out=found)
        got, = found
        self.assertEqual((got.ident, got.faces, got.bearing),
                         ('n8551125833', (signs.Face('B6D'),), 135.))

    def test_existing_matching_roundabout_arrow_takes_precedence_over_same_mapped_face(self):
        site = signs.Site('n9', (50., 35.), (signs.Face('B21-1'), signs.Face('AB1')), side=1)
        records = signs.add(FRAME, roads(), BOX, sm.Mesh(), way_ids={}, country_at=lambda *_: 'FR', sites=[site],
                            roundabout_arrows=(((50., 35.), (1., 0.)),))
        row, = records
        self.assertEqual(row['codes'], ['AB1'])


if __name__ == '__main__':
    unittest.main()
