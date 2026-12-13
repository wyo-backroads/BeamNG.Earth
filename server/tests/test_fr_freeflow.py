"""Electronic collection stays separate from traditional French booth sites."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import frtollsites
import frtollsource
import geodesy
import mapgeom
import signplacement
from test_fr_toll_sites import BOX, FRAME, flat, station
from test_worldprops import FakeMD, box, feats


class TollOwnershipTest(unittest.TestCase):
    def test_ign_generic_use_and_survey_floors_do_not_turn_a_toll_roof_into_a_shop(self):
        attrs = {'height': 7., 'class': 'commercial', 'level': 1., 'num_floors': 1.,
                 '_bdtopo_floors': True, '_bdtopo_business': True, 'src_record': 'w9999@9'}
        layer = feats('buildings', [
            ('anon', box(100., 100., 31., 12.), attrs),
            ('explicit-shop', box(100., 100., 31., 12.), dict(attrs, _bdtopo_business=False)),
            ('office', box(100., 100., 31., 12.), dict(attrs, num_floors=2.)),
            ('unrelated', box(160., 100., 31., 12.), attrs),
        ], mapgeom.POLYGON, FRAME)
        pts = [(100., 100.)]
        roofs = frtollsites._source_roofs(FakeMD({'buildings': layer}), [None], FRAME, np.array(pts), pts)
        self.assertEqual([r.id for r in roofs if r.replaceable], ['anon'])

    def test_untyped_survey_record_requires_shape_and_two_independent_crossings(self):
        attrs = {'height': 7.2, 'class': 'yes', 'tags': '{"building":"yes","source":"survey"}'}
        layer = feats('buildings', [
            ('anon', box(100., 100., 44., 16.), attrs),
            ('office', box(100., 100., 44., 16.), dict(attrs, tags='{"building":"yes","office":"company"}')),
            ('single', box(100., 180., 44., 16.), attrs),
            ('square', box(100., 100., 30., 30.), attrs),
        ], mapgeom.POLYGON, FRAME)
        pts = [(90., 100.), (110., 100.), (100., 180.), (100.1, 180.)]
        roofs = frtollsites._source_roofs(FakeMD({'buildings': layer}), [None], FRAME, np.array(pts), pts)
        self.assertEqual([r.id for r in roofs if r.replaceable], ['anon'])


class FreeFlowSourceTest(unittest.TestCase):
    def test_active_public_gantries_with_or_without_a_shared_span(self):
        spec = importlib.util.spec_from_file_location(
            'build_fr_toll_gantries', Path(__file__).resolve().parents[2] / 'tools/build_fr_toll_gantries.py')
        builder = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(builder)
        tags = {'highway': 'toll_gantry'}
        inputs = [[1, 1., 48., tags], [2, 1., 47., dict(tags, disused='yes')],
                  [3, 1., 46., dict(tags, access='private')], [4, 1., 45., tags],
                  [5, 1., 44., {'barrier': 'toll_booth'}], [6, 1., 49., tags], ['way', 100, [1, 2, 6]]]
        bounds = SimpleNamespace(at=lambda lat, lon: 'FR' if lat > 45 else 'ES')
        result = list(builder.crossings(inputs, bounds))
        self.assertEqual(result, [[1, 1., 48., {'gantry': '100'}], [6, 1., 49., {'gantry': '100'}]])

    def test_gantry_digest_changes_only_toll_tile_keys(self):
        with (patch('railtags.SIGNS_ON', True), patch('euguardrails.enabled', return_value=True),
              patch.object(frtollsource, 'nodes', return_value=[]),
              patch.object(frtollsites, '_references', return_value=[]),
              patch.object(frtollsource, 'gantries', return_value=['point']) as queried,
              patch.object(frtollsource, 'gantry_version', side_effect=['first', 'next'])):
            self.assertNotEqual(frtollsites.cache_parts(FRAME, BOX), frtollsites.cache_parts(FRAME, BOX))
            queried.return_value = []
            self.assertEqual(frtollsites.cache_parts(FRAME, BOX), ())


class FreeFlowTest(unittest.TestCase):
    def setUp(self):
        self.roads, nodes, _ = station(5., 10.)
        self.nodes = [(x, y, 'toll_gantry', {'gantry': 'shared', 'operator': 'SAPN'}, ident)
                      for x, y, _, _, ident in nodes]

    def test_shared_gantry_two_directions_payment_faces_and_no_booth_islands(self):
        self.assertFalse(frtollsites.plans(FRAME, BOX, flat, self.roads, self.nodes))
        sites = frtollsites.free_flow_plans(FRAME, BOX, flat, self.roads, self.nodes)
        site, = sites
        self.assertEqual(len(site.supports), 2)
        self.assertLess(site.supports[0].x, -10.)
        self.assertGreater(site.supports[1].x, 10.)
        self.assertFalse(site.pads)
        self.assertEqual([lane.direction for lane in site.lanes], [-1, -1, 1, 1])
        self.assertIn('72 H', site.name)
        (mesh, _), = frtollsites.add_plazas([], sites, (0., 0., 0.))
        xyz = np.array(mesh.p).reshape(-1, 3)
        self.assertTrue(np.isfinite(xyz).all())
        # Only equipment above truck clearance, no columns or booths on pavement.
        over = xyz[np.abs(xyz[:, 1]) < 10.]
        self.assertGreater(len(over), 50)
        self.assertGreater(over[:, 2].min(), 5.1)

    def test_seam_ownership_and_unavailable_supports(self):
        plans = frtollsites.free_flow_plans
        args = flat, self.roads, self.nodes
        west = plans(FRAME, (-30, -30, 0, 30), *args)
        east = plans(FRAME, (0, -30, 30, 30), *args)
        self.assertEqual(len(west + east), 1)
        barriers = signplacement.pavement([(8., np.array([[-5., -12.], [5., -12.]]))])
        self.assertFalse(plans(FRAME, BOX, *args, barriers=barriers))
        self.assertFalse(plans(FRAME, BOX, flat, self.roads, [(0, 70, *self.nodes[0][2:])]))
        self.assertFalse(plans(FRAME, BOX, flat, self.roads, [(0, 5, 'toll_gantry', {'access': 'private'}, 'a')]))

    def test_current_beuzeville_inventory_has_no_conventional_crossings(self):
        frame = geodesy.EnuFrame(49.33756, .36510)
        area = (-600., -400., 750., 400.)
        self.assertFalse(frtollsource.nodes(frame, area))
        records = frtollsource.gantries(frame, area)
        self.assertEqual(len(records), 6)
        self.assertEqual(len({r[3]['gantry'] for r in records}), 4)
        self.assertTrue(frtollsource.gantry_version())


if __name__ == '__main__':
    unittest.main()
