import unittest
from unittest.mock import patch

import numpy as np

import frrailapproaches
import frsncfcrossings
import geodesy
import railways
import railxing
import roads
import signmesh
from test_roads import FRAME, features


def flat(xy):
    return np.zeros(len(xy))


class FrenchInventoryTest(unittest.TestCase):
    frame = geodesy.EnuFrame(46., 5.)
    spec = roads.Spec(6., 'paved', True, 'secondary')
    road = np.array([[120., -60.], [120., 250.]])
    rails = [('rail', np.array([[0., 100.], [250., 100.]]), 'standard_gauge')]
    box = (0., 0., 256., 256.)

    def plan(self, protection, *, point=(120., 100.), osm=None, strong_node=False, roads_=None, **kw):
        row = frsncfcrossings.Inventory(123, np.array(point), protection)
        records = []
        props = railxing.crossing_rows(
            self.box, self.rails, roads_ or [('road', self.spec, self.road)], flat,
            country='FR', nodes=lambda _: osm, french_out=records, sncf_points=(row,),
            sncf_nodes=(lambda _: {'railway': 'level_crossing'}) if strong_node else None, **kw)
        return props, records

    def test_verified_offset_sal4_shares_equipment_and_a7_warning(self):
        props, records = self.plan('sal4', point=(120., 115.3), strong_node=True)
        site, = records
        self.assertEqual((site.gate_count, site.inventory_id), (4, 123))
        self.assertEqual([r[0] for r in props], ['rrgate_fr']*2 + ['rrgate_exit_fr']*2)
        for entry, exit in zip(props[:2], props[2:]):
            self.assertEqual(entry[2], exit[2])
            self.assertAlmostEqual(entry[1]+exit[1], 240.)
            self.assertAlmostEqual((entry[4]-exit[4]) % 360, 180.)
        mesh = signmesh.Mesh()
        rows = frrailapproaches.add(self.frame, self.box, mesh, approaches=records,
                                   roads=[('road', self.spec, self.road, 5.)], ground=flat)
        self.assertEqual([(r['code'], r['legend']) for r in rows], [('A7', 'SIGNAL AUTOMATIQUE')]*2)
        raw, unverified = self.plan('sal4', point=(120., 115.3))
        self.assertEqual([r[0] for r in raw], ['rrcross_fr']*2)
        self.assertIsNone(unverified[0].inventory_id)
        _, far = self.plan('sal4', point=(120., 128.2), strong_node=True)
        self.assertIsNone(far[0].inventory_id)

    def test_documented_disused_road_keeps_the_passive_cross_without_automatic_claims(self):
        props, records = self.plan('sal2', worn={'rail': 1})
        self.assertEqual([r[0] for r in props], ['rrcross_fr'] * 2)
        site, = records
        self.assertTrue(site.disused_passive)
        self.assertFalse(site.gated or site.automatic or site.explicit_ungated)
        self.assertEqual(site.gate_count, 0)
        result = frrailapproaches.add(self.frame, self.box, signmesh.Mesh(), approaches=records,
                                     roads=[('road', self.spec, self.road, 5.)], ground=flat)
        self.assertEqual([(r['code'], r['legend'], r['inventory_id']) for r in result], [('A8', '', 123)]*2)
        self.assertEqual(self.plan('sal2', worn={'rail': 2}), ([], []))
        self.assertFalse(self.plan('sal2', worn={'rail': 1}, point=(140., 100.))[1])
        self.assertFalse(self.plan('sal2', worn={'rail': 1}, osm={'crossing:barrier': 'half'})[1])
        active, rows = self.plan('sal2')
        self.assertEqual([r[0] for r in active], ['rrgate_fr'] * 2)
        self.assertTrue(rows[0].automatic and rows[0].gated)

    def test_explicit_protection_and_unbarriered_warning(self):
        props, records = self.plan('sal4', osm={'crossing:barrier': 'half', 'crossing:light': 'no',
                                               'crossing:activation': 'manual'})
        self.assertEqual([r[0] for r in props], ['rrgate_manual_fr']*2)
        self.assertEqual((records[0].gate_count, records[0].automatic), (2, False))
        for protection, group, legend in (('flash', 'rrflash_fr', 'FEU CLIGNOTANT'), ('ungated', 'rrcross_fr', '')):
            with self.subTest(protection=protection):
                props, records = self.plan(protection)
                self.assertEqual([r[0] for r in props], [group]*2)
                self.assertTrue(records[0].explicit_ungated)
                mesh = signmesh.Mesh()
                rows = frrailapproaches.add(self.frame, self.box, mesh, approaches=records,
                                           roads=[('road', self.spec, self.road, 5.)], ground=flat)
                self.assertEqual([(r['code'], r['legend']) for r in rows], [('A8', legend)]*2)

    def test_two_parallel_roads_are_ambiguous_and_foreign_sites_are_excluded(self):
        second = self.road + [7., 0.]
        props, records = self.plan('sal2', point=(124., 100.), strong_node=True,
                                   roads_=[('road', self.spec, self.road), ('parallel', self.spec, second)])
        self.assertEqual([r[0] for r in props], ['rrcross_fr']*4)
        self.assertTrue(all(r.inventory_id is None for r in records))
        props, records = self.plan('sal2', country_at=lambda *_: 'CH')
        self.assertFalse(records)
        self.assertFalse(any(r[0].endswith('_fr') for r in props))

    def test_split_road_is_one_verified_site_across_tile_edges(self):
        south = np.array([[120., 20.], [120., 100.]])
        north = np.array([[120., 100.], [120., 199.]])
        parts = [('south', self.spec, south), ('north', self.spec, north)]
        props, records = self.plan('sal2', roads_=parts)
        self.assertEqual([r[0] for r in props], ['rrgate_fr']*2)
        self.assertEqual([r.inventory_id for r in records], [123, 123])
        props, records = self.plan('sal2', roads_=parts, owns=lambda *_: False)
        self.assertFalse(props)
        self.assertEqual([r.inventory_id for r in records], [123, 123])

    def test_inventory_cannot_create_crossing_on_grade_separation(self):
        lines = [[(0., 100.), (250., 100.)], [(120., 10.), (120., 230.)]]
        for i in (0, 1):
            for flag in ('is_bridge', 'is_tunnel'):
                with self.subTest(feature=i, flag=flag):
                    f = features(lines, ['standard_gauge', 'secondary'], subtypes=['rail', 'road'], flags=[(i, flag)])
                    site = frsncfcrossings.Inventory(123, np.array([120., 100.]), 'sal4')
                    with patch.object(frsncfcrossings, 'nearby', return_value=(site,)):
                        rows = railways.crossing_props(FRAME, 0, 0, [f], flat, country='FR')
                    self.assertFalse(rows)

    def test_local_catalogue_query_returns_known_nantua_protection(self):
        frame = geodesy.EnuFrame(46.14058, 5.63307)
        hits = frsncfcrossings.nearby(frame, (-1., -1., 1., 1.))
        self.assertTrue(any(row.ident == 30000027139 and row.protection == 'sal4' for row in hits))
