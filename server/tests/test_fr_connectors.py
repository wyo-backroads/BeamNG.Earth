"""Live directed guidance between a local junction and a motorway."""
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

os.environ.setdefault("BNE_REGIONAL_DIR", str(Path(__file__).resolve().parent / "fixtures/regional"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import frconnectorlabels as connectors
import frlocaldirections
from test_fr_local_directions import road, FRAME, BOX, fr


class ConnectorsTest(unittest.TestCase):
    def setUp(self):
        self.rows = [
            road("in", [(0., 180.), (120., 180.)], direction=1),
            road("out", [(120., 180.), (240., 180.)], direction=1),
            road("ramp", [(120., 180.), (120., 100.)], "motorway", direction=1, link=True),
            road("main", [(120., 100.), (120., 0.)], "motorway", direction=1),
        ]
        self.tags = {"out": {"name": "Rue du Bois"}, "main": {"ref": "A 50"}}
        self.ways = {"in": 11, "out": 12, "ramp": 13, "main": 14}
        self.bans = {}
        self.catalogue = []

    def sites(self):
        graph = frlocaldirections.RoadGraph(self.rows, self.ways, (), self.tags)
        sites = {}
        with patch.object(connectors.frrestrictionevents, "_bundle", return_value=(self.bans,)), \
             patch.object(connectors, "_catalogue", return_value=self.catalogue):
            connectors.supplement(FRAME, graph, BOX, sites, {}, {}, fr, None)
        return list(sites.values())

    def test_connected_route_without_guessed_city(self):
        site, = self.sites()
        self.assertEqual({p['guide_turn']: p['names'] for _, p in site.outlets},
                         {'straight': ['Rue du Bois'], 'right': ['A 50']})

    def test_same_carriageway_required(self):
        branch = dict(way=17, route='A 50', names=['Ville'], provenance={'path': [14]})
        self.catalogue = [dict(eligible=True, kind='exit', straight=0, way=16, branches=[branch])]
        site, = self.sites()
        self.assertIn(['Ville'], [p['names'] for _, p in site.outlets])
        branch['provenance']['path'] = [15]
        site, = self.sites()
        self.assertNotIn(['Ville'], [p['names'] for _, p in site.outlets])

    def test_disconnected_mapped_nodes(self):
        self.tags['in'] = {'endpoints': [(None, (0., 180.)), ('a', (120., 180.))]}
        self.tags['ramp'] = {'endpoints': [('b', (120., 180.)), (None, (120., 100.))]}
        self.assertFalse(self.sites())

    def test_grade_separated(self):
        self.rows[2][2][:, 2] = 6.
        self.assertFalse(self.sites())

    def test_no_reverse_entry(self):
        self.rows[2] = road("ramp", [(120., 180.), (120., 100.)], "motorway", direction=-1, link=True)
        self.assertFalse(self.sites())

    def test_restriction_on_merged_tail(self):
        self.tags['in'] = {'endpoint_ways': (11, 99)}
        self.bans[99] = [(1., 2., 13, 33)]
        self.assertFalse(self.sites())

    def test_via_way_restriction_is_approach_specific(self):
        self.bans[11] = [(1., 2., 14, [13])]
        self.assertFalse(self.sites())
        self.bans[11] = [(1., 2., 14, [35])]
        self.assertEqual(len(self.sites()), 1)

    def test_stable_id_from_source_connector(self):
        self.tags['in'] = {'endpoints': [('initial', (0., 180.)), ('split', (120., 180.))]}
        first, = self.sites()
        self.rows[0][2][-1, 0] += .01
        second, = self.sites()
        self.assertEqual(first.plan['id'], second.plan['id'])
        self.assertIn('/split/', first.plan['id'])
