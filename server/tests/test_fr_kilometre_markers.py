"""Mapped French markers, references from the road authority and deck placement."""

import json
import unittest

import numpy as np

import frbridgedecor
import frkilometermarkers as markers
import frmotorwaymarkers as motorway
import geodesy
import roads
import signmesh
import signplacement
from tools import build_fr_kilometre_markers as builder
from test_fr_bridge_decor import bridge, parapet


FRAME = geodesy.EnuFrame(46.14, 5.63)
BOX = (-45., -45., 45., 45.)
EMPTY = signplacement.Context()


def anchor(x, y, route, km, node=0, heading=-1):
    lat, lon, _ = FRAME.enu_to_geodetic(x, y, 0.)
    return markers.Marker(round(lon*1e7), round(lat*1e7), route, km, node, heading)


def row(fid='main', cls='secondary', *, y=0., direction=0, z=0., link=False):
    spec = roads.Spec(8., 'paved', False, cls, bool(direction), dir=direction, link=link)
    return fid, spec, np.asarray([[-90., y, z], [90., y, z]]), 0.


def plan(data, network, box=BOX, *, bridge_roads=(), rails=EMPTY, obstacles=EMPTY, parapets=(), refs=None, legacy=()):
    pavement = signplacement.pavement([(spec.width/2, line) for _, spec, line, _ in network])
    return markers.plan(FRAME, box, data, network, bridge_roads, parapets, (), lambda *_: True, pavement,
                        obstacles, rails, refs=refs, legacy=legacy)


class FrenchKilometreMarkers(unittest.TestCase):
    def test_authoritative_station_remains_a_fallback_if_exact_sign_does_not_fit(self):
        mapped = anchor(-12., -6., 'D934', 17, node=10)
        reference = anchor(16., 0., 'D934', 17)
        own = row()
        variants = dict(refs={'main': {'D934'}})
        a, = plan([reference, mapped], [own], **variants)
        self.assertEqual(a.row.node, 10)
        self.assertLess(a.base[1], -4.)
        cliff = signplacement.Context(ground=lambda x, y: 4. if x < 0 else 0.)
        b, = plan([reference, mapped], [own], obstacles=cliff, **variants)
        self.assertFalse(b.row.node)
        self.assertGreater(b.base[0], 10.)

    def test_do_not_place_on_wrong_routes_ramps_or_ambiguous_lower_roads(self):
        mapped = anchor(0., 0., 'N12', 12, node=1)
        self.assertEqual(plan([mapped], [row('main', 'primary')], refs={'main': {'N15'}}), [])
        self.assertEqual(plan([mapped], [row('main', 'primary', link=True)]), [])
        candidates = [row('one', 'primary', y=-.8), row('two', 'primary', y=.3)]
        self.assertEqual(plan([mapped], candidates), [])
        selected, = plan([mapped], candidates, refs={'one': {'N12'}, 'two': {'N15'}})
        self.assertLess(selected.base[1], -4.)

    def test_source_direction_and_cross_tile_mapped_priority(self):
        datum = anchor(-6., -5.5, 'A40', 118, node=2, heading=90)
        legacy = tuple(anchor(12., 0., 'A40', 118)[:4])
        east, west = row('e', 'motorway', direction=1), row('w', 'motorway', y=-1., direction=-1)
        refs = {'e': {'A40'}, 'w': {'A40'}}
        self.assertEqual(plan([datum], [west], refs=refs), [])
        east_box, west_box = (0., -45., 45., 45.), (-45., -45., 0., 45.)
        neighbour, = plan([datum], [east], east_box, refs=refs, legacy=[legacy])
        self.assertFalse(neighbour.owned)
        self.assertEqual(markers.suppressed_legacy(FRAME, [legacy], [neighbour.row]), {legacy})
        self.assertEqual(markers.suppressed_legacy(FRAME, [legacy], []), set())
        own, = plan([datum], [east], west_box, refs=refs)
        self.assertTrue(own.owned)
        self.assertEqual(len(markers.draw(signmesh.Mesh(), [own, neighbour])), 1)

    def test_directional_marker_attaches_to_actual_deck_parapet(self):
        decks = frbridgedecor.highways([bridge('east', 0., 100., 1), bridge('west', 15., 109., -1)])
        barriers = [parapet(-5.45, 100., -1, 0), parapet(20.45, 109., 1, 1)]
        a = anchor(5., -6., 'A40', 118, node=2, heading=90)
        mount, = plan([a], [], bridge_roads=decks, parapets=barriers, refs={'east': {'A40'}, 'west': {'A40'}})
        self.assertEqual(mount.support, 'deck-parapet')
        self.assertAlmostEqual(mount.base[1], -5.38, places=2)
        self.assertGreater(mount.base[2], 101.)
        self.assertEqual(plan([a], [], bridge_roads=decks), [])

    def test_route_specific_materials_and_country_index(self):
        for route, rgb in (('D15', signmesh.YELLOW), ('A40', signmesh.RED), ('N12', signmesh.RED),
                           ('M6202BIS', signmesh.CYAN_ROUTE), ('C1', signmesh.WHITE)):
            site = anchor(0., 0., route, 9, node=3)
            part = row(cls='motorway' if route.startswith('A') else 'secondary')
            mesh = signmesh.Mesh()
            record, = markers.draw(mesh, plan([site], [part]))
            self.assertEqual(record['pr'], 9)
            self.assertIn(rgb, mesh.tm)
        with np.load(markers.DATA, allow_pickle=False) as packet:
            meta = json.loads(str(packet['metadata']))
            self.assertGreater(meta['counts']['IGN-D'], 100_000)
            self.assertGreater(meta['counts']['IGN-N'], 10_000)
            self.assertGreater(meta['counts']['IGN-M'], 1_000)
            self.assertGreater(meta['counts']['IGN-T'], 500)
            self.assertGreater(meta['counts']['OSM-A'], 1000)
        self.assertEqual(markers.nearby(geodesy.EnuFrame(46.14, 12.), BOX), [])

    def test_compiler_excludes_overlay_refs_and_fractional_values(self):
        milestones = {1: (5.6, 46.11, dict(ref='D0007b', distance='13.0 km')),
                      2: (5.6, 46.11, dict(ref='S10', distance='13')),
                      3: (5.6, 46.11, dict(ref='E15', distance='13')),
                      4: (5.6, 46.11, dict(ref='D7', distance='13.5'))}
        self.assertEqual([(r.route, r.km) for r in builder.mapped_rows(milestones)], [('D7B', 13)])
        self.assertTrue(motorway.ARDIERE_OSM_PR in map(tuple, motorway.nearby(
            geodesy.EnuFrame(motorway.ARDIERE_OSM_PR[1]*1e-7, motorway.ARDIERE_OSM_PR[0]*1e-7), BOX)))


if __name__ == '__main__':
    unittest.main()
