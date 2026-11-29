"""Mapped French toll footprints keep lanes open and own their approach signs."""

import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import euguardrails
import frtollsites
import geodesy
import mapgeom
import signplacement
import signroads


FRAME = geodesy.EnuFrame(50.66824, 2.25616)
BOX = (-256., -100., 256., 100.)


def flat(lat, lon):
    return np.zeros_like(lat)


def station(offset=7., paved_width=9.):
    road = signroads.Spec(paved_width, 'motorway', True, 1, True, 30., drive_width=8., lanes=2)
    pavement = signroads.Pavements([
        ('east', road, np.array([[-220., -offset, 0.], [0., -offset, 0.], [220., -offset, 0.]]), paved_width),
        ('west', road._replace(dir=-1), np.array([[-220., offset, 0.], [0., offset, 0.], [220., offset, 0.]]), paved_width),
    ])
    nodes = [(0., -offset, 'toll_booth', {'name': 'Aire-sur-la-Lys'}, 'east'),
             (0., offset, 'toll_booth', {'name': 'Aire-sur-la-Lys', 'payment:telepeage': 'yes'}, 'west')]
    roof = frtollsites.Roof(np.array([[-6., -14.], [6., -14.], [6., 14.], [-6., 14.]]), '230754604', 'mapped-roof')
    return pavement, nodes, [roof]


class TollSiteTest(unittest.TestCase):
    def test_compact_mapped_canopy_can_use_a_clear_outside_booth_island(self):
        roads, nodes, roofs = station(5., 9.8)
        (site,) = frtollsites.plans(FRAME, BOX, flat, roads, nodes, roofs)
        self.assertEqual(site.roof_id, 'mapped-roof')
        self.assertEqual(site.roof_way, '230754604')
        self.assertEqual(site.style, 'flat')
        self.assertEqual(len(site.lanes), 4)
        self.assertEqual(sum(ln.direction == 1 for ln in site.lanes), 2)
        self.assertEqual(sum('telepeage' in ln.options for ln in site.lanes), 2)
        self.assertEqual(sum(ln.options == ('arrow',) for ln in site.lanes), 2)
        self.assertTrue(any(p.booth and abs(p.x) > 9. for p in site.pads))
        safe = signplacement.pavement([(sp.width / 2., line) for _, sp, line, _ in roads])
        centre, travel = np.array(site.centre[:2]), np.array(site.travel)
        right = np.array([travel[1], -travel[0]])
        for foot in site.supports:
            self.assertTrue(safe.clear(centre + right * foot.x + travel * foot.y, .52))
        for pad in site.pads:
            for dy in (-pad.length / 2., 0., pad.length / 2.):
                self.assertTrue(safe.clear(centre + right * pad.x + travel * (pad.y + dy), pad.width / 2. + .15))

    def test_advance_span_uses_one_clear_owner_in_each_direction(self):
        roads, nodes, roofs = station()
        context = SimpleNamespace(pavements=lambda *_: roads)
        owned = [(-256., -100., 0., 100.), (0., -100., 256., 100.)]
        with (patch.object(frtollsites, '_source', return_value=(nodes, roofs)),
              patch.object(euguardrails, 'country_at', return_value='FR')):
            results = [frtollsites.tile_layout(None, FRAME, b, flat, context) for b in owned]
        sites = [site for got, _ in results for site in got]
        advances = [advance for _, got in results for advance in got]
        self.assertEqual(len(sites), 1)
        self.assertEqual({a.id for a in advances}, {'way:230754604:-1', 'way:230754604:1'})
        self.assertEqual(len(advances), 2)
        safe = signplacement.pavement([(sp.width / 2., line) for _, sp, line, _ in roads])
        for a in advances:
            self.assertAlmostEqual(abs(a.centre[0]), frtollsites.ADVANCE_STATIONS[0])
            self.assertLess(a.centre[0] * a.travel[0], 0.)
            self.assertEqual(a.name, 'PÉAGE')
            self.assertEqual(len(a.supports), 2)
            for f in a.supports:
                q = np.array(a.centre[:2]) + f.x * np.array([a.travel[1], -a.travel[0]])
                self.assertTrue(safe.clear(q, .52))

    def test_no_infrastructure_query_for_tiles_without_a_matching_road(self):
        md = SimpleNamespace(cell=lambda *_: None)
        road = mapgeom.build('roads', np.array(['street']), [(mapgeom.LINE, [[np.array([[2.25, 50.66], [2.26, 50.66]])]])])
        road.attrs['class'] = np.array(['residential'])
        context = SimpleNamespace(cell=lambda _: road)
        with (patch.object(frtollsites, '_references', return_value=[]),
              patch.object(frtollsites.drivefeat, 'infra_points') as infrastructure):
            self.assertEqual(frtollsites._source(md, FRAME, BOX, context), ([], []))
        infrastructure.assert_not_called()

    def test_toll_gantry_and_private_control_do_not_create_plazas(self):
        roads, nodes, roofs = station()
        x, y, _, _, ident = nodes[0]
        points = [(x, y, 'toll_gantry', {}, ident), (*nodes[1][:3], {'access': 'private'}, nodes[1][4])]
        self.assertEqual(frtollsites.plans(FRAME, BOX, flat, roads, points, roofs), [])


if __name__ == '__main__':
    unittest.main()
