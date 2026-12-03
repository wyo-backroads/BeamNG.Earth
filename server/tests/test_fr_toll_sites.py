"""Mapped French toll footprints keep lanes open and own their approach signs."""

import os
import sys
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import euguardrails
import franceroads
import frtollsites
import frtollsource
import frtolls
import geodesy
import mapgeom
import roads as roadmeshes
import signmesh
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
             (0., offset, 'toll_booth', {'name': 'Aire-sur-la-Lys', 'payment:telepeage': 'yes',
                                         'payment:telepeage:lanes': 'yes|no'}, 'west')]
    roof = frtollsites.Roof(np.array([[-6., -14.], [6., -14.], [6., 14.], [-6., 14.]]), '230754604', 'mapped-roof')
    return pavement, nodes, [roof]


def wide_station():
    paths, nodes, roofs = station(7., 13.1)
    return (signroads.Pavements([(fid, sp._replace(drive_width=12.8, drive_offset=.875 * sp.dir), line, width)
                                for fid, sp, line, width in paths]), nodes, roofs)


class TollSiteTest(unittest.TestCase):
    def test_compact_mapped_canopy_booths_abut_the_paved_shoulder_and_keep_lanes_open(self):
        roads, nodes, roofs = station(5., 9.8)
        (site,) = frtollsites.plans(FRAME, BOX, flat, roads, nodes, roofs)
        self.assertEqual(site.roof_id, 'mapped-roof')
        self.assertEqual(site.roof_way, '230754604')
        self.assertEqual(site.style, 'wave')
        self.assertEqual(len(site.lanes), 4)
        self.assertEqual(sum(ln.direction == 1 for ln in site.lanes), 2)
        self.assertEqual(sum('telepeage' in ln.options for ln in site.lanes), 1)
        self.assertEqual(sum(ln.options == ('arrow',) for ln in site.lanes), 3)
        self.assertEqual(len(site.pads), 2)
        paved = signplacement.pavement([(sp.width / 2., line) for _, sp, line, _ in roads])
        drive = signplacement.pavement([(sp.drive_width / 2., line) for _, sp, line, _ in roads])
        centre, travel = np.array(site.centre[:2]), np.array(site.travel)
        right = np.array([travel[1], -travel[0]])
        for foot in site.supports:
            self.assertTrue(paved.clear(centre + right * foot.x + travel * foot.y, .52))
        for pad in site.pads:
            self.assertTrue(pad.booth)
            for dy in (-pad.length / 2., 0., pad.length / 2.):
                at = centre + right * pad.x + travel * (pad.y + dy)
                self.assertTrue(drive.clear(at, pad.width / 2. + .09))
                self.assertFalse(paved.clear(at + right * pad.side * pad.width / 2.))

    def test_booth_access_is_rejected_when_mapped_barriers_separate_the_shoulder(self):
        roads, nodes, roofs = station(5., 9.8)
        roads, nodes = roads[:1], nodes[:1]
        barriers = signplacement.pavement([(0.08, np.array([[-55., y], [55., y]])) for y in (-9.4, -.61)])
        (safe_site,) = frtollsites.plans(FRAME, BOX, flat, roads, nodes, roofs)
        (blocked_site,) = frtollsites.plans(FRAME, BOX, flat, roads, nodes, roofs, barriers=barriers)
        self.assertTrue(safe_site.pads)
        self.assertEqual(blocked_site.pads, ())

    def test_single_lane_ramp_booth_uses_the_verge_without_narrowing_the_painted_lane(self):
        spec = signroads.Spec(8.3, 'motorway', True, 1, True, drive_width=8., lanes=1, paint_offset=0.)
        line = np.array([[-80., 0.], [0., 0.], [80., 0.]])
        roads = signroads.Pavements([('osm:w9:link', spec, line, spec.width)])
        nodes = [(0., 0., 'toll_booth', {'osm_toll_ways': [9]}, 'ramp')]
        site, = frtollsites.plans(FRAME, BOX, flat, roads, nodes)
        lane, = site.lanes
        pad, = site.pads
        self.assertEqual((lane.x, lane.width, lane.passage), (0., 8., None))
        self.assertGreater(abs(pad.x) - pad.width / 2., spec.width / 2.)
        self.assertLess(abs(pad.x) + pad.width / 2., site.width / 2.)
        self.assertTrue(all(abs(foot.x - pad.x) > pad.width / 2. + frtolls.SUPPORT_HALF_M
                            or abs(foot.y - pad.y) > pad.length / 2. + .36 for foot in site.supports))
        mesh, _ = frtollsites.add_plazas(None, [site], (0., 0., 0.))[0]
        self.assertIn(frtolls.TOLL_MATERIALS['glass'], {mesh.materials[i] for i in mesh.tm})

        barriers = signplacement.pavement([(0.06, np.array([[-30., y], [30., y]])) for y in (-4.21, 4.21)])
        blocked, = frtollsites.plans(FRAME, BOX, flat, roads, nodes, barriers=barriers)
        self.assertEqual(blocked.pads, ())

    def test_two_single_lane_ramps_can_serve_separate_booths_under_one_roof(self):
        pavement, nodes, roofs = station(8., 8.3)
        pavement = signroads.Pavements([(fid, spec._replace(lanes=1), line, width)
                                        for fid, spec, line, width in pavement])
        site, = frtollsites.plans(FRAME, BOX, flat, pavement, nodes, roofs)
        self.assertTrue(site.replaces_roof)
        self.assertEqual({(lane.direction, lane.width, lane.passage) for lane in site.lanes},
                         {(-1, 8., None), (1, 8., None)})
        self.assertEqual(len(site.pads), 2)
        self.assertEqual({pad.direction for pad in site.pads}, {-1, 1})
        for pad in site.pads:
            lane = next(lane for lane in site.lanes if lane.direction == pad.direction)
            self.assertGreater(pad.side * (lane.x - pad.x) - pad.width / 2., 4.)
            self.assertLess(pad.side * (lane.x - pad.x) - pad.width / 2., 4. + frtollsites.ACCESS_MAX_M)
        mesh, _ = frtollsites.add_plazas(None, [site], (0., 0., 0.))[0]
        self.assertIn(frtolls.TOLL_MATERIALS['glass'], {mesh.materials[i] for i in mesh.tm})

    def test_reviewed_open_canopy_does_not_remove_neighbouring_tunnels(self):
        line = np.array([[5.427, 45.562], [5.430, 45.562]])
        layer = mapgeom.build('roads', np.array(['merged', 'other']),
                              [(mapgeom.LINE, [[line]]), (mapgeom.LINE, [[line]])])
        layer.__dict__['_bnge_cell'] = ('14/8439/5857', 'roads', '{}')
        layer.attrs['src_record'] = np.array(['w558294849@5', 'w7970720@7'])
        layer.rules['src_ways'] = mapgeom.RuleTable(np.array([0, 0, 0, 0, 0]),
            np.array(['w258@1', 'w371653214@2', 'w7970720@6', 'w418@1', 'w21212@1']),
            np.array([0., .20, .30, .40, .88]), np.array([.20, .30, .40, .88, 1.]))
        layer.rules['flags'] = mapgeom.RuleTable(np.array([0, 0, 1]), np.array(['is_tunnel'] * 3),
                                               np.array([.20, .69, .30]), np.array([.40, .88, .73]))
        layer.rules['level'] = mapgeom.RuleTable(np.array([0, 0]), np.array([-1., 1.]),
                                               np.array([.20, .46]), np.array([.40, .49]))
        self.assertEqual(roadmeshes.tag_level_ranges(layer, 0), [(.46, .49, 'bridge'), (.69, .88, 'tunnel')])
        self.assertEqual(roadmeshes.tag_level_ranges(layer, 1), [(.30, .73, 'tunnel')])
        self.assertEqual(len(roadmeshes.quick_ground_parts(layer, 0)), 3)
        self.assertTrue(frtollsource.open_canopy_cell(layer.__dict__['_bnge_cell']))

    def test_exact_two_way_link_join_keeps_both_lanes_and_frontages_open(self):
        spec = signroads.Spec(8.3, 'motorway', False, 0, True)
        paths = signroads.Pavements([
            ('osm:w9:link', spec, np.array([[-100., 0.], [0., 0.]]), spec.width),
            ('osm:w10:reverse-digitization', spec, np.array([[100., 0.], [0., 0.]]), spec.width),
        ])
        nodes = [(0., 0., 'toll_booth', {'osm_toll_ways': [9, 10]}, 'ramp')]
        site, = frtollsites.plans(FRAME, BOX, flat, paths, nodes)
        self.assertEqual([(lane.direction, lane.width, lane.options) for lane in site.lanes],
                         [(-1, 4.15, ('arrow',)), (1, 4.15, ('arrow',))])
        self.assertEqual({pad.direction for pad in site.pads}, {-1, 1})
        self.assertTrue(all(lane.passage is None for lane in site.lanes))
        self.assertTrue(all(abs(pad.x) - pad.width / 2. > spec.width / 2. for pad in site.pads))

        unrelated, = frtollsites.plans(FRAME, BOX, flat, paths, [(0., 0., 'toll_booth', {'osm_toll_ways': [9]}, 'ramp')])
        self.assertEqual(unrelated.pads, ())
        self.assertEqual(sum(bool(lane.options) for lane in unrelated.lanes), 1)

    def test_mer_keeps_the_booths_on_its_historical_native_ribbon(self):
        spec = signroads.Spec(13.1, 'motorway', False, 0, True)
        line = np.array([[-100., .29], [100., .29]])
        paths = signroads.Pavements([('osm:w446900301:link', spec, line, spec.width)])
        tags = {'osm_toll_ways': [38115596, 684461675]}
        site, = frtollsites.plans(FRAME, BOX, flat, paths, [(0., 0., 'toll_booth', tags, '448438837')])
        self.assertEqual({pad.direction for pad in site.pads}, {-1, 1})
        unrelated, = frtollsites.plans(FRAME, BOX, flat, paths, [(0., 0., 'toll_booth', tags, 'other')])
        self.assertEqual(unrelated.pads, ())

    def test_lane_signs_follow_the_generated_lane_grid_and_crossing_skew(self):
        road = signroads.Spec(13., 'motorway', True, 1, True, 30., drive_width=11.6, lanes=2, drive_offset=.875)
        roads = signroads.Pavements([
            ('east', road, np.array([[-120., 2.], [0., 2.], [120., 2.]]), road.width),
            ('west', road._replace(dir=-1, drive_offset=-.875),
             np.array([[-120., 29.], [0., 18.], [120., 7.]]), road.width),
        ])
        nodes = [(0., 2., 'toll_booth', {'lanes': '3'}, 'east'),
                 (0., 18., 'toll_booth', {'payment:telepeage': 'yes'}, 'west')]
        roof = frtollsites.Roof(np.array([[-7., -7.], [7., -7.], [7., 27.], [-7., 27.]]), 'paired')
        (site,) = frtollsites.plans(FRAME, BOX, flat, roads, nodes, [roof])
        east = sorted((lane for lane in site.lanes if lane.direction == 1), key=lambda lane: lane.x)
        west = [lane for lane in site.lanes if lane.direction == -1]
        self.assertEqual(len(east), 2, 'source lanes stay aligned with the generated pair')
        self.assertEqual(len(west), 2)
        self.assertTrue(all(lane.options == ('arrow',) for lane in site.lanes))
        self.assertAlmostEqual(east[1].x - east[0].x, 5.8)
        self.assertAlmostEqual((east[0].x + east[1].x) / 2., site.centre[1] - 2. - .875)
        self.assertTrue(all(abs(lane.front_x - lane.x) > .5 for lane in west))

    def test_french_motorway_booth_sits_on_the_actual_painted_separator(self):
        line = np.array([[-220., 0., 0.], [0., 0., 0.], [220., 0., 0.]])
        roof = frtollsites.Roof(np.array([[-7., -11.], [7., -11.], [7., 11.], [-7., 11.]]), 'mapped')
        raw = roadmeshes.Spec(14., 'paved', False, 'motorway', oneway=True, dir=1, lanes=2, france=True)
        with patch.object(franceroads, 'ON', True):
            for direction in (1, -1):
                with self.subTest(direction=direction):
                    spec = raw._replace(dir=direction)
                    projected = signroads.spec(spec)
                    self.assertNotEqual(projected.drive_offset, 0.)
                    pavement = signroads.Pavements([('main', projected, line, spec.width)])
                    nodes = [(0., 0., 'toll_booth', {}, '100')]
                    site, = frtollsites.plans(FRAME, BOX, flat, pavement, nodes, [roof])
                    pad, = (part for part in site.pads if part.divider)
                    right = np.array([site.travel[1], -site.travel[0]])
                    local = np.array(site.centre[:2]) + pad.x * right
                    stripes = [points for look, _, points in franceroads.paint(spec, line)
                               if look['kind'] == 'lane']
                    self.assertTrue(stripes)
                    self.assertAlmostEqual(local[1], stripes[0][0, 1], places=5)
                    self.assertTrue(all(abs(pad.x - lane.x) >= (pad.width + pad.opening) / 2.
                                        for lane in site.lanes))
        with patch.object(franceroads, 'ON', False):
            projected = signroads.spec(raw)
            self.assertEqual(frtollsites._paint_offset(projected), projected.drive_offset)

    def test_full_width_motorway_keeps_three_lanes_and_uses_a_verified_roof_margin(self):
        spec = signroads.Spec(12.30, 'motorway', True, 1, kmh=130., drive_width=12., lanes=3,
                              drive_offset=1.5, paint_offset=0.)
        line = np.array([[-220., 0., 0.], [0., 0., 0.], [220., 0., 0.]])
        roads = signroads.Pavements([('main', spec, line, spec.width)])
        nodes = [(0., 0., 'toll_booth', {'name': 'Péage'}, '100')]
        ring = np.array([[-7., -11.], [7., -11.], [7., 11.], [-7., 11.]])
        roof = frtollsites.Roof(ring, 'mapped')
        duplicate = ('main', spec._replace(width=14., drive_width=13.7, lanes=2), line, 14.)
        neighbour = ('nearby', spec, line + (0., 40., 0.), spec.width)
        wide = signroads.Pavements([duplicate, neighbour])
        context = signroads.Context(lambda _key: None)
        barriers = signplacement.pavement([(.1, np.array([[-9., side*6.8], [9., side*6.8]]))
                                         for side in (-1, 1)])
        with (patch.object(context, 'pavements', side_effect=lambda *_, margin=None: roads if margin == 0. else wide),
              patch.object(frtollsites, '_source', return_value=(nodes, [roof])),
              patch.object(euguardrails, 'country_at', return_value='FR')):
            site, = frtollsites.tile_plans(None, FRAME, BOX, flat, context)
            combined = frtollsites._toll_pavements(context, FRAME, np.array([[FRAME.lon0, FRAME.lat0]]), False)
            self.assertEqual([(fid, sp.lanes) for fid, sp, *_ in combined], [('main', 3), ('nearby', 3)])
        pad, = site.pads
        self.assertEqual(len(site.lanes), 3)
        self.assertFalse(pad.divider)
        self.assertGreater(abs(pad.x)-pad.width/2., sum(l.width for l in site.lanes)/2.)
        self.assertTrue(all(lane.passage is None for lane in site.lanes))
        shape, _ = frtollsites.add_plazas(None, (site,), (0., 0., 0.))[0]
        self.assertIn(shape.materials.index(frtolls.TOLL_MATERIALS['glass']), shape.tm)

        blocked, = frtollsites.plans(FRAME, BOX, flat, roads, nodes, [roof], barriers=barriers)
        self.assertFalse(blocked.pads)
        short_roof = replace(roof, ring=ring * np.array([1., .56]))
        narrow, = frtollsites.plans(FRAME, BOX, flat, roads, nodes, [short_roof])
        self.assertFalse(narrow.pads)

    def test_shifted_paint_centres_dividers_and_preserves_the_outer_opening(self):
        spec = signroads.Spec(18., 'motorway', True, 1, kmh=70., drive_width=17.7, lanes=3,
                              drive_offset=1.5, paint_offset=0.)
        line = np.array([[-220., 0., 0.], [0., 0., 0.], [220., 0., 0.]])
        pavements = signroads.Pavements([('main', spec, line, spec.width)])
        pavements.paint_axes = {id(line): roadmeshes.offset_polyline(line, -1.35)}
        nodes = [(0., 0., 'toll_booth', {'name': 'Péage'}, '100')]
        roof = frtollsites.Roof(np.array([[-7., -14.], [7., -14.], [7., 14.], [-7., 14.]]), 'mapped')
        site, = frtollsites.plans(FRAME, BOX, flat, pavements, nodes, [roof])
        left, right = sorted((pad for pad in site.pads if pad.divider), key=lambda pad: pad.x)
        self.assertAlmostEqual(left.x, 1.35 - 2.95)
        self.assertAlmostEqual(right.x, 1.35 + 2.95)
        self.assertLess(right.width, left.width)
        self.assertGreaterEqual(spec.width / 2. - right.x - right.width / 2., right.opening)

    def test_wide_toll_lanes_under_a_mapped_roof_fit_divider_booths(self):
        roads, nodes, roofs = wide_station()
        (site,) = frtollsites.plans(FRAME, BOX, flat, roads, nodes, roofs)
        (other,) = frtollsites.plans(FRAME, BOX, flat, roads, nodes, [replace(roofs[0], way='unreviewed')])
        (uncovered,) = frtollsites.plans(FRAME, BOX, flat, roads, nodes)
        thin = replace(roofs[0], ring=roofs[0].ring * np.array([.2, 1.]))
        (clipped,) = frtollsites.plans(FRAME, BOX, flat, roads, nodes, [thin])
        inner = [pad for pad in site.pads if pad.divider]
        self.assertEqual(len(inner), 2)
        self.assertEqual(site.lanes, other.lanes)
        self.assertEqual(site.pads, other.pads)
        self.assertFalse(any(pad.divider for pad in (*uncovered.pads, *clipped.pads)))
        self.assertTrue(all(pad.booth and pad.side == pad.direction for pad in inner))
        for pad in inner:
            nearest = min(abs(pad.x - lane.x) for lane in site.lanes)
            self.assertGreaterEqual(nearest - pad.width / 2., frtolls.TOLL_OPENING_M / 2.)
        self.assertTrue(all(pad.x != foot.x for pad in inner for foot in site.supports))

    def test_divider_candidates_skip_barriers_and_unrelated_pavement(self):
        roads, nodes, roofs = wide_station()
        narrow = signroads.Spec(1.8, 'service', True, 1)
        nearby = signroads.Pavements([*roads, ('plaza service', narrow, np.array([[-6., -6.125], [6., -6.125]]), 1.8)])
        barriers = signplacement.pavement([(0.12, np.array([[-6., 6.125], [6., 6.125]]))])
        (clear,) = frtollsites.plans(FRAME, BOX, flat, roads, nodes, roofs)
        (partly_blocked,) = frtollsites.plans(FRAME, BOX, flat, nearby, nodes, roofs)
        (blocked,) = frtollsites.plans(FRAME, BOX, flat, nearby, nodes, roofs, barriers=barriers)
        self.assertEqual(sum(pad.divider for pad in clear.pads), 2)
        self.assertEqual(sum(pad.divider for pad in partly_blocked.pads), 1)
        self.assertFalse(any(pad.divider for pad in blocked.pads))

    def test_mainline_divider_booth_preserves_full_passages_on_paved_margins(self):
        paths, _, _ = station(0.)
        fid, road, line, _ = paths[0]
        nodes = [(0., 0., 'toll_booth', {'name': 'Mainline toll station'}, 'mainline')]
        roof = frtollsites.Roof(np.array([[-8., -15.], [8., -15.], [8., 15.], [-8., 15.]]),
                               'mainline-roof', 'mapped-roof')
        for paved_width, fits in ((22., True), (17.1, False)):
            spec = road._replace(width=paved_width, link=False, kmh=70., drive_width=16., lanes=4)
            pavements = signroads.Pavements([(fid, spec, line, paved_width)])
            site, = frtollsites.plans(FRAME, BOX, flat, pavements, nodes, [roof])
            crossing, = frtollsites._crossings(nodes, pavements, roofs=[roof], physical=True)
            pads = [pad for pad in site.pads if pad.divider]
            self.assertEqual(bool(pads), fits)
            if not fits:
                self.assertTrue(all(lane.passage is None for lane in site.lanes))
                self.assertIsNone(frtollsites._split_profile(site, crossing))
                continue
            self.assertEqual(frtollsites._split_profile(site, crossing),
                             frtolls.ApproachProfile('split', legend='Mainline toll station'))
            pad, = pads
            painted = sorted(lane.x for lane in site.lanes)
            self.assertAlmostEqual(pad.x, (painted[1] + painted[2]) / 2.)
            passages = sorted(lane.passage for lane in site.lanes)
            for x, width in passages:
                self.assertAlmostEqual(width, frtolls.TOLL_OPENING_M)
                self.assertGreaterEqual(abs(x-pad.x), (width+pad.width)/2.)
                self.assertLess(abs(x)+width/2., paved_width/2.)
            for (a, wa), (b, wb) in zip(passages, passages[1:]):
                self.assertGreaterEqual(b-a, (wa+wb)/2.-1e-9)
            mesh, _ = frtollsites.add_plazas(None, [site], (0., 0., 0.))[0]
            self.assertIn(mesh.materials.index(frtolls.TOLL_MATERIALS['glass']), mesh.tm)

    def test_payment_profiles_only_claim_verified_stopless_lanes_and_vehicle_access(self):
        road = signroads.Spec(14., 'motorway', True, 1, kmh=70., drive_width=12., lanes=3)
        line = np.array([[-1250., 0., 0.], [0., 0., 0.], [30., 0., 0.]])
        roads = signroads.Pavements([('osm:w123:road', road, line, road.width)])
        access = {'motorcar:lanes': 'yes|yes|yes', 'hgv:lanes': 'no|yes|yes'}
        known = {'payment:telepeage:lanes': 'only|no|no', 'toll:express:lanes': 'yes|no|no', **access}

        def profile(tags, gate='10000'):
            crossing, = frtollsites._crossings([(0., 0., 'toll_booth', tags, gate)], roads)
            return frtollsites._payment_advance_profile(crossing)

        self.assertEqual(profile(known), frtolls.ApproachProfile('stopless', side='left', vehicles=('car',)))
        self.assertEqual(profile({**known, 'lanes': '4'}, '26410440'), frtolls.ApproachProfile('stopless'))
        self.assertEqual(profile({**known, 'toll:express:lanes': '', 'maxspeed:lanes': '30|70|70'}),
                         frtolls.ApproachProfile('telepeage'))
        self.assertEqual(profile({'payment:telepeage': 'yes'}), frtolls.ApproachProfile('telepeage'))
        self.assertEqual(profile({'osm_toll_payment': {'123': known}}), profile(known))
        self.assertIsNone(profile({'osm_toll_payment': {'321': known}}))
        self.assertIsNone(profile({}))

        nodes = [(0., 0., 'toll_booth', known, '10000')]
        context = SimpleNamespace(pavements=lambda *_: roads)
        boxes = [(-790., -40., -600., 40.), (-600., -40., -410., 40.)]
        with (patch.object(frtollsites.frtollsource, 'nodes', return_value=nodes),
              patch.object(euguardrails, 'country_at', return_value='FR')):
            payment = [sign for box in boxes for sign in
                       frtollsites._countdown_layout(None, FRAME, box, flat, context, (), False, lambda _: False)[0]
                       if sign.profile]
        sign, = payment
        self.assertAlmostEqual(sign.centre[0], -600.)
        self.assertEqual(sign.distance_m, 600)
        self.assertEqual(sign.profile, profile(known))
        self.assertTrue(sign.roadside)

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

    def test_crowded_advance_moves_upstream_across_a_tile_seam(self):
        roads, nodes, roofs = station()
        context = SimpleNamespace(pavements=lambda *_: roads)
        guide = {'centre': (-111., -7., 0.), 'travel': (1., 0.), 'poles': (-6., 6.)}
        separate = {'centre': (101., 70., 0.), 'travel': (-1., 0.), 'poles': (-9., 9.)}
        tiles = [(-256., -100., -140., 100.), (-140., -100., 256., 100.)]
        with (patch.object(frtollsites, '_source', return_value=(nodes, roofs)),
              patch.object(euguardrails, 'country_at', return_value='FR')):
            advances = [frtollsites.tile_layout(None, FRAME, tile, flat, context,
                                               guide_gantries=lambda: [guide, separate])[1] for tile in tiles]
        first, second = advances
        self.assertEqual(len(first), 1)
        self.assertEqual(len(second), 1)
        moved, = first
        unchanged, = second
        self.assertAlmostEqual(moved.centre[0], -180.)
        self.assertAlmostEqual(unchanged.centre[0], 105.)
        self.assertGreaterEqual(guide['centre'][0] - moved.centre[0], frtollsites.ADVANCE_GAP_M)
        self.assertEqual({a.id for group in advances for a in group}, {'way:230754604:-1', 'way:230754604:1'})

    def test_advance_moves_its_pole_outside_offset_lanes_before_rendering(self):
        roads, nodes, roofs = wide_station()
        roads, nodes = roads[:1], nodes[:1]
        context = SimpleNamespace(pavements=lambda *_: roads)
        with (patch.object(frtollsites, '_source', return_value=(nodes, roofs)),
              patch.object(euguardrails, 'country_at', return_value='FR')):
            _, (advance,) = frtollsites.tile_layout(None, FRAME, BOX, flat, context)
        self.assertAlmostEqual(advance.supports[0].x, -(roads[0][1].width / 2. + 1.5))
        mesh = signmesh.Mesh()
        self.assertTrue(frtolls.draw_advance(mesh, advance.centre, advance.travel, advance.lanes,
                                           supports=advance.supports, width=advance.width, name=advance.name))

    def test_advance_stays_after_an_untolled_fork_and_drops_unverified_payment_hints(self):
        main = signroads.Spec(6., 'motorway', True, 1, kmh=90., drive_width=5., lanes=1)
        ramp = main._replace(link=True, kmh=50.)
        incoming = ('main', main, np.array([[-230., 0.], [-60., 0.]]), 6.)
        toll = ('toll ramp', ramp, np.array([[-60., 0.], [0., 0.], [160., 0.]]), 6.)
        bypass = ('free ramp', ramp, np.array([[-60., 0.], [-36., 22.], [120., 90.]]), 6.)
        nodes = [(0., 0., 'toll_booth', {'payment:telepeage': 'yes'}, 'gate')]
        with (patch.object(frtollsites, '_source', return_value=(nodes, [])),
              patch.object(euguardrails, 'country_at', return_value='FR')):
            for links in ((), (bypass,)):
                pavements = signroads.Pavements([incoming, toll, *links])
                context = SimpleNamespace(pavements=lambda *_: pavements)
                _, (sign,) = frtollsites.tile_layout(None, FRAME, BOX, flat, context)
                if links:
                    self.assertAlmostEqual(sign.centre[0], -48.)
                    self.assertTrue(any('telepeage' in lane.options for lane in sign.lanes))
                else:
                    self.assertAlmostEqual(sign.centre[0], -105.)
                    self.assertEqual(sign.lanes[0].options, ('arrow',))

    def test_countdown_measures_the_directed_road_and_has_one_owner_per_distance(self):
        spec = signroads.Spec(6., 'motorway', True, 1, kmh=90., drive_width=5., lanes=1)
        line = np.array([[-1000., -600.], [-200., 0.], [0., 0.], [100., 0.]])
        pavements = signroads.Pavements([('osm:w17:road', spec, line, spec.width)])
        context = SimpleNamespace(pavements=lambda *_: pavements)
        nodes = [(0., 0., 'toll_booth', {'osm_toll_ways': [17], 'payment:telepeage': 'yes'}, '117')]
        tiles = [(-1000., -620., -640., 100.), (-640., -620., -400., 100.),
                 (-400., -620., -220., 100.), (-220., -620., 100., 100.)]

        def indexed_nodes(_frame, box):
            return nodes if box[0] <= 0. <= box[2] and box[1] <= 0. <= box[3] else []

        with (patch.object(frtollsites, '_source', return_value=(nodes, [])),
              patch.object(frtollsites.frtollsource, 'nodes', side_effect=indexed_nodes),
              patch.object(euguardrails, 'country_at', return_value='FR')):
            by_tile = [frtollsites.tile_layout(None, FRAME, b, flat, context, include_sites=False)[1] for b in tiles]
        signs = [sign for tile in by_tile for sign in tile if not sign.profile]
        expected = {1000: (-840., -480.), 750: (-640., -330.), 500: (-440., -180.), 250: (-240., -30.)}
        self.assertEqual(len(signs), len(expected))
        self.assertEqual({sign.distance_m for sign in signs}, set(expected))
        for sign in signs:
            np.testing.assert_allclose(sign.centre[:2], expected[sign.distance_m], atol=1e-6)
            np.testing.assert_allclose(sign.travel, (.8, .6), atol=1e-6)
            self.assertEqual(sign.lanes[0].options, ('arrow',))
        payment, = (sign for tile in by_tile for sign in tile if sign.profile)
        self.assertEqual(payment.profile, frtolls.ApproachProfile('telepeage'))
        self.assertEqual(payment.distance_m, 600)

    def test_countdown_skips_unverified_distances_and_does_not_relabel_a_blocked_station(self):
        main = signroads.Spec(6., 'motorway', True, 1, kmh=90., drive_width=5., lanes=1)
        incoming = ('osm:w17:main', main, np.array([[-1300., 0.], [-650., 0.]]), 6.)
        toll = ('osm:w18:toll', main, np.array([[-650., 0.], [0., 0.], [160., 0.]]), 6.)
        bypass = ('osm:w19:bypass', main._replace(link=True), np.array([[-650., 0.], [-626., 22.]]), 6.)
        nodes = [(0., 0., 'toll_booth', {'osm_toll_ways': [18]}, '117')]
        context = SimpleNamespace(pavements=lambda *_: signroads.Pavements([incoming, toll, bypass]))
        bridge = {'deck': True, 'n': np.array([[-500., -20.], [-500., 20.]]), 'w': 5.}
        box = (-1200., -100., 100., 100.)
        with (patch.object(frtollsites, '_source', return_value=(nodes, [])),
              patch.object(frtollsites.frtollsource, 'nodes', return_value=nodes),
              patch.object(euguardrails, 'country_at', return_value='FR')):
            for decks, expected in [((), [(500, -500.), (250, -250.)]), ([bridge], [(250, -250.)])]:
                _, signs = frtollsites.tile_layout(None, FRAME, box, flat, context, decks, include_sites=False)
                self.assertEqual([(a.distance_m, a.centre[0]) for a in signs], expected)

    def test_short_notice_returns_if_the_nearest_countdown_cannot_be_mounted(self):
        spec = signroads.Spec(6., 'motorway', True, 1, kmh=70., drive_width=5., lanes=1)
        line = np.array([[-600., 0.], [0., 0.], [100., 0.]])
        pavements = signroads.Pavements([('osm:w17:road', spec, line, spec.width)])
        context = SimpleNamespace(pavements=lambda *_: pavements)
        nodes = [(0., 0., 'toll_booth', {'osm_toll_ways': [17]}, '117')]
        tiles = [(-560., -100., -140., 100.), (-140., -100., 100., 100.)]
        bridge = {'deck': True, 'n': np.array([[-250., -20.], [-250., 20.]]), 'w': 5.}
        with (patch.object(frtollsites, '_source', return_value=(nodes, [])),
              patch.object(frtollsites.frtollsource, 'nodes', return_value=nodes),
              patch.object(euguardrails, 'country_at', return_value='FR')):
            for decks, expected in [((), [(500, -500.), (250, -250.)]),
                                    ([bridge], [(500, -500.), (None, -105.)])]:
                signs = [sign for tile in tiles for sign in
                         frtollsites.tile_layout(None, FRAME, tile, flat, context, decks, include_sites=False)[1]]
                self.assertEqual([(sign.distance_m, sign.centre[0]) for sign in signs], expected)

    def test_reviewed_private_service_spur_is_not_an_alternative_to_the_toll(self):
        main = signroads.Spec(8., 'motorway', True, 1, kmh=90.)
        motorway = ('osm:w17:road', main, np.array([[-500., 0.], [-56., 0.], [0., 0.], [50., 0.]]), main.width)
        spur = np.array([[-56., 0.], [-56., 30.]])
        service = signroads.Spec(5., 'service', False, 0)
        nodes = [(0., 0., 'toll_booth', {'osm_toll_ways': [17]}, '117')]
        for way, length in [(111773606, 500.), (111773607, 56.)]:
            pavements = signroads.Pavements([motorway, (f'osm:w{way}:spur', service, spur, service.width)])
            crossing, = frtollsites._crossings(nodes, pavements)
            chain = list(frtollsites._upstream(crossing, frtollsites._approach_ends(pavements), 500.))
            self.assertEqual(chain[0][1][-1], length)

    def test_countdown_traces_across_a_bridge_but_does_not_plant_on_it(self):
        spec = signroads.Spec(6., 'motorway', True, 1, kmh=90., drive_width=5., lanes=1)
        incoming = ('osm:w17:main', spec, np.array([[-1300., 0.], [-800., 0.]]), 6.)
        bridge = ('bridge:osm:w18:deck', spec, np.array([[-800., 0.], [-700., 0.]]), 6.)
        toll = ('osm:w19:toll', spec, np.array([[-700., 0.], [0., 0.], [160., 0.]]), 6.)
        nodes = [(0., 0., 'toll_booth', {'osm_toll_ways': [19]}, '117')]
        context = SimpleNamespace(pavements=lambda *_: signroads.Pavements([incoming, toll]))
        with (patch.object(frtollsites, '_source', return_value=(nodes, [])),
              patch.object(frtollsites, '_approach_spans', return_value=[bridge]),
              patch.object(frtollsites.frtollsource, 'nodes', return_value=nodes),
              patch.object(euguardrails, 'country_at', return_value='FR')):
            _, signs = frtollsites.tile_layout(None, FRAME, (-1200., -100., 100., 100.), flat, context,
                                             include_sites=False)
        self.assertEqual([(a.distance_m, a.centre[0]) for a in signs], [(1000, -1000.), (500, -500.), (250, -250.)])

    def test_countdown_shares_upstream_boards_when_both_outlets_reach_the_same_plaza(self):
        spec = signroads.Spec(6., 'motorway', True, 1, kmh=90., drive_width=5., lanes=1)
        shared = ('osm:w17:main', spec, np.array([[-1400., 0.], [-650., 0.]]), 6.)
        main = ('osm:w18:main', spec, np.array([[-650., 0.], [0., 0.], [160., 0.]]), 6.)
        branch = ('osm:w19:branch', spec._replace(link=True),
                  np.array([[-650., 0.], [-580., 32.], [0., 32.], [160., 32.]]), 6.)
        name = 'Péage de Test'
        nodes = [(0., 0., 'toll_booth', {'osm_toll_ways': [18], 'name': name}, '117'),
                 (0., 32., 'toll_booth', {'osm_toll_ways': [19], 'name': name}, '118')]
        pavements = signroads.Pavements([shared, main, branch])
        context = SimpleNamespace(pavements=lambda *_: pavements)
        tiles = [(-1250., -100., -750., 100.), (-750., -100., 200., 100.)]
        with (patch.object(frtollsites, '_source', return_value=(nodes, [])),
              patch.object(frtollsites.frtollsource, 'nodes', return_value=nodes),
              patch.object(euguardrails, 'country_at', return_value='FR')):
            signs = [sign for tile in tiles for sign in
                     frtollsites.tile_layout(None, FRAME, tile, flat, context, include_sites=False)[1]]

        upstream = [sign for sign in signs if sign.centre[0] < -650.]
        self.assertEqual([(sign.distance_m, sign.centre[:2]) for sign in upstream],
                         [(1000, (-1000., 0.)), (750, (-750., 0.))])
        self.assertEqual({(sign.distance_m, sign.centre[1]) for sign in signs if sign.centre[0] >= -650.},
                         {(250, 0.), (500, 0.), (250, 32.), (500, 32.)})
        self.assertEqual(len(signs), 6)

    def test_short_ramp_only_needs_one_clear_shoulder_when_canopy_does_not_fit(self):
        ramp = signroads.Spec(6., 'motorway', True, 1, True, 50., drive_width=5., lanes=1)
        pavement = signroads.Pavements([('ramp', ramp, np.array([[-52., 0.], [0., 0.], [100., 0.]]), 6.)])
        context = SimpleNamespace(pavements=lambda *_: pavement)
        nodes = [(0., 0., 'toll_booth', {}, 'ramp')]
        barrier = signplacement.pavement([(3.35, np.array([[-70., 6.2], [0., 6.2]]))])
        with (patch.object(frtollsites, '_source', return_value=(nodes, [])),
              patch.object(frtollsites.frtollsource, 'nodes', return_value=nodes),
              patch.object(frtollsites, '_plan') as canopy,
              patch.object(frtollsites, '_mapped_barriers', return_value=barrier),
              patch.object(euguardrails, 'country_at', return_value='FR')):
            placements = [frtollsites.tile_layout(None, FRAME, tile, flat, context, include_sites=False)
                          for tile in ((-256., -100., 256., 0.), (-256., 0., 256., 100.))]
        canopy.assert_not_called()
        (sites, (sign,)), empty = placements
        self.assertEqual(sites, [])
        self.assertEqual(empty, ([], []))
        self.assertTrue(sign.roadside)
        self.assertIsNone(sign.distance_m)
        self.assertAlmostEqual(sign.centre[0], -48.)
        self.assertLess(sign.centre[1], -3.)
        self.assertEqual(sign.lanes, ())
        mesh = signmesh.Mesh()
        self.assertTrue(frtolls.draw_advance(mesh, sign.centre, sign.travel, sign.lanes, width=sign.width,
                                           supports=sign.supports, name=sign.name, roadside=sign.roadside))
        x, y, z = sign.centre
        guide = dict(centre=(x + 4., y, z), travel=sign.travel, width=2.)
        self.assertTrue(frtollsites._guide_conflict(sign, [guide]))
        self.assertFalse(frtollsites._guide_conflict(sign, [dict(guide, centre=(x + 12., y, z))]))

    def test_two_way_toll_boards_follow_both_verified_approaches(self):
        road = signroads.Spec(8., 'secondary', False, 0, kmh=50.)
        before = np.array([[-160., 0.], [-60., 0.], [0., 0.]])
        after = np.array([[0., 0.], [160., 0.]])
        branch = np.array([[-60., 0.], [-60., 35.]])
        pavements = signroads.Pavements([('osm:w41:west', road, before, road.width),
                                        ('osm:w42:east', road, after, road.width),
                                        ('osm:w43:bypass', road, branch, road.width)])
        context = SimpleNamespace(pavements=lambda *_: pavements)
        tiles = [(-260., -100., 0., 100.), (0., -100., 260., 100.)]
        nodes = [(0., 0., 'toll_booth', {'osm_toll_ways': [41, 42]}, '116')]
        with (patch.object(frtollsites, '_source', return_value=(nodes, [])),
              patch.object(euguardrails, 'country_at', return_value='FR')):
            signs = [sign for tile in tiles for sign in
                     frtollsites.tile_layout(None, FRAME, tile, flat, context, include_sites=False)[1]]
            nodes[0][3]['access'] = 'private'
            self.assertEqual(frtollsites.tile_layout(None, FRAME, BOX, flat, context, include_sites=False), ([], []))
            nodes[0][3].update(osm_toll_ways=[43], access='yes')
            self.assertEqual(frtollsites.tile_layout(None, FRAME, BOX, flat, context, include_sites=False), ([], []))

        self.assertEqual(len(signs), 2)
        west, east = signs
        self.assertAlmostEqual(west.centre[0], -48.)
        self.assertAlmostEqual(east.centre[0], 105.)
        self.assertLess(west.centre[1], -road.width / 2.)
        self.assertGreater(east.centre[1], road.width / 2.)
        self.assertEqual((west.travel, east.travel), ((1., 0.), (-1., 0.)))
        self.assertTrue(all(sign.roadside and sign.name == 'PÉAGE' and not sign.lanes for sign in signs))

    def test_toll_group_keeps_distinct_approaches_and_collapses_same_ribbon(self):
        ramp = signroads.Spec(6., 'motorway', True, 1, True, 50., drive_width=5., lanes=1)
        roads = signroads.Pavements([(str(y), ramp, np.array([[-230., y], [0., y], [120., y]]), 6.)
                                     for y in (-14., 14.)])
        nodes = [(x, y, 'toll_booth', {'name': 'Toll'}, ident)
                 for x, y, ident in ((0., -14., 'a'), (3., -14., 'b'), (0., 14., 'c'))]
        context = SimpleNamespace(pavements=lambda *_: roads)
        with (patch.object(frtollsites, '_source', return_value=(nodes, [])),
              patch.object(frtollsites, '_plan', return_value=None),
              patch.object(euguardrails, 'country_at', return_value='FR')):
            _, advances = frtollsites.tile_layout(None, FRAME, BOX, flat, context)
        self.assertEqual(len(advances), 2)
        self.assertEqual({sign.centre[1] for sign in advances}, {-14., 14.})
        self.assertEqual({sign.centre[0] for sign in advances}, {-105.})

    def test_no_infrastructure_query_for_tiles_without_a_matching_road(self):
        md = SimpleNamespace(cell=lambda *_: None)
        road = mapgeom.build('roads', np.array(['street']), [(mapgeom.LINE, [[np.array([[2.25, 50.66], [2.26, 50.66]])]])])
        road.attrs['class'] = np.array(['residential'])
        context = SimpleNamespace(cell=lambda _: road)
        with (patch.object(frtollsites, '_references', return_value=[]),
              patch.object(frtollsites.frtollsource, 'nodes', return_value=[]),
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
