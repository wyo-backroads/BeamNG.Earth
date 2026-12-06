"""Traffic-management roles produce directed motorway message signs."""

import unittest
from unittest.mock import patch

import numpy as np

import frroaddecor
import frvms
import geodesy
from test_fr_tunnel_gantries import ApproachContext, approach
from test_roads import features, rules


FRAME = geodesy.EnuFrame(44.78, -.562)
BOX = (399., -128., 655., 128.)


def lonlat(x, y):
    lat, lon, _ = FRAME.enu_to_geodetic(x, y, 0.)
    return float(lon), float(lat)


def interchange(incoming='A 630', branch='A 62', origin=(900., 0.)):
    lon, lat = lonlat(*origin)
    x, y = origin
    extra = dict(approach=[lonlat(x-1150., y), (lon, lat)], label={'routes': [branch]}, main_ids=[123],
                 ramp_id=85, main_tags={'ref': incoming, 'highway': 'motorway'},
                 ramp_tags={'highway': 'motorway_link', 'destination:ref': branch})
    return dict(id=-85, lon=lon, lat=lat, exit=extra)


class MotorwayVmsTests(unittest.TestCase):
    def setUp(self):
        self.context = ApproachContext([approach(123, [(-250., 0.), (1000., 0.)])])

    def test_roadside_sign_is_upstream_on_verified_ground_carriageway(self):
        obj = interchange()
        row, = frvms.rows(FRAME, self.context, BOX, objects=[obj])
        same, = frvms.rows(FRAME, self.context, (143., -128., 399., 128.), objects=[obj])
        self.assertEqual(row, same)
        self.assertEqual((row['route'], row['ways'], row['support']), ('A 630', [123], 'roadside'))
        self.assertIn(frroaddecor._message(row), frroaddecor.SAFETY_MESSAGES)
        lat, lon = reversed(row['point'])
        x, y, _ = FRAME.geodetic_to_enu(lat, lon, 0.)
        self.assertAlmostEqual(x, 420., places=2)
        self.assertAlmostEqual(y, 0., places=2)
        self.assertGreater(row['travel'][0], .99)
        self.assertTrue(row['display'] and row['inferred'])

    def test_documented_role_and_current_carriageway_are_required(self):
        for obj in (interchange(incoming='A 7'), interchange(branch='D 36'), interchange(origin=(900., 29000.))):
            self.assertEqual(frvms.rows(FRAME, self.context, BOX, objects=[obj]), [])
        obj = interchange(incoming='A 62', branch='A 630')
        self.assertEqual(len(frvms.rows(FRAME, self.context, BOX, objects=[obj])), 1)
        for pavement in (approach(123, [(-250., 0.), (1000., 0.)], reverse=True),
                         approach(123, [(-250., 0.), (1000., 0.)], lanes=1),
                         approach(124, [(-250., 0.), (1000., 0.)])):
            self.context.approaches = [pavement]
            self.assertEqual(frvms.rows(FRAME, self.context, BOX, objects=[obj]), [])

    def test_cached_station_is_checked_and_yields_to_the_live_junction(self):
        with patch.object(frvms, 'BORDEAUX_STATIONS', ((85, 'A630', lonlat(395., 0.), (1., 0.), (123,)),)):
            cached, = frvms.rows(FRAME, self.context, BOX)
            live, = frvms.rows(FRAME, self.context, BOX, objects=[interchange()])
            self.assertEqual(cached['id'], live['id'])
            self.assertLess(cached['point'][0], live['point'][0])
            self.context.approaches = []
            self.assertEqual(frvms.rows(FRAME, self.context, BOX), [])

    def test_tunnel_display_retains_the_shared_gantry_identity_and_lane_controls(self):
        seed = dict(id=-100, point=lonlat(420., 0.), travel=[1., 0.], way=123, ways=[123],
                    support='auto', display=False, inferred=True, lane_control=2)
        row, = frvms.rows(FRAME, self.context, BOX, tunnel_rows=[seed])
        self.assertEqual(row['id'], seed['id'])
        self.assertEqual(row['support'], 'auto')
        self.assertEqual(row['lane_control'], 2)
        self.assertEqual(row['kind'], 'vms')
        self.assertIn(frroaddecor._message(row), frroaddecor.TUNNEL_MESSAGES)
        self.assertTrue(row['display'])
        self.assertFalse(seed['display'])
        explicit = ('ALLUMEZ VOS FEUX',)
        signed, = frvms.rows(FRAME, self.context, BOX, tunnel_rows=[dict(seed, message=explicit)])
        self.assertEqual(frroaddecor._message(signed), explicit)


class SceneryVmsTests(unittest.TestCase):
    box = (-15100., -100., 15100., 100.)

    def roads(self, cls='motorway', flags=()):
        lines = [[(x, y) for x in range(-15000, 15001, 1000)] for y in (0., 18.)]
        feats = features(lines, [cls]*2, flags=flags)
        feats.lonlat[:] = np.asarray([lonlat(*xy) for line in lines for xy in line])
        feats.attrs['src_record'] = np.array(['w101@1', 'w102@1'])
        ribbons = [approach(101, lines[0], cls=cls), approach(102, lines[1], cls=cls, reverse=True)]
        return feats, ApproachContext(ribbons)

    def test_motorway_spacing_staggers_directions_and_varies_scenery(self):
        feats, context = self.roads()
        rows = frvms.rows(FRAME, context, self.box, road_features=feats)
        for way, direction in ((101, 1.), (102, -1.)):
            route = [r for r in rows if r['way'] == way]
            self.assertTrue(10 <= len(route) <= 13)
            self.assertTrue(all(r['travel'][0]*direction > .99 for r in route))
            xs = sorted(FRAME.geodetic_to_enu(r['point'][1], r['point'][0], 0.)[0] for r in route)
            self.assertTrue(all(2350. < gap < 2700. for gap in np.diff(xs)))
        self.assertEqual({r['support'] for r in rows}, {'auto', 'roadside'})
        lit = [frroaddecor._message(r) for r in rows]
        self.assertGreater(len(set(lit)), 1)
        self.assertLessEqual(set(lit), set(frroaddecor.SAFETY_MESSAGES))
        self.assertTrue(all('lane_speeds' not in r for r in rows))

    def test_stations_are_stable_across_tiles_and_prefer_mapped_or_tunnel_rows(self):
        feats, context = self.roads()
        road = frvms.rows(FRAME, context, self.box, road_features=feats)[0]
        lon, lat = road['point']
        x, y, _ = FRAME.geodetic_to_enu(lat, lon, 0.)
        for box in ((x-130., y-100., x, y+100.), (x, y-100., x+130., y+100.)):
            self.assertIn(road, frvms.rows(FRAME, context, box, road_features=feats))
        tunnel = dict(road, id=-100, inference_priority=0, lane_control=2)
        mapped = dict(tunnel, id=100, inferred=False)
        self.assertEqual(list(frroaddecor._preferred_rows(FRAME, [road, tunnel])), [tunnel])
        self.assertEqual(list(frroaddecor._preferred_rows(FRAME, [road, tunnel, mapped])), [mapped])

    def test_no_single_carriageway_trunk_local_street_tunnel_or_ramp(self):
        trunk, context = self.roads('trunk')
        self.assertGreater(len(frvms.rows(FRAME, context, self.box, road_features=trunk)), 10)
        context.approaches = context.approaches[:1]
        self.assertEqual(frvms.rows(FRAME, context, self.box, road_features=trunk), [])
        local, context = self.roads('primary')
        self.assertEqual(frvms.rows(FRAME, context, self.box, road_features=local), [])
        tunnel, context = self.roads(flags=((0, 'is_tunnel'), (1, 'is_tunnel')))
        self.assertEqual(frvms.rows(FRAME, context, self.box, road_features=tunnel), [])
        motorway, context = self.roads()
        context.approaches = [(fid, spec._replace(lanes=1), line, width) for fid, spec, line, width in context.approaches]
        self.assertEqual(frvms.rows(FRAME, context, self.box, road_features=motorway), [])
        ramps, context = self.roads()
        ramps.rules['subclass'] = rules([(0, 'link'), (1, 'link')])
        self.assertEqual(frvms.rows(FRAME, context, self.box, road_features=ramps), [])
