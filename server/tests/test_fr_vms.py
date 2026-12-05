"""Traffic-management roles produce directed, inactive motorway message signs."""

import unittest
from unittest.mock import patch

import frvms
import geodesy
from test_fr_tunnel_gantries import ApproachContext, approach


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
        self.assertEqual((row['route'], row['ways'], row['support'], row['message']), ('A 630', [123], 'roadside', []))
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
        self.assertEqual(row['message'], [])
        self.assertTrue(row['display'])
        self.assertFalse(seed['display'])
