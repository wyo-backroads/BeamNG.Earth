"""Road tile coverage of French pedestrian entrance signs and bollards."""

import json
import unittest
from unittest.mock import Mock, patch

import numpy as np

import blockworker
import frpedestrianstreets as pedestrian
import geodesy
import mapgeom
import roads
import signmesh
import signplacement


FRAME = geodesy.EnuFrame(45.76, 4.83)
BOX = (-40., -40., 40., 40.)


def _street(points=((0., 0.), (0., 31.)), cls='pedestrian', tags=None, access=None, levels=(), ident='pedestrian'):
    xy = np.asarray(points)
    lat, lon, _ = FRAME.enu_to_geodetic(xy[:, 0], xy[:, 1], 0.)
    feats = mapgeom.build('roads', np.array([ident]), [(mapgeom.LINE, [[np.column_stack((lon, lat))]])])
    feats.attrs.update({'class': np.array([cls]), 'subtype': np.array(['road'])})
    if tags is not None:
        feats.attrs['tags'] = np.array([json.dumps(tags)])
    if access is not None:
        feats.attrs['pedestrian_access'] = np.array([pedestrian.overture_access_json(access)], np.uint8)
    if levels:
        feats.rules['level'] = mapgeom.rule_table(levels, 'float')
    return feats


def _approach(points=((-21., 0., 0.), (21., 0., 0.)), *, cls='residential', dir=0):
    spec = roads.Spec(6., 'paved', True, cls, oneway=bool(dir), dir=dir, kmh=30., lanes=2)
    return ('approach', spec, np.asarray(points), FRAME.lon0)


def _ground(xy):
    return np.ones(len(xy)) * 12.56


def _build(street=None, motor=None, box=BOX, **kwargs):
    cells = [_street()] if street is None else street
    return pedestrian.build(FRAME, box, cells, [_approach()] if motor is None else motor,
                            ground=_ground, country_at=lambda *_: 'FR', **kwargs)


class FrenchPedestrianStreetsTest(unittest.TestCase):
    def test_b54_b55_share_one_post_and_bollards_remain_at_a_true_entrance(self):
        rows, mesh, (record, exit_sign) = _build(street=[_street(tags={'motor_vehicle': 'no', 'bicycle': 'yes'})])
        self.assertEqual(record['code'], 'B54')
        self.assertEqual(exit_sign['code'], 'B55')
        self.assertEqual(record['pos'], exit_sign['pos'])
        self.assertEqual(record['access'], pedestrian.PEDESTRIAN)
        np.testing.assert_allclose(record['into'], (0., 1.), atol=.001)
        np.testing.assert_allclose(exit_sign['into'], (0., -1.), atol=.001)
        self.assertEqual(len(rows), 3)
        self.assertTrue(all(row[0] == pedestrian.BOLLARD and row[3] == 12.56 for row in rows))
        self.assertTrue(all(row[2] > 3.35 for row in rows))
        np.testing.assert_allclose(np.diff(sorted(row[1] for row in rows)), (1.45, 1.45), atol=.01)
        self.assertIn(signmesh.BLUE, mesh.tm)
        self.assertIn(signmesh.METAL, mesh.tm)

    def test_unavailable_or_partially_normalized_access_keeps_the_street_width_clear(self):
        denied = {'access_type': 'denied', 'when': {'mode': ['motor_vehicle']}}
        mixed_cache = _street()
        mixed_cache.attrs['pedestrian_access'] = np.array([np.nan])
        for street in (_street(), _street(access=[]), _street(access=[denied]), mixed_cache):
            rows, _, (record, _) = _build(street=[street])
            self.assertEqual(record['access'], pedestrian.ABSENT)
            self.assertEqual(len(rows), 2)
            self.assertTrue(all(abs(row[1]) - .075 > 1.75 for row in rows))

    def test_designated_motor_access_and_emergency_or_delivery_allowance(self):
        allowed = {'access_type': 'designated', 'when': {'mode': ['motor_vehicle']}}
        self.assertEqual(_build(street=[_street(access=[allowed])]), ([], None, []))
        self.assertEqual(_build(street=[_street(tags={'motor_vehicle': 'yes'})]), ([], None, []))
        deliveries = {'access_type': 'allowed', 'when': {'mode': ['car'], 'using': ['to_deliver']}}
        for source in (_street(access=[deliveries]), _street(tags={'emergency': 'yes'}),
                       _street(tags={'motor_vehicle': 'no', 'motor_vehicle:conditional': 'delivery @ (08:00-11:00)'})):
            rows, _, (record, _) = _build(street=[source])
            self.assertEqual(rows, [])
            self.assertEqual(record['access'], pedestrian.EXCEPTION)

    def test_through_road_sidewalk_and_nonjoining_street_stay_clear(self):
        rails = [(0, 1., (0., 1.))]
        for street in (_street(cls='footway'), _street(cls='living_street'), _street(levels=rails),
                       _street(points=((0., 4.), (0., 28.))), _street(points=((0., 0.), (0., 4.)))):
            self.assertEqual(_build(street=[street]), ([], None, []))
        self.assertEqual(_build(motor=[_approach(cls='motorway')]), ([], None, []))
        long_side_road = ('driveway', _approach()[1], np.array([[0., 0., 0.], [0., 30., 0.]]), FRAME.lon0)
        self.assertEqual(_build(motor=[_approach(), long_side_road]), ([], None, []))

    def test_one_way_leaving_mouth_gets_exit_board_only(self):
        road = _approach(points=((0., 0., 0.), (0., -22., 0.)), dir=1)
        rows, _, (record,) = _build(motor=[road])
        self.assertEqual(rows, [])
        self.assertEqual(record['code'], 'B55')
        np.testing.assert_allclose(record['into'], (0., -1.), atol=.001)

    def test_a_pedestrian_to_pedestrian_way_split_is_not_a_zone_exit(self):
        for length in (8., 29.):
            continuation = _street(points=((0., 0.), (0., -length)), ident='continuation')
            self.assertEqual(_build(street=[_street(), continuation]), ([], None, []))

    def test_both_mapped_ends_and_single_tile_ownership(self):
        features = _street(points=((.01, 0.), (.01, 31.)))
        opposite = _approach(points=((-21., 31., 0.), (21., 31., 0.)))
        roads = [_approach(), opposite]
        rows, _, records = _build(street=[features, features], motor=roads)
        self.assertEqual(len(rows), 4)
        self.assertEqual([r['code'] for r in records], ['B54', 'B55', 'B54', 'B55'])
        np.testing.assert_allclose([r['into'] for r in records], [(0, 1), (0, -1), (0, -1), (0, 1)], atol=.001)
        self.assertEqual(_build(street=[features, features], motor=roads, box=(-40., -40., 0., 40.)), ([], None, []))
        east_rows, _, east_records = _build(street=[features, features], motor=roads, box=(0., -40., 40., 40.))
        self.assertEqual((rows, records), (east_rows, east_records))

    def test_existing_props_and_signs_get_priority(self):
        mapped = lambda: [(0., 4., 'bollard', {}, 'n123')]
        rows, _, records = _build(barriers=mapped)
        self.assertEqual((len(rows), len(records)), (0, 2))
        existing = {'codes': ['B54'], 'pos': [2.3, 5., 12.56], 'into': [0., 1.]}
        rows, mesh, records = _build(records=[existing])
        self.assertEqual(len(rows), 2)
        self.assertEqual([r['code'] for r in records], ['B55'])
        self.assertLess(records[0]['pos'][0], 0.)
        exit_sign = {'codes': ['B55'], 'pos': [-2.3, 5., 12.56], 'into': [0., -1.]}
        rows, mesh, records = _build(records=[existing, exit_sign])
        self.assertEqual(len(rows), 2)
        self.assertIsNone(mesh)
        self.assertEqual(records, [])
        obstacle = signplacement.Context([((1., 3.), (8., 3.), (8., 13.), (1., 13.))])
        rows, _, (record, _) = _build(obstacles=obstacle)
        self.assertLess(record['pos'][0], 0.)
        self.assertEqual(rows, [])

    def test_road_worker_attaches_art_and_props_in_the_normal_bundle(self):
        source = Mock()
        source.cell.return_value.layers = {'infrastructure': None}
        props, signs = [], [(signmesh.Mesh(), [])]
        with patch('countrybounds.bundled', return_value=Mock(at=Mock(return_value='FR'))):
            blockworker._add_pedestrian_entries(FRAME, BOX, [_street()], [_approach()], md=source, keys=('near',),
                                               ground=_ground, obstacles=None, paved=lambda: (), guardrails=(),
                                               props=props, signs=signs)
        self.assertEqual(len(props), 2)
        self.assertEqual([r['code'] for r in signs[0][1]], ['B54', 'B55'])
        self.assertTrue(signs[0][0].t)
        source.cell.assert_called_once()


if __name__ == '__main__':
    unittest.main()
