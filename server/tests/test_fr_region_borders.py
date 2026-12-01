"""Regional welcome crossings use mapped seams and the directed generated road."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import frregionborders as borders
import furniture
import geodesy
import signroads


FRAME = geodesy.EnuFrame(46.17, 4.77)
BOX = (-70., -70., 70., 70.)


def boundary(x, reverse=False):
    return borders._lonlat(FRAME, [(x, -220.), (x, 220.)][::-1 if reverse else 1]).tolist()


def catalogue(*lines):
    return borders.Borders(dict(regions={'27': 'Bourgogne-Franche-Comté', '84': 'Auvergne-Rhône-Alpes'},
                                source={'url': 'map fixture'},
                                borders=[['27', '84', line] for line in lines or (boundary(0.),)]))


def ribbon(fid, xy, *, cls='secondary', oneway=False, direction=1, link=False):
    points = np.asarray(xy, float)
    return fid, signroads.Spec(8., cls, oneway, direction, link), np.c_[points, np.zeros(len(points))], 8.


def locating(row, field='point'):
    lon, lat = row[field]
    return np.asarray(FRAME.geodetic_to_enu(lat, lon, 0.)[:2])


def place(roads, box=BOX, *, source=None):
    with patch.object(borders, '_catalogue', return_value=source or catalogue()):
        return borders.records(FRAME, box, SimpleNamespace(pavements=lambda *a: roads))


class RegionalCrossingTest(unittest.TestCase):
    def test_local_ordinary_road_has_one_correct_plate_in_each_direction(self):
        rows = place([ribbon('anonymous road', [(-120., 0.), (120., 0.)])])
        self.assertEqual([s['region_codes'] for s in rows], [['27', '84'], ['84', '27']])
        self.assertEqual([s['name'] for s in rows], ['Auvergne-Rhône-Alpes', 'Bourgogne-Franche-Comté'])
        for s, direction in zip(rows, (1, -1)):
            self.assertEqual(s['road_fid'], 'anonymous road')
            self.assertEqual(s['travel'], [direction, 0.])
            np.testing.assert_allclose(locating(s), [direction*16., 0.], atol=1e-5)
            np.testing.assert_allclose(locating(s, 'feature_point'), [0., 0.], atol=1e-5)

    def test_direction_is_per_carriageway_and_respects_reverse_geometry(self):
        roads = [ribbon(f'osm:w{i}:native', [(-120., y), (120., y)], cls='motorway', oneway=True, direction=d)
                 for i, y, d in ((1, -12., 1), (2, 12., -1))]
        rows = place(roads)
        self.assertEqual([(r['road_fid'], r['region_codes']) for r in rows],
                         [('osm:w1:native', ['27', '84']), ('osm:w2:native', ['84', '27'])])
        self.assertEqual(len({s['id'] for s in rows}), 2)

    def test_fragment_exactly_on_seam_is_traced_and_keeps_same_identity_in_both_tiles(self):
        roads = [ribbon('west', [(-120., 0.), (0., 0.)]), ribbon('east', [(120., 0.), (0., 0.)])]
        both = place(roads)
        west = place(roads, (-50., -70., 0., 70.))
        east = place(roads, (0., -70., 50., 70.))
        self.assertEqual(both, west)
        self.assertEqual(both, east)
        self.assertEqual([(r['road_fid'], r['region_codes']) for r in both],
                         [('east', ['27', '84']), ('west', ['84', '27'])])

    def test_tangency_seam_hugging_and_private_paths_have_no_sign(self):
        roads = [ribbon('tangent', [(-120., -90.), (0., 0.), (-120., 90.)]),
                 ribbon('collinear', [(0., -120.), (0., 120.)]),
                 ribbon('service', [(-120., 30.), (120., 30.)], cls='service'),
                 ribbon('ramp', [(-120., -30.), (120., -30.)], link=True)]
        self.assertEqual(place(roads), [])

    def test_same_road_second_crossing_caps_positive_relocation(self):
        rows = place([ribbon('edge', [(-120., 0.), (120., 0.)])], source=catalogue(boundary(0.), boundary(40., True)))
        self.assertEqual(len(rows), 4)
        eastbound = [s for s in rows if s['travel'][0] > 0 and s['region_codes'] == ['27', '84']][0]
        self.assertAlmostEqual(eastbound['max_advance_m'], 19., delta=1e-5)

    def test_deck_crossing_is_attached_to_first_connected_ground_fragment(self):
        segments = []
        for fid, x0, x1, deck in (('west', -160., -70., False), ('deck', -70., 70., True),
                                   ('east', 70., 160., False)):
            xy = np.array([[x0, 0.], [x1, 0.]])
            segments.append(borders.Ribbon(fid, signroads.Spec(9., 'primary', False, 1), xy,
                                           furniture._arclen(xy), deck))
        with patch.object(borders, '_ribbons', return_value=segments):
            rows = place([])
        self.assertEqual([s['road_fid'] for s in rows], ['east', 'west'])
        for row, direction in zip(rows, (1, -1)):
            self.assertAlmostEqual(locating(row)[0], direction*82., delta=1e-5)

    def test_approach_owner_can_see_crossing_after_long_deck_and_relocation(self):
        segments = []
        for fid, x0, x1, deck in (('west', -280., -169., False), ('deck', -169., 169., True),
                                   ('east', 169., 360., False)):
            xy = np.array([[x0, 0.], [x1, 0.]])
            segments.append(borders.Ribbon(fid, signroads.Spec(9., 'primary', False, 1), xy,
                                           furniture._arclen(xy), deck))
        with patch.object(borders, '_ribbons', return_value=segments):
            rows = place([], (307., -70., 350., 70.))
        east = next(s for s in rows if s['road_fid'] == 'east')
        self.assertAlmostEqual(locating(east)[0], 181., delta=1e-5)

    def test_far_from_mapped_boundary_skips_road_provider(self):
        empty = SimpleNamespace(pavements=lambda *_: self.fail('No roads should be loaded'))
        with patch.object(borders, '_catalogue', return_value=catalogue()):
            self.assertEqual(borders.records(FRAME, (600., -50., 800., 50.), empty), [])
