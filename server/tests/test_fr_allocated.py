"""Allocated two-way lanes. Inspect both policy and generated road geometry."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).parent)]
from test_france_roads import french_features, spec
from test_roads import flat, rules
import frallocated as allocated
import franceroads as fr
import geodesy
import railtags
import roads

FRAME = geodesy.EnuFrame(49.02127, 7.80967)
PLUS = {'lanes': '3', 'lanes:forward': '2', 'lanes:backward': '1'}
MINUS = {'lanes': '3', 'lanes:forward': '1', 'lanes:backward': '2'}
TWO = {'lanes': '2'}
LINE = np.array([[10., 100., 0.], [410., 100., 8.]])
ROAD = spec(9., 'primary', oneway=False, lanes=3)


def lines(marks, kind):
    return [(w, p) for look, w, p in marks if look.get('kind') == kind]


def tagged(axes, sections):
    f = french_features(axes, ['primary']*len(axes))
    f.attrs['osm_lanes'] = np.full(len(axes), 3.)
    parts = np.empty(len(axes), object)
    for j, rows in enumerate(sections):
        parts[j] = [(a, b, str(k+1), tags) for k, (a, b, tags) in enumerate(rows)]
    f.attrs[railtags.LANE_PARTS] = parts
    return f


def paint(f, i, line, **kwargs):
    tags = roads.lane_tags(f, i)
    ex = roads.extras(ROAD, line, FRAME.lon0, False, 'FR', tags)
    return roads.section_lines(ex, f, i, ROAD, line, FRAME, FRAME.lon0, False, 'FR', None, **kwargs)


class Allocated(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(fr, 'ON', True))

    def test_both_allocations_hands_and_reversed_way(self):
        for left in (True, False):
            for direction, tags in ((1, PLUS), (-1, MINUS)):
                p = fr.paint(ROAD, LINE, tags, left_hand=left)
                (w, axis), = lines(p, 'centre')
                self.assertAlmostEqual(w, .18)
                off = fr.paint_layout(ROAD)[0]/6 * direction * (-1 if left else 1)
                np.testing.assert_allclose(axis[:, 1], 100.+off)
                dashes = lines(p, 'lane')
                self.assertGreater(len(dashes), 25)
                self.assertAlmostEqual(dashes[0][0], .12)
                np.testing.assert_allclose(dashes[0][1][:, 1], 100.-off)
                self.assertAlmostEqual(fr.stations(dashes[0][1])[-1], 3.)
                self.assertAlmostEqual(dashes[1][1][0, 0]-dashes[0][1][0, 0], 13.)
        a = lines(fr.paint(ROAD, LINE, PLUS), 'centre')[0][1]
        b = lines(fr.paint(ROAD, LINE[::-1], MINUS), 'centre')[0][1]
        np.testing.assert_allclose(a, b[::-1])

    def test_explicit_restrictions_and_exceptions(self):
        for extra in ({'overtaking':'no'}, {'overtaking:backward':'no'}, {'divider':'solid_line'}):
            (w, line), = lines(fr.paint(ROAD, LINE, {**PLUS, **extra}), 'centre')
            self.assertAlmostEqual(w, .18)
            self.assertAlmostEqual(fr.stations(line)[-1], 400.)
        for extra in ({'overtaking':'yes'}, {'divider':'dashed_line'}):
            self.assertGreater(len(lines(fr.paint(ROAD, LINE, {**PLUS, **extra}), 'centre')), 10)
        p = fr.paint(ROAD, LINE, {**PLUS, 'change:lanes:forward':'no|yes'})
        self.assertGreater(fr.stations(lines(p, 'lane')[0][1])[-1], 399.)
        p = fr.paint(ROAD, LINE, {**PLUS, 'lane_markings':'no'})
        self.assertFalse(lines(p, 'centre') or lines(p, 'lane'))
        rows = [(0., .3, PLUS), (.3, .7, {**PLUS, 'lane_markings': 'no'}), (.7, 1., PLUS)]
        p = paint(tagged([LINE[:, :2]], [rows]), 0, LINE)
        self.assertEqual(len(lines(p, 'centre')), 2)
        for _, stripe in lines(p, 'lane') + lines(p, 'centre'):
            self.assertTrue(stripe[:, 0].max() <= 130.01 or stripe[:, 0].min() >= 289.99)

    def test_negative_controls(self):
        for sign in (1, -1):
            p = fr.paint(ROAD._replace(oneway=True, dir=sign), LINE, PLUS)
            self.assertFalse(lines(p, 'centre'))
            self.assertGreater(len(lines(p, 'lane')), 40)
        tags = {'lanes:both_ways':'1', 'lanes:forward':'1', 'lanes:backward':'1'}
        p = fr.paint(ROAD, LINE, tags)
        self.assertFalse(lines(p, 'lane'))
        self.assertEqual(len([1 for w, p in lines(p, 'centre') if fr.stations(p)[-1] > 399.]), 2)
        for tags, reason in (({'lanes':'3'}, 'unresolved'), ({**PLUS, 'lanes:backward':'2'}, 'conflict'),
                            ({**PLUS, 'oneway':'reversible'}, 'excluded')):
            self.assertEqual(allocated.profiles([(400., 3, tags)])[0][0], reason)
            p = fr.paint(ROAD, LINE, tags)
            self.assertFalse(lines(p, 'lane') or lines(p, 'centre'))
        turn = {**PLUS, 'turn:lanes:forward':'left|through'}
        self.assertEqual(allocated.profiles([(400., 3, turn)])[0][0], 'turn')
        self.assertGreater(len(lines(fr.paint(ROAD, LINE, turn), 'centre')), 10)
        self.assertGreater(len(lines(fr.paint(ROAD._replace(urban=True), LINE, PLUS), 'centre')), 10)
        for tags, expected in (({'placement:forward': 'right_of:2'}, ('unresolved', 0)),
                               ({'turn:lanes:backward': 'merge_to_right|through'}, ('direct', -1)),
                               ({**PLUS, 'change:lanes:forward': 'yes'}, ('conflict', 0))):
            self.assertEqual(allocated.profiles([(400., 3, tags)])[0][:2], expected)

    def test_missing_way_and_alternating_intervals(self):
        axes = [LINE[:, :2]]
        for last in (PLUS, MINUS):
            f = tagged(axes, [[(0., .4, PLUS), (.4, .6, {'lanes':'3'}), (.6, 1., last)]])
            paint_rows = paint(f, 0, LINE)
            centre = [p for w, p in lines(paint_rows, 'centre') if abs(w-.18) < 1e-8]
            self.assertEqual(len(centre), 3 if last is PLUS else 2)
        rows = [(100., 3, PLUS), (181., 3, {}), (100., 3, PLUS)]
        self.assertEqual(allocated.profiles(rows)[1][0], 'unresolved')
        f = tagged(axes, [[(0., .5, PLUS), (.5, 1., MINUS)]])
        a, b = [p for _, p in lines(paint(f, 0, LINE), 'centre')]
        self.assertGreater(a[0, 1], 100.)
        self.assertLess(b[-1, 1], 100.)
        np.testing.assert_allclose(a[-1], b[0])
        self.assertAlmostEqual(a[-1, 1], 100.)

    def test_connected_feature_with_reversed_last_way_and_fork_guard(self):
        axes = [[(0, 50), (200, 50)], [(200, 50), (300, 50)], [(550, 55), (300, 50)]]
        f = tagged(axes, [[(0., 1., t)] for t in (PLUS, {'lanes':'3'}, MINUS)])
        f.rules['connectors'] = rules([(0, 'X', 1., 1.), (1, 'X', 0., 0.), (1, 'Y', 1., 1.), (2, 'Y', 1., 1.)])
        p = np.array([[200., 50., 0.], [300., 50., 0.]])
        (w, line), = lines(paint(f, 1, p), 'centre')
        self.assertAlmostEqual(w, .18)
        self.assertGreater(line[0, 1], 50.)
        f.rules['connectors'] = rules([(0, 'X', 1., 1.), (1, 'X', 0., 0.), (1, 'Y', 1., 1.),
                                      (2, 'Y', 1., 1.), (0, 'Y', .5, .5)])
        self.assertFalse(lines(paint(f, 1, p), 'centre'))

    def test_taper_across_ground_and_deck(self):
        f = tagged([LINE[:, :2]], [[(0., .7, PLUS), (.7, 1., TWO)]])
        p = paint(f, 0, LINE)
        solid = next(line for w, line in lines(p, 'centre') if abs(w-.18) < 1e-8)
        self.assertAlmostEqual(solid[-1, 0], 290., delta=.02)
        self.assertAlmostEqual(solid[-1, 1], 100., delta=.01)
        self.assertTrue(lines(p, 'recall'))
        self.assertTrue(any(195. < p[0, 0] < 240. for _, p in lines(paint(f, 0, LINE), 'lane')))
        seams = []
        for start, end, deck in [(0., 244., False), (244., 266., True), (266., 400., False)]:
            parts = paint(f, 0, fr.segment(LINE, start, end), deck=deck)
            if deck:
                self.assertFalse(lines(parts, 'recall'))
            seams.append(next(line for w, line in lines(parts, 'centre') if abs(w-.18) < 1e-8))
        for a, b in zip(seams, seams[1:]):
            np.testing.assert_allclose(a[-1], b[0], atol=.001)

    def test_tile_order_and_clipped_world_lines(self):
        f = tagged([[(-200., 100.), (800., 100.)]], [[(0., 1., MINUS)]])
        def tile(i):
            chunks = roads.build_tile(FRAME, i, 0, [f], flat, country='FR')
            return [c for c in chunks if c['m'] == fr.PAINT_MATERIAL and c['w'] == .18 and len(c['n']) > 1
                    and abs(c['n'][0][1]-100.) < 2.]
        a, b = tile(0), tile(1)
        self.assertTrue(a and b)
        self.assertLess(a[0]['n'][0][1], 100.)
        self.assertGreaterEqual(a[-1]['n'][-1][0], b[0]['n'][0][0])
        self.assertEqual((b, a), (tile(1), tile(0)))

    def test_passing_section_sign_needs_survey_and_agreeing_approach(self):
        import frpanelmesh
        import signpanels

        def plans(tags, y=94., sense=0, road=ROAD, reverse=False):
            f = tagged([LINE[:, :2]], [[(0., 1., tags)]])
            lat, lon, _ = FRAME.enu_to_geodetic(95., y, 0.)
            row = (9876, round(lat*1.e7), round(lon*1.e7), 500, sense)
            context = [(f.ids[0], road, LINE[::-1] if reverse else LINE, FRAME.lon0)]
            with patch.object(allocated, '_sign_data', return_value=('test', [row])):
                return allocated.signs(FRAME, context, (0., 0., 256., 256.), cells=[f], way_ids={})

        for reverse in (False, True):
            event, = plans(PLUS, reverse=reverse)
            self.assertEqual((event.code, event.plate), ('C29B', ('M2', 500)))
            np.testing.assert_allclose(event.line, LINE)
            self.assertAlmostEqual(event.station, 85., delta=.01)
            self.assertTrue(signpanels.stations(event, 30.))
            self.assertEqual([reg[0] for reg in frpanelmesh.layout(event)[2]], ['C29B', 'M2'])
        self.assertFalse(plans(PLUS, y=106.))
        self.assertFalse(plans(PLUS, y=100.))
        self.assertTrue(plans(PLUS, y=100., sense=1))
        self.assertFalse(plans(PLUS, sense=-1))
        self.assertFalse(plans(PLUS, road=ROAD._replace(oneway=True)))
        self.assertFalse(plans({'lanes': '3'}))
        self.assertFalse(plans(TWO))
        event, = plans(MINUS, y=106.)
        np.testing.assert_allclose(event.line, LINE[::-1])


if __name__ == '__main__':
    unittest.main()
