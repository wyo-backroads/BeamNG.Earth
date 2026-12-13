"""Two-direction French motorway guidance without claiming an unverified lane."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import frdecisions
import frinterchange
import geodesy
import signroads

FRAME = geodesy.EnuFrame(49.3, .3)
BOX = (-800., -500., 300., 500.)


def flat(lat, lon):
    return np.zeros_like(lat)


def path(*coords):
    la, lo, _ = FRAME.enu_to_geodetic(*np.array(coords, float).T, 0.)
    return np.c_[lo, la].tolist()


def span(i, way):
    return dict(start=i, end=i+1, way=way, lanes=1, link=True, tunnel=False, bridge=False, kmh=70)


def ribbon(way, start, end, *, both=False, deck=False):
    line = np.array([[*start, 0.], [*end, 0.]])
    sp = signroads.Spec(8., 'motorway', not both, 0 if both else 1, True, lanes=None if both else 1,
                        way_ids=frozenset([way]), deck=deck)
    return f'osm:w{way}:a', sp, line, 8.


def connector(length=150.):
    return dict(id=22, way=40, kind='connector', straight=1, eligible=True, ref='',
                approach=path((-length, 0), (0, 0)), spans=[span(0, 40)], lane_confidence='unknown',
                branches=[dict(way=i, lanes=1, route='A13', names=[n], source='mapped')
                          for i, n in [(50, 'Caen'), (60, 'Rouen')]])


class DirectionBoards(unittest.TestCase):
    def place(self, row, roads, box=BOX, **kw):
        ctx = SimpleNamespace(pavements=lambda *args: signroads.Pavements(roads))
        with patch.object(frdecisions, 'query', return_value=[row]), patch(
                'euguardrails.country_at', return_value='FR'):
            return frdecisions.placements(FRAME, ctx, box, flat, **kw)

    def test_both_legs_on_one_directional_final_despite_single_incoming_lane(self):
        row = connector()
        roads = [ribbon(40, (-150., 0.), (0., 0.))]
        boards = self.place(row, roads)
        self.assertCountEqual(['D42', 'D31'], [s['interchange'] for s in boards])
        cue, = [s for s in boards if s['fr_stage'] == 'final']
        self.assertNotIn('panels', cue)
        self.assertEqual(cue['through'][1], ['ROUEN'])
        self.assertEqual(cue['branches'][0]['names'], ['CAEN'])
        self.assertEqual(cue['branches'][0]['side'], -1)
        self.assertGreaterEqual(cue['bottom']-cue['centre'][2], 6.)
        self.assertTrue(cue['fr_advance_arm'])
        with patch.object(frinterchange, '_direction_arrow', wraps=frinterchange._direction_arrow) as arrows:
            mesh = frinterchange.mesh([cue], (0., 0., 0.))
        self.assertEqual(arrows.call_count, 2)
        directions = [np.subtract(c.args[1][-1], c.args[1][0]) for c in arrows.call_args_list]
        self.assertEqual(sorted(int(np.sign(dx)) for dx, dz in directions), [-1, 0])
        self.assertTrue(all(dz > 0 for dx, dz in directions))
        self.assertTrue(np.isfinite(mesh[0]).all())
        self.assertFalse(self.place(row, roads, existing=boards))

    def test_two_feeders_and_one_short_neck_share_one_final_across_tiles(self):
        row = connector(14.)
        row['feeders'] = []
        roads = [ribbon(40, (-14., 0.), (0., 0.))]
        for way, y in ((70, 52.), (80, -52.)):
            row['feeders'].append(dict(approach=path((-185., y), (-14., 0.), (0., 0.)),
                                       spans=[dict(span(0, way), bidirectional=y > 0), span(1, 40)]))
            roads.append(ribbon(way, (-185., y), (-14., 0.), both=y > 0))
        signs = [s for box in ((-430., -180., -58., 180.), (-58., -180., 250., 180.))
                 for s in self.place(row, roads, box)]
        self.assertCountEqual([s['fr_way'] for s in signs], [40, 70, 80])
        self.assertEqual(sorted(s['fr_feeder'] for s in signs), [0, 1, 2])
        self.assertTrue(all(s['fr_station_m'] >= 98 for s in signs if s['fr_stage'] == 'advance'))
        final, = [s for s in signs if s['fr_stage'] == 'final']
        self.assertLessEqual(final['fr_station_m'], 10.)
        self.assertGreaterEqual(final['fr_station_m'], 8.)
        # Nearby road at identical XY cannot cover a feeder with the wrong source id.
        wrong = [*roads[:-1], ribbon(81, (-185., -52.), (-14., 0.))]
        self.assertCountEqual([s['fr_way'] for s in self.place(row, wrong)], [40, 70])

        # A very short neck does not hide an abrupt turn on its feeder.
        row['feeders'][0]['approach'] = path((-14., 180.), (-14., 0.), (0., 0.))
        self.assertFalse([s for s in self.place(row, roads) if s['fr_stage'] == 'final'])

    def test_unverified_twin_ref_no_turn_and_unsupported_locations_are_withheld(self):
        row = connector()
        roads = [ribbon(40, (-150., 0.), (0., 0.))]
        off = [ribbon(40, (0., 0.), (-150., 0.))]
        self.assertFalse(self.place(row, off))
        row['spans'][0]['tunnel'] = True
        self.assertFalse(self.place(row, roads))
        row['spans'][0]['tunnel'] = False
        row['spans'][0]['bridge'] = True
        self.assertFalse(self.place(row, roads))
        row['spans'][0]['bridge'] = False
        row['branches'][1]['names'] = ['Caen', 'Rouen', 'Paris']
        row['branches'][0]['names'] = ['Caen', 'Rouen']
        self.assertFalse(self.place(row, roads))
        for b in row['branches']:
            b['names'] = []
        self.assertFalse(self.place(row, roads))

    def test_parallel_ribbons_require_clear_ground_beyond_the_slip_lane(self):
        row = connector()
        roads = [ribbon(40, (-150., 0.), (0., 0.)),
                 ribbon(41, (-90., 7.), (0., 7.)),
                 ribbon(42, (-90., -5.6), (0., -5.6))]
        cue, = [s for s in self.place(row, roads) if s['fr_stage'] == 'final']
        arm = cue['fr_advance_arm']
        self.assertNotIn('left_post', arm)
        self.assertGreaterEqual(-cue['centre'][1]+arm['post'], 5.6+4.+.70)
        self.assertLessEqual(arm['post']-arm['left'], 14.)
        self.assertGreaterEqual(cue['bottom']-arm['base'], 6.)
        # A second parallel lane would force the post out of reach.
        roads.append(ribbon(43, (-90., -10.), (0., -10.)))
        self.assertFalse([s for s in self.place(row, roads) if s['fr_stage'] == 'final'])

    def test_live_lane_count_disagreement_never_creates_lane_claims(self):
        row = connector(210.)
        row['lane_confidence'] = 'balanced'
        row['spans'][0]['lanes'] = 2
        roads = [ribbon(40, (-210., 0.), (0., 0.))]
        signs = self.place(row, roads)
        self.assertCountEqual([s.get('interchange') for s in signs], ['D31', 'D42'])
        self.assertTrue(all(s['fr_lanes'] == 1 and 'panels' not in s for s in signs))
        # Prior coverage of just one stage should leave the other available.
        self.assertEqual(self.place(row, roads, existing=signs[:1]), signs[1:])

    def test_distinct_road_refs_suffice_without_inventing_city_names(self):
        row = connector()
        for i, b in enumerate(row['branches']):
            b.update(names=[], route=('A13', 'A29')[i], route_source='connected_route')
        signs = self.place(row, [ribbon(40, (-150., 0.), (0., 0.))])
        cue, = [s for s in signs if s['fr_stage'] == 'final']
        self.assertEqual(cue['through'], (['A29'], []))
        self.assertEqual(cue['branches'][0]['routes'], ['A13'])
        self.assertGreater(len(frinterchange.mesh([cue], (0., 0., 0.))[1]), 0)

    def test_unassigned_named_exit_can_get_a_final_without_duplicating_a_live_exit(self):
        row = dict(connector(350.), kind='exit', ref='A13')
        row['spans'][0].update(link=False, kmh=130, lanes=2)
        row['branches'][0].update(route='', names=['Village'])
        row['branches'][1].update(source='inferred', evidence='downstream', lanes=2)
        fid, spec, line, width = ribbon(40, (-350., 0.), (0., 0.))
        roads = [(fid, spec._replace(link=False, lanes=2), line, width)]
        signs = self.place(row, roads)
        cue, = [s for s in signs if s['fr_stage'] == 'final']
        self.assertEqual((cue['interchange'], cue['fr_station_m']), ('D31', 60))
        existing = dict(id=-50, kind='exit', label={}, width=2., height=1.5, bottom=3., travel=cue['travel'], centre=cue['centre'],
                        road_point=cue['road_point'], fr_pavement=fid)
        self.assertFalse(any(s['fr_stage'] == 'final' for s in self.place(row, roads, existing=[existing])))

    def test_distant_named_ramp_at_a_nearby_station_does_not_own_this_exit(self):
        row = connector(350.)
        roads = [ribbon(40, (-350., 0.), (0., 0.))]
        sign, = [s for s in self.place(row, roads) if s['fr_stage'] == 'advance']
        other = dict(id=-999, kind='advance', label={'names': ['Port']}, advance_m=1000.,
                     distance='1000 m', travel=sign['travel'], width=2., height=1.5, bottom=3.,
                     centre=np.array(sign['centre']) + [65., 0., 0.],
                     road_point=np.array(sign['road_point']) + [65., 0.])
        def advances():
            return [s for s in self.place(row, roads, existing=[other]) if s['fr_stage'] == 'advance']
        self.assertEqual(len(advances()), 1)
        other['id'] = -row['branches'][1]['way']
        self.assertFalse(advances())
