"""Paired French speed and no-overtaking faces use mapped directed restrictions."""
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, mock

import numpy as np

import cdae
import euguardrails
import frovertaking
import frregulatory
import frspeedmedian
import geodesy
import mapgeom
import railtags
import signmesh
import signroads
import signstream


FRAME = geodesy.EnuFrame(44.10, 4.87)
BOX = (-10., -40., 240., 40.)


def flat(lat, _):
    return np.zeros_like(lat)


def features(intervals, forward=None, backward=None, direction=0, speed=80):
    xy = [(np.array(x), np.zeros(len(x))) for x in intervals]
    paths = [np.column_stack(FRAME.enu_to_geodetic(east, north, 0.)[:2])[:, ::-1] for east, north in xy]
    ids = np.array([str(i) for i in range(len(paths))])
    out = mapgeom.build('roads', ids, [(mapgeom.LINE, [[line]]) for line in paths])
    out.attrs.update({'class': np.full(len(ids), 'primary'), 'subtype': np.full(len(ids), 'road'),
                      'src_record': np.array([f'w{101+i}@1' for i in range(len(ids))])})
    if forward is not None:
        out.attrs['osm_overtaking_forward'] = np.array(forward)
    if backward is not None:
        out.attrs['osm_overtaking_backward'] = np.array(backward)
    if direction:
        out.rules['oneway'] = mapgeom.rule_table([(i, float(direction), None) for i in range(len(ids))], 'float')
    if speed:
        out.rules['max_speed_kmh'] = mapgeom.rule_table([(i, float(speed), None) for i in range(len(ids))], 'float')
    return out


def native(x, direction, speed=80):
    return [x, -6.8*direction, direction, 0., speed, 1., x, 0., 0., 0., 50., 5.]


class FrenchOvertakingTest(TestCase):
    def setUp(self):
        country = mock.patch.object(euguardrails, 'country_at', return_value='FR')
        country.start()
        self.addCleanup(country.stop)

    def plan(self, feats, signs=(), box=BOX, decks=()):
        context = signroads.Context(lambda _: feats)
        rows = np.asarray(signs, float).reshape(-1, 12)
        return frovertaking.placements(FRAME, box, context, flat, decks, feats, rows)

    def test_directional_override_replaces_only_owned_native_b14_in_banned_direction(self):
        feats = features([[-100., 290.]], backward=['yes'])
        feats.attrs['osm_overtaking'] = np.array(['no'])
        rows = np.asarray([native(60., 1), native(60., -1), native(120., 1, 90)])
        plans, gone = self.plan(feats, rows)
        (one,) = plans
        self.assertEqual(gone, {0})
        self.assertEqual(one['kmh'], 80)
        self.assertGreater(one['travel'][0], .99)
        self.assertLess(one['centre'][1], 0.)

        context = signroads.Context(lambda _: feats)
        keep, mesh, (paired,) = frovertaking.combine(FRAME, BOX, context, flat, (), feats, rows)
        np.testing.assert_equal(keep, rows[1:])
        self.assertEqual(paired['kind'], 'overtaking')
        self.assertEqual(paired['road_id'], 'osm:w101:0')
        self.assertTrue(np.isfinite(mesh[0]).all())
        colours = {mesh[3][i] for i in set(mesh[4])}
        self.assertTrue({'bne_sign_metal', 'bne_fr_sign_ink_red', 'bne_fr_sign_ink_black'} <= colours)
        with TemporaryDirectory() as tmp:
            self.assertEqual(signstream.write_tile(tmp, '/test', 1, 0, 0, (None, None, None, mesh))[1], 1)
            self.assertTrue(cdae.read(f'{tmp}/speeds_1_0_0.cdae')['meshes'])

    def test_onset_on_a_merged_feature_uses_its_exact_tagged_interval(self):
        feats = features([[-100., 300.]])
        feats.attrs[railtags.LANE_PARTS] = np.empty(1, object)
        feats.attrs[railtags.LANE_PARTS][0] = [(0., .5, 101, {'overtaking': 'yes'}),
                                              (.5, 1., 102, {'overtaking:forward': 'no'})]
        plan, banned = self.plan(feats)
        (one,) = plan
        self.assertFalse(banned)
        self.assertAlmostEqual(one['road_point'][0], 107., delta=.1)
        self.assertGreater(one['travel'][0], .99)
        self.assertEqual(len(self.plan(feats, box=(-10., -40., 103., 40.))[0]), 0)
        self.assertEqual(len(self.plan(feats, box=(103., -40., 240., 40.))[0]), 1)
        self.assertEqual(self.plan(feats, [native(80., 1)])[1], set())

    def test_adjacent_allowed_way_yields_one_approach_stack_and_banned_continuation_does_not_repeat(self):
        feats = features([[-100., 10.], [10., 140.], [140., 300.]], forward=['yes', 'no', 'no'])
        (one,), gone = self.plan(feats)
        self.assertAlmostEqual(one['road_point'][0], 17., delta=.1)
        self.assertFalse(gone)
        deck = dict(deck=True, n=[[25., -12., 8.], [25., 12., 8.]], w=50.)
        self.assertEqual(self.plan(feats, [native(18., 1)], decks=[deck]), ([], set()))

    def test_unmapped_speed_or_restriction_and_derived_paint_do_not_create_b3(self):
        feats = features([[-100., 300.]], speed=None)
        feats.attrs['osm_overtaking'] = np.array(['no'])
        self.assertEqual(self.plan(feats, [native(50., 1)]), ([], set()))
        feats = features([[-100., 300.]])
        feats.attrs['osm_divider'] = np.array(['solid_line'])
        with mock.patch('franceroads.observed_lane_tags', return_value={'overtaking': 'no'}):
            self.assertEqual(self.plan(feats, [native(50., 1)]), ([], set()))

    def test_oneway_original_tag_direction_survives_reversed_rendered_axis(self):
        feats = features([[-100., 300.]], forward=['yes'], backward=['no'], direction=1)
        feats.attrs['osm_oneway'] = np.array(['-1'])
        plans, gone = self.plan(feats, [native(50., -1), native(50., 1)])
        self.assertEqual(gone, {1})
        self.assertEqual(len(plans), 1)
        self.assertGreater(plans[0]['travel'][0], .99)

    def test_offset_median_post_has_a_rear_bracket_for_each_disc(self):
        mesh = signmesh.Mesh()
        frovertaking.draw(mesh, dict(centre=(0., 0., 0.), travel=(0., 1.), kmh=80, bottom=1.5, post_offset=.61))
        points = np.asarray(mesh.p)
        lower = 1.5 + frovertaking.DIAMETER/2
        upper = lower + frovertaking.DIAMETER + frovertaking.GAP
        self.assertTrue((points[:24, 0] > .55).all())
        for bracket, z in ((points[24:48], lower), (points[48:72], upper)):
            self.assertLess(bracket[:, 0].min(), 0.)
            self.assertGreater(bracket[:, 0].max(), .61)
            self.assertAlmostEqual(bracket[:, 2].mean(), z)

    def test_divided_median_keeps_the_confirmed_stacked_faces_and_travel(self):
        feats = features([[-100., 300.]], forward=['no'], direction=1)
        feats.attrs['class'] = np.array(['motorway'])
        spec = signroads.Spec(10., 'motorway', True, 1, kmh=80, lanes=2)
        road = np.array([[-100., 0., 0.], [300., 0., 0.]])
        opposite = road + [0., 17., 0.]
        pavement = signroads.Pavements([('osm:w101:0', spec, road, 10.),
                                        ('osm:w102:1', spec._replace(dir=-1), opposite, 10.)])
        context = SimpleNamespace(pavements=lambda *_: pavement)
        rows = np.asarray([native(60., 1)])
        keep, _, stacks = frovertaking.combine(FRAME, BOX, context, flat, (), feats, rows)
        median, = frspeedmedian.placements(FRAME, BOX, context, flat, keep, stacks)
        self.assertEqual(median['kind'], 'overtaking')
        self.assertEqual(median['kmh'], 80)
        self.assertGreater(median['travel'][0], .99)
        self.assertGreater(median['centre'][1], 5.)
        self.assertLess(median['centre'][1], 12.)
        exported = frregulatory.mesh([median], (0., 0., 0.))
        self.assertTrue(np.isfinite(exported[0]).all())
