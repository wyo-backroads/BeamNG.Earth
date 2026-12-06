"""French reminders use driven distance, matching live speeds and ordinary sign ownership."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import exitsigns
import frrappel
import frregulatory
import geodesy
import mapgeom
import signmesh
import signplacement
import signroads
import speedsigns


_spec = importlib.util.spec_from_file_location('build_fr_rappel', Path(__file__).resolve().parents[2]
                                               / 'tools/build_fr_rappel.py')
_source = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_source)
FRAME = geodesy.EnuFrame(48.2, 1.5)
FRANCE = SimpleNamespace(at=lambda *_: 'FR')
BOX = (-128., -128., 128., 128.)


def ll(xy):
    x, y = np.asarray(xy).T
    lat, lon, _ = FRAME.enu_to_geodetic(x, y, 0.)
    return np.column_stack((lon, lat))


def flat(lat, lon):
    return np.zeros_like(lat)


class FrenchRepeaterTest(unittest.TestCase):
    def test_increasing_driven_distance_after_initial_change(self):
        llpts = ll([(-1500., 0.), (0., 0.), (1800., 0.), (2300., 2500.), (4500., 2500.),
                    (9000., 2660.), (11000., 2800.)])
        coords = np.arange(1, len(llpts)+1), *llpts.T
        route = dict(highway='motorway', oneway='yes', ref='A 10')
        main = [(501, [1, 2], route), (502, [2, 3, 4, 5, 6, 7], route)]
        tags = {501: {'maxspeed': '110'}, 502: {'maxspeed': '130'}}
        rows = list(_source.stations(main, [], coords, tags, FRANCE))
        self.assertEqual([r['since_initial_m'] for r in rows], [2000, 4000, 6000, 8000, 10000, 12000])
        self.assertEqual({r['kmh'] for r in rows}, {130})
        self.assertTrue(all(r['main_ids'] == [502] for r in rows))
        second, = exitsigns._xy(FRAME, [rows[1]['point']])
        self.assertGreater(second[1], 2000.)
        self.assertLess(np.linalg.norm(second), 3300.)
        tags[502]['maxspeed:conditional'] = '90 @ (wet)'
        self.assertFalse(list(_source.stations(main, [], coords, tags, FRANCE)))
        self.assertFalse(list(_source.stations(main, [], coords, {502: {'maxspeed': '130'}}, FRANCE)))

    def test_normal_entry_ramp_starts_repeat_interval(self):
        p = ll([(0., 0.), (1000., 0.), (4000., 0.), (14000., 0.), (700., -80.)])
        coords = np.arange(1, len(p)+1), *p.T
        route = dict(highway='motorway', oneway='yes', ref='A 10')
        ramp = dict(highway='motorway_link', oneway='yes')
        main = [(501, [1, 2, 3, 4], route)]
        tags = {501: {'maxspeed': '110'}}
        rows = list(_source.stations(main, [(44, [5, 2], ramp)], coords, tags, FRANCE))
        self.assertEqual([r['since_initial_m'] for r in rows], [2000, 4000, 6000, 8000, 10000])
        self.assertAlmostEqual(exitsigns._xy(FRAME, [rows[0]['point']])[0][0], 3300., delta=22.)
        self.assertFalse(list(_source.stations(main, [(44, [2, 5], ramp)], coords, tags, FRANCE)))

    def test_live_limit_checks_fraction_and_opposite_direction(self):
        source = ll([(-120., 0.), (0., 0.), (120., 0.)])
        f = mapgeom.build('roads', np.array(['river']), [(mapgeom.LINE, [[source]])])
        f.rules['max_speed_kmh'] = mapgeom.RuleTable(np.array([0], np.int32), np.array([110.]),
                                                   np.array([0.], np.float32), np.array([1.], np.float32))
        signing = dict(point=source[1], approach=source, main_ids=[24], kmh=110, since_initial_m=3000,
                       **{'class': 'motorway'})
        unblocked = np.array([[-120., 0., 0.], [120., 0., 0.]])
        road = signroads.Spec(14., 'motorway', True, 1)
        context = SimpleNamespace(pavements=lambda *_: signroads.Pavements([('osm:w24:river', road, unblocked, 14.)]))
        native = np.zeros((0, 12))
        with patch.object(frrappel, 'records', return_value=[signing]), patch('euguardrails.country_at', return_value='FR'):
            sign, = frrappel.placements(FRAME, BOX, context, flat, (), f, native)
            self.assertEqual((sign['kind'], sign['kmh']), ('rappel', 110))
            self.assertLess(sign['centre'][1], -7.5)
            self.assertFalse(frrappel.placements(FRAME, (-128., 0., 128., 128.), context, flat, (), f, native))
            with patch.object(context, 'pavements', return_value=signroads.Pavements([
                    ('osm:w24:river', road._replace(dir=-1), unblocked, 14.)])):
                self.assertFalse(frrappel.placements(FRAME, BOX, context, flat, (), f, native))
        self.assertFalse(frrappel._live_limit(FRAME, f, 'osm:w24:river', np.zeros(2), 130))
        f.rules['max_speed_kmh'].end[0] = .51
        self.assertFalse(frrappel._live_limit(FRAME, f, 'osm:w24:river', np.zeros(2), 110))

    def test_native_first_signs_and_ordinary_reminders_survive(self):
        signs = np.zeros((5, 12))
        signs[:, 9] = [0, 1, 2, 3, 3]
        signs[:, 11] = [7, 7, 7, 7, 4]
        signs[:, 4] = [130, 130, 130, 130, 90]
        signs[:, 2] = 1.
        road = signroads.Spec(14., 'motorway', True, 1)
        context = SimpleNamespace(pavements=lambda *_: signroads.Pavements([
            ('osm:w24:road', road, np.array([[-120., 0., 0.], [120., 0., 0.]]), 14.)]))
        with (patch('euguardrails.country_at', return_value='FR'),
              patch.object(frrappel, '_load', return_value=('test', (), {130: {24}})),
              patch.object(frrappel, '_live_limit', return_value=True)):
            kept = frrappel.native_repeats(FRAME, BOX, signs, context, None, False)
        self.assertEqual(kept[:, 9].tolist(), [0, 1, 2, 3])
        self.assertEqual(kept[-1, 11], 4)

    def test_only_stable_rural_reminders_get_panonceaux(self):
        raw = np.array([[-200., 0., 0.], [200., 0., 0.]])
        src = mapgeom.build('roads', np.array(['country']), [(mapgeom.LINE, [[ll(raw[:, :2])]])])
        limits = mapgeom.RuleTable(np.array([0], np.int32), np.array([80.]),
                                   np.array([0.], np.float32), np.array([1.], np.float32))
        src.rules['max_speed_kmh'] = limits
        rd = signroads.Spec(8., 'secondary', False, 0)
        carriageway = ('osm:w24:country', rd, raw, 8.)
        context = SimpleNamespace(pavements=lambda *_: signroads.Pavements([carriageway]))
        eastbound = [20., -6., 1., 0., 80., 1., 20., 0., 0., 3., 0., 4.]
        westbound = [20., 6., -1., 0., 80., 1., 20., 0., 0., 3., 0., 4.]
        rows = np.array([eastbound, westbound, eastbound, eastbound, eastbound, eastbound])
        rows[2, 9] = 0          # a new limit
        rows[3, 8] = 1          # an urban repeater
        rows[4, 4] = 90         # a different limit in current data
        rows[5, 1] = -4.1       # a wider plaque clips the pavement

        def place(test_rows=rows, decks=()):
            return frrappel.local_repeats(FRAME, BOX, test_rows, context, flat, decks, src, False)

        with patch('euguardrails.country_at', return_value='FR'):
            kept, signs = place()
            np.testing.assert_array_equal(kept, rows[2:])
            self.assertEqual([(s['kind'], s['kmh'], s['travel'][0], s['centre'][1]) for s in signs],
                             [('rappel', 80, 1., -6.), ('rappel', 80, -1., 6.)])
            deck = exitsigns.deck_chunk(np.array([[0., 0.], [40., 0.]]), 8.)
            self.assertFalse(place(rows[:1], [deck])[1])
            other = ('osm:w25:nearby', rd, raw + [0., .5, 0.], 8.)
            with patch.object(context, 'pavements', return_value=signroads.Pavements([carriageway, other])):
                self.assertFalse(place(rows[:1])[1])
            limits.end[0] = .60  # the speed stops just 20 m past the station
            self.assertFalse(place(rows[:1])[1])
        with patch('euguardrails.country_at', return_value='BE'):
            self.assertFalse(place(rows[:1])[1])

    def test_normal_speed_mesh_keeps_its_initial_plate_with_the_repeat_panel(self):
        ordinary = np.array([[20., 12., 1., 0., 110., 3., 20., 20., 0., 0., 130., 7.]])
        repeat = dict(kind='rappel', centre=[85., 12., 0.], travel=[1., 0.], bottom=1.52, kmh=110)
        with (patch.object(speedsigns, 'place', return_value=ordinary),
              patch.object(frrappel, 'version', return_value='test'),
              patch.object(frrappel, 'placements', return_value=[repeat]),
              patch.object(frrappel, 'native_repeats', return_value=ordinary)):
            mesh = speedsigns.build_tile(FRAME, 0, 0, flat, None, mph=False, french=True)
        tab = frregulatory.mesh([repeat], (0., 0., 0.))
        self.assertGreater(len(mesh[1]), len(tab[1]))
        self.assertIn('bne_guide_red', mesh[3])
        self.assertIn('bne_fr_sign_ink_red', mesh[3])

    def test_town_rappels_upgrade_steady_signed_50_and_fill_gaps_on_the_legal_side(self):
        path = np.array([[-250., 80., 0.], [350., 80., 0.]])
        feats = mapgeom.build('roads', np.array(['arterial']), [(mapgeom.LINE, [[ll(path[:, :2])]])])
        limits = mapgeom.RuleTable(np.array([0], np.int32), np.array([50.]),
                                   np.array([0.], np.float32), np.array([1.], np.float32))
        feats.rules['max_speed_kmh'] = limits
        spec = signroads.Spec(8., 'primary', True, 1)
        context = SimpleNamespace(urban=lambda *_: True, pavements=lambda *_: signroads.Pavements([
            ('osm:w34:arterial', spec, path, 8.)]))
        box = (0., 0., 256., 256.)

        def row(x, kind=3, *, sign=50., direction=1., rank=5., urban=1.):
            return [x, 80.-5.*direction, direction, 0., sign, 1., x, 80., urban, kind, 0., rank]

        ordinary = np.asarray([row(10., 2), row(30., 0, direction=-1.), row(40., 3, sign=30.),
                               row(45., 3, direction=-1.), row(50., 3, rank=2.), row(65., 3, urban=0.)])
        dense = np.asarray([row(20.), row(225.), row(240.)])
        self.assertTrue(frrappel.urban_available(context, feats))
        with patch('euguardrails.country_at', return_value='FR'):
            keep, faces = frrappel.urban_repeats(FRAME, box, ordinary, ordinary, dense, (), context, flat, (), feats)
            np.testing.assert_array_equal(keep, ordinary[1:])
            self.assertEqual([(s['road_point'][0], s['kmh'], s['town_plate']) for s in faces],
                             [(10., 50, True), (225., 50, True)])
            self.assertTrue(all(s['travel'][0] == 1. and s['centre'][1] < 80. for s in faces))
            surveyed = [dict(road_point=np.array([228., 80.]), travel=np.array([1., 0.]))]
            _, preferred = frrappel.urban_repeats(FRAME, box, ordinary, ordinary, dense, surveyed, context, flat, (), feats)
            self.assertEqual([s['road_point'][0] for s in preferred], [10.])
            structure = signplacement.Context([[(8., 73.), (13., 73.), (13., 76.), (8., 76.)]])
            restored, clear = frrappel.urban_repeats(FRAME, box, ordinary, ordinary, dense, surveyed, context, flat, (),
                                                     feats, structure)
            np.testing.assert_array_equal(restored, ordinary)
            self.assertFalse(clear)
            feats.attrs['osm_junction'] = np.array(['circular'])
            self.assertFalse(frrappel.urban_repeats(FRAME, box, ordinary, ordinary, dense, (), context, flat, (), feats)[1])
            del feats.attrs['osm_junction']
            limits.value[0] = 30.
            self.assertFalse(frrappel.urban_available(context, feats))
            self.assertFalse(frrappel.urban_repeats(FRAME, box, ordinary, ordinary, dense, (), context, flat, (), feats)[1])
        points, _, _, _, materials = frregulatory.mesh(faces[:1], (0., 0., 0.))
        self.assertEqual(np.count_nonzero(materials == signmesh.print_ink(signmesh.RED)), 72)
        self.assertAlmostEqual(float(np.ptp(points[:, 1])), frregulatory.URBAN_RAPPEL_WIDTH)
