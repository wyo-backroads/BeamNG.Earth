"""French direction stacks have one owner and one pavement-clear median mast."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import exitsigns
import frhighway_refs
import frhighwaysigns
import frmediansigns
import geodesy
import signmesh
import signroads
import throughsigns


FRAME = geodesy.EnuFrame(50.45, 2.56)
BOX = (-400., -120., 400., 120.)


def ll(x, y):
    lat, lon, _ = FRAME.enu_to_geodetic(x, y, 0.)
    return [float(lon), float(lat)]


def flat(lat, lon):
    return np.zeros_like(lat)


def rows(gap=5., kind='trunk'):
    first = signroads.Spec(10., kind, True, 1)
    second = signroads.Spec(10., kind, True, -1)
    return [('osm:w100:east', first, np.array([[-700., 0., 0.], [400., 0., 0.]]), 10.),
            ('osm:w101:west', second, np.array([[-700., 10.+gap, 0.], [400., 10.+gap, 0.]]), 10.)]


def exit_record(kind='trunk'):
    return dict(id=321, exit=dict(label={'ref': '7', 'names': ['Ramp-town only'], 'routes': ['D9']},
        approach=[ll(-550., 0.), ll(0., 0.)], ramp=[ll(0., 0.), ll(35., -45.)], main_ids=[100], ramp_id=321,
        main_tags={'highway': kind, 'ref': 'D301'},
        through_label={'names': ['A 26', 'Amiens', 'Houdain', 'Divion'], 'routes': ['D301']}))


def place(objects, pavement, box=BOX, chunks=(), occupied=()):
    return frmediansigns.placements(FRAME, objects, SimpleNamespace(pavements=lambda *a: pavement),
                                     box, flat, chunks, occupied=occupied)


class MedianDirectionTest(unittest.TestCase):
    def setUp(self):
        region = patch('frmediansigns.euguardrails.country_at', return_value='FR')
        region.start()
        self.addCleanup(region.stop)

    def test_divided_exit_gets_independent_mapped_mainline_faces(self):
        obj = exit_record()
        sign, = place([obj], rows())
        self.assertEqual(sign['post_offsets'], (0.,))
        self.assertGreaterEqual(sign['bottom']-sign['bases'][0], 3.35)
        self.assertAlmostEqual(sign['centre'][0], -190., places=3)
        self.assertAlmostEqual(sign['centre'][1], 7.5, places=3)
        self.assertTrue(exitsigns._clear(np.array(sign['centre'][:2]), .55, exitsigns._outlines(rows())))
        self.assertEqual(sign['plan']['routes'], ['D301'])
        self.assertEqual([(p['colour'], p['names']) for p in sign['plan']['panels']],
                         [('blue', ['A 26']), ('green', ['AMIENS']), ('white', ['HOUDAIN', 'DIVION'])])
        vertices, triangles, _, _, ink = frmediansigns.mesh([sign], (0., 0., 0.))
        self.assertTrue(np.isfinite(vertices).all())
        self.assertGreater(len(triangles), 0)
        self.assertTrue({frhighwaysigns.BLUE, frhighwaysigns.GREEN, signmesh.WHITE, signmesh.YELLOW,
                         signmesh.METAL} <= set(ink))
        self.assertLess(vertices[:, 2].min(), sign['bases'][0]-.25)

    def test_rejects_missing_opposite_crossover_deck_and_names(self):
        obj = exit_record()
        self.assertFalse(place([obj], rows()[:1]))
        self.assertFalse(place([obj], rows(.60)))
        deck = {'deck': True, 'n': [[-290., 0., 7.], [-120., 0., 7.]], 'w': 17.}
        self.assertFalse(place([obj], rows(), chunks=[deck]))
        crossing = ('osm:w9:median-access', signroads.Spec(1.5, 'service', False, 1),
                    np.array([[-315., 9.5, 0.], [-100., 9.5, 0.]]), 1.5)
        self.assertTrue(exitsigns._clear(np.array([-190., 7.5]), .55, exitsigns._outlines([crossing])))
        self.assertFalse(place([obj], [*rows(), crossing]))
        obj['exit'].pop('through_label')
        self.assertFalse(place([obj], rows()), 'ramp-only destination does not become a mainline legend')

    def test_lower_class_needs_explicit_expressway_and_french_location(self):
        obj = exit_record('primary')
        obj['exit']['main_tags']['oneway'] = 'yes'
        self.assertFalse(place([obj], rows(kind='primary')))
        obj['exit']['main_tags']['motorroad'] = 'yes'
        self.assertEqual(len(place([obj], rows(kind='primary'))), 1)
        with patch('frmediansigns.euguardrails.country_at', return_value='BE'):
            self.assertFalse(place([obj], rows(kind='primary')))

    def test_single_owner_and_support_collision_moves_to_the_next_station(self):
        obj = exit_record()
        duplicate = dict(obj, id=322)
        pavement = rows()
        left = (-400., -120., -190., 120.)
        right = (-190., -120., 400., 120.)
        whole = place([obj, duplicate, obj], pavement)
        self.assertEqual(len(whole), 1)
        self.assertEqual(whole, place([obj, duplicate, obj], pavement, left)
                         + place([duplicate, obj], pavement[::-1], right))
        sign, = whole
        overhead = dict(kind='through', centre=[-190., 0., 0.], travel=[1., 0.], bottom=11., poles=(-7.5, 7.5),
                        panels=[{'offset': 0., 'width': 12., 'height': 2.}])
        shifted, = place([obj], pavement, occupied=[overhead])
        self.assertNotEqual(sign['centre'], shifted['centre'])
        self.assertAlmostEqual(shifted['centre'][0], -230., places=3)

    def test_indexed_motorway_through_sign_splits_into_blue_registers(self):
        tags = {'highway': 'motorway', 'oneway': 'yes', 'ref': 'A 26', 'int_ref': 'E 15',
                'destination': 'Paris;Reims;Lille;Arras'}
        obj, = throughsigns.index_records([(100, [1, 2], tags)], {1: ll(-150., 0.), 2: ll(150., 0.)})
        obj['through'] = obj.pop('ways')[0]
        sign, = place([obj], rows(2., 'motorway'))
        self.assertEqual(sign['plan']['routes'], ['A26', 'E15'])
        self.assertEqual([p['names'] for p in sign['plan']['panels']], [['PARIS', 'REIMS'], ['LILLE', 'ARRAS']])
        self.assertTrue(all(p['colour'] == 'blue' and not p['arrow_lanes'] for p in sign['plan']['panels']))
        self.assertGreaterEqual(sign['bottom'], 6.-1e-6)

    def test_reviewed_rocade_destination_order_is_preserved(self):
        site, = [site for site in frhighway_refs.addon_catalogue()['through']
                 if site['source']['label'].get('fr_median')]
        obj = dict(id=55, through=site['source'])
        lon, lat = obj['through']['point']
        frame = geodesy.EnuFrame(lat, lon)
        main = signroads.Spec(10., 'trunk', True, 1)
        opposite = signroads.Spec(10., 'trunk', True, -1)
        pavements = [('osm:w637998012:0', main, np.array([[-120., 0., 0.], [120., 0., 0.]]), 10.),
                     ('osm:w1:0', opposite, np.array([[-120., 13., 0.], [120., 13., 0.]]), 10.)]
        sign, = frmediansigns.placements(frame, [obj], SimpleNamespace(pavements=lambda *a: pavements),
                                          BOX, flat)
        self.assertEqual(sign['plan']['routes'], ['D301'])
        self.assertEqual([(p['colour'], p['names']) for p in sign['plan']['panels']],
                         [('blue', ['A 26']), ('green', ['LENS']), ('white', ['LIÉVIN']), ('white', ['BARLIN'])])


if __name__ == '__main__':
    unittest.main()
