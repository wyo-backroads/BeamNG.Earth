"""Plant civic props in the ordinary French street frontage pass."""

import json
import math
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np

import frsquares
import geodesy
import mapgeom
import plazas
import signroads
import streetfront


FRAME = geodesy.EnuFrame(48.19776, 3.28300)
BOX = (-30., -30., 30., 30.)


def feature(ident, xy, kind, tags, cls='fountain'):
    lat, lon, _ = FRAME.enu_to_geodetic(*np.asarray(xy).T, 0.)
    coords = np.column_stack((lon, lat))
    layer = mapgeom.build('infrastructure', mapgeom.text_column([ident]), [(kind, [[coords]])])
    layer.attrs['class'] = mapgeom.text_column([cls])
    layer.attrs['tags'] = mapgeom.text_column([json.dumps(tags)])
    return layer


def level(x, y):
    return np.zeros_like(x) + .3


class SquaresTest(TestCase):
    def test_stone_fountains_keep_basin_and_centre_in_both_detail_levels(self):
        directory = (Path(__file__).resolve().parents[2] /
                     'mod/beamng_earth/levels/beamng_earth/art/shapes/beamngEarth/fr_civic_props')
        for name in ('round', 'octagonal'):
            shape = ET.parse(directory / f'bne_fr_fountain_{name}.dae')
            mesh = shape.findall('.//{*}geometry')
            for lod in ('48-g', '6-g'):
                level = next(g for g in mesh if g.attrib['id'].endswith(lod))
                materials = {t.attrib['material'] for t in level.findall('.//{*}triangles')}
                self.assertTrue({'bne_fr_fountain_water-mat', 'bne_fr_fountain_stone-mat',
                                 'bne_fr_fountain_bronze-mat'} <= materials)
                self.assertNotIn('bne_fr_fountain_jet-mat', materials)
            self.assertTrue(any(g.attrib['id'].endswith('-col-g') for g in mesh))

    def test_frontage_places_one_mapped_fountain_and_respects_carriageways(self):
        circle = np.linspace(0., math.tau, 21)
        basin = feature('round', np.column_stack((2.4 * np.cos(circle), 2.4 * np.sin(circle))),
                        mapgeom.POLYGON, {'amenity': 'fountain'})
        duplicate = feature('other-id', [[.15, .15]], mapgeom.POINT, {'amenity': 'fountain'}, 'amenity')
        covered = feature('indoor', [[12., 0.]], mapgeom.POINT, {'covered': 'yes'})
        with patch('streetfront.chunks', return_value=[]):
            props = []
            streetfront.tile(FRAME, BOX, [basin, duplicate, covered], [], [], [], [], [], [], level, 'FR', False,
                             props=props)
        self.assertEqual(len(props), 1)
        self.assertEqual(props[0][:4], ['fr_fountain_round', 0., 0., .3])
        self.assertAlmostEqual(props[0][5], math.cos(math.pi / 20), places=3)
        road = [('r', signroads.Spec(6., 'secondary', False, 0, False), np.array([[-12., 1.], [12., 1.]]), None)]
        self.assertFalse(frsquares.rows(FRAME, BOX, [basin], road, [], [], [], level))
        self.assertFalse(frsquares.rows(FRAME, BOX, [basin], [], [], [], [], lambda x, y: x))

    def test_mirror_follows_rotated_rectangular_water_footprint(self):
        yaw = math.radians(41.)
        matrix = np.array([[math.cos(yaw), math.sin(yaw)], [-math.sin(yaw), math.cos(yaw)]])
        boundary = np.array([[-10., -5.], [10., -5.], [10., 5.], [-10., 5.], [-10., -5.]]) @ matrix
        water = feature('mirror', boundary, mapgeom.POLYGON, {'amenity': 'fountain', 'natural': 'water'})
        row, = frsquares.rows(FRAME, BOX, [water], [], [], [], [], level)
        self.assertEqual(row[0], 'fr_fountain_mirror')
        self.assertAlmostEqual(row[4] % 180., 41., places=2)
        self.assertAlmostEqual(row[5], 4.90 / 2.4, places=2)
        self.assertLess(row[6], .5)

    def test_france_cobbles_default_only_for_untyped_squares(self):
        with (patch('europewalks.enabled', return_value=True),
              patch('europewalks.country_for', side_effect=lambda lon, lat: 'FR' if lon < 6. else 'CH')):
            self.assertEqual(plazas.paving(None, FRAME.lat0, FRAME.lon0), plazas.STONE)
            self.assertEqual(plazas.paving('paving_stones', FRAME.lat0, FRAME.lon0), plazas.PAVERS)
            self.assertEqual(plazas.paving('asphalt', FRAME.lat0, FRAME.lon0), plazas.ASPHALT)
            self.assertIsNone(plazas.paving('gravel', FRAME.lat0, FRAME.lon0))
            self.assertEqual(plazas.paving(None, 46.2, 6.15), plazas.PAVERS)
