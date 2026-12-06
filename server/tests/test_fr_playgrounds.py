"""French playground assets and polygon-ground placement."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from xml.etree import ElementTree as ET

import numpy as np

import areaprops
import frplaygrounds as play
import geodesy
import mapgeom


FRAME = geodesy.EnuFrame(45.4612598, 4.8130481)
BOX = (-22., -22., 22., 22.)
CELL = (14, 8411, 5863)


def rectangle(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]


def feature_layer(layer, *rows):
    features = []
    for _, _, _, kind, rings in rows:
        coordinates = []
        for ring in rings:
            lat, lon, _ = FRAME.enu_to_geodetic(*np.asarray(ring).T, 0.)
            coordinates.append(np.column_stack((lon, lat)))
        features.append((kind, [coordinates]))
    feats = mapgeom.build(layer, mapgeom.text_column([str(i) for i in range(len(rows))]), features)
    feats.attrs['src_record'] = mapgeom.text_column([row[0] for row in rows])
    feats.attrs['class'] = mapgeom.text_column([row[1] for row in rows])
    feats.attrs['tags'] = mapgeom.text_column([json.dumps(row[2]) for row in rows])
    return feats


class Map:
    def __init__(self, **layers):
        self.layers = layers

    def cell(self, _key, *, layers, kind):
        return SimpleNamespace(layers={name: self.layers.get(name, mapgeom.empty(name)) for name in layers})


def level(lat, _lon):
    return np.full_like(lat, 74.)


def playground(*rings):
    return ('w52@3', 'fence', {'leisure': 'playground'}, mapgeom.POLYGON, rings)


class FrenchPlaygroundsTest(TestCase):
    def test_fences_and_land_use_deduplicate_and_tile_seams_preserve_whole_layout(self):
        outline = rectangle(-16., -10., 16., 10.)
        land = ('w52', 'playground', {}, mapgeom.POLYGON, [outline])
        md = Map(land_use=feature_layer('land_use', land), infrastructure=feature_layer('infrastructure', playground(outline)))
        whole = play.tile_rows(FRAME, BOX, md, level, keys=[CELL])
        self.assertEqual({r[0] for r in whole}, {play.SLIDE.group, play.SWINGS.group, play.SEESAW.group})
        self.assertEqual(len(whole), 3)
        left = play.tile_rows(FRAME, (-22., -22., 0., 22.), md, level, keys=[CELL])
        right = play.tile_rows(FRAME, (0., -22., 22., 22.), md, level, keys=[CELL])
        self.assertEqual(sorted(whole), sorted(left + right))
        self.assertEqual(len(play.tile_rows(FRAME, BOX, md, level, keys=[CELL, CELL])), 3)

    def test_only_an_explicit_playground_polygon_can_spawn_equipment(self):
        park = ('w1', 'park', {'leisure': 'park'}, mapgeom.POLYGON, [rectangle(-16., -10., 16., 10.)])
        point = ('n3', 'playground', {'leisure': 'playground'}, mapgeom.POINT, [[(3., 4.)]])
        water = ('w4', 'aqueduct', {'playground': 'water_channel'}, mapgeom.POLYGON,
                 [rectangle(-16., -10., 16., 10.)])
        md = Map(land_use=feature_layer('land_use', park, point, water))
        self.assertEqual(play.tile_rows(FRAME, BOX, md, level, keys=[CELL]), [])
        tiny = ('w6', 'playground', {}, mapgeom.POLYGON, [rectangle(-3., -2., 3., 2.)])
        md = Map(land_use=feature_layer('land_use', tiny))
        self.assertEqual([r[0] for r in play.tile_rows(FRAME, BOX, md, level, keys=[CELL])], [play.SEESAW.group])

    def test_use_rectangles_stay_inside_outline_clear_of_hole_road_and_each_other(self):
        outline = rectangle(-17., -10., 17., 10.)
        hole = rectangle(-1.2, -.7, .8, .8)[::-1]
        gear = ('n8', '', {'playground': 'slide'}, mapgeom.POINT, [[(-6., -4.)]])
        infra = feature_layer('infrastructure', playground(outline, hole), gear)
        md = Map(infrastructure=infra)
        road = ('road', SimpleNamespace(width=4.), np.array([[-30., .5, 0.], [30., .5, 0.]]), None)
        rows = play.tile_rows(FRAME, BOX, md, level, [road], keys=[CELL])
        self.assertEqual(len(rows), 3)
        models = {m.group: m for m in (play.SLIDE, play.SWINGS, play.SEESAW)}
        half_extents = []
        pts, off = areaprops._rings(infra, FRAME, 0)
        for group, x, y, _z, yaw, *_ in rows:
            half = np.asarray(models[group].use) * .5
            basis = play._basis(yaw)
            corners = (np.array([(-1., -1.), (-1., 1.), (1., -1.), (1., 1.)]) * half) @ basis + [x, y]
            self.assertTrue(areaprops._on_site(pts, off, corners).all())
            self.assertTrue(np.all(np.abs(corners[:, 1] - .5) >= 2.68))
            gear_local = np.abs((np.array([-6., -4.]) - [x, y]) @ basis.T) - half
            self.assertGreater(np.linalg.norm(np.maximum(gear_local, 0.)), 1.42)
            b0, b1 = corners.min(0), corners.max(0)
            for c0, c1 in half_extents:
                self.assertTrue(np.any(np.maximum(b0, c0) - np.minimum(b1, c1) > .62))
            half_extents.append((b0, b1))

    def test_bad_ground_or_assembled_clearance_can_reject_equipment(self):
        md = Map(infrastructure=feature_layer('infrastructure', playground(rectangle(-15., -11., 15., 11.))))

        def steep(lat, lon):
            x, y, _ = FRAME.geodetic_to_enu(lat, lon, 0.)
            return x + y + 74.

        self.assertEqual(play.tile_rows(FRAME, BOX, md, steep, keys=[CELL]), [])
        self.assertEqual(play.tile_rows(FRAME, BOX, md, level, keys=[CELL],
                                       clearance=SimpleNamespace(clear=lambda row: False)), [])
        whole = play.tile_rows(FRAME, BOX, md, level, keys=[CELL])
        self.assertEqual(len(play.tile_rows(FRAME, BOX, md, level, keys=[CELL], existing=[whole[0]])), 2)

    def test_original_models_have_detail_footings_collision_and_lua_height(self):
        mod = Path(__file__).resolve().parents[2] / 'mod/beamng_earth'
        directory = mod / 'levels/beamng_earth/art/shapes/beamngEarth/fr_playgrounds'
        catalog = (mod / 'lua/ge/extensions/beamngEarth/trees.lua').read_text()
        materials = json.loads((directory / 'main.materials.json').read_text())
        for model in (play.SLIDE, play.SWINGS, play.SEESAW):
            self.assertRegex(catalog, rf'{model.group} = 0?{model.height:.2f}'.replace('0?0.', r'0?\.'))
            shape = ET.parse(directory / f'bne_{model.group}.dae')
            geoms = shape.findall('.//{*}geometry')
            self.assertEqual(len(geoms), 3)
            self.assertTrue(geoms[-1].attrib['id'].endswith('-col-g'))
            for geom in geoms:
                name = geom.attrib['id']
                coords = geom.find(f'.//{{*}}source[@id="{name}-p"]/{{*}}float_array')
                points = np.fromstring(coords.text, sep=' ').reshape(-1, 3)
                self.assertLessEqual(points[:, 2].min(), -.25)
                self.assertLessEqual(points[:, 2].max(), model.height + .001)
                self.assertTrue({t.attrib['material'].removesuffix('-mat') for t in geom.findall('.//{*}triangles')}
                                <= materials.keys())
