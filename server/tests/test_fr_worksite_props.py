from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from xml.etree import ElementTree

import numpy as np

import areaprops
import frworksiteprops as worksite
import furniture
from geodesy import EnuFrame
import mapgeom
import signplacement


FRAME = EnuFrame(48.855, 2.36)
BOX = (-2., -2., 55., 42.)


def rectangle(x0, y0, x1, y1):
    return np.array(((x0, y0), (x1, y0), (x1, y1), (x0, y1)))


def site(rect, *, holes=(), tags=None):
    points = np.concatenate((rect, *(ring[::-1] for ring in holes)))
    offsets = np.arange(0, len(points) + 1, 4)
    return 'w123', points, offsets, (*rect.min(0), *rect.max(0)), tags or {'landuse': 'construction'}


def flat(lat, lon):
    return np.full_like(lat, 100.)


def props(sites, surface=None, obstacles=None, **options):
    return worksite.rows(FRAME, BOX, options.pop('elev', flat), sites,
                         surface=surface if surface is not None else signplacement.Context(),
                         obstacles=obstacles if obstacles is not None else signplacement.Context(),
                         countries_at=options.pop('countries_at', lambda p: ['FR'] * len(p)), **options)


class WorksitePropsTest(unittest.TestCase):
    def test_mapped_yard_provides_four_distinct_props_and_keeps_the_access_open(self):
        grounds = site(rectangle(0., 0., 50., 36.), holes=(rectangle(2., 17., 7., 22.),))
        surface = signplacement.pavement([(3.3, ((-2., 13.), (55., 13.)))], [rectangle(42., 0., 48., 36.)])
        buildings = signplacement.Context([rectangle(17., 20., 24., 28.)])
        existing = [['fr_rolloff_skip', 22., 18., 100.], ['towercrane', 24., 25., 100.]]
        result = props([grounds], surface, buildings, occupied=existing)
        self.assertEqual(set(row[0] for row in result), set(model.group for model in worksite.MODELS))
        self.assertEqual(result, props([grounds, grounds], surface, buildings, occupied=existing))
        models = {model.group: model for model in worksite.MODELS}
        for group, x, y, z, yaw, _, height, _ in result:
            model = models[group]
            basis = worksite._basis(yaw)
            point = np.array((x, y))
            footprint = worksite._footprint(point, basis, model)
            self.assertTrue(worksite._inside(point, footprint, basis, model, grounds[1:3]))
            self.assertTrue(surface.clear_polygon(footprint, 1.20))
            self.assertTrue(buildings.clear_polygon(footprint, .50))
            self.assertAlmostEqual(z, 100.)
            self.assertEqual(height, model.height)

    def test_unconfirmed_or_unsafe_sites_get_no_equipment(self):
        outline = rectangle(0., 0., 24., 18.)
        grounds = site(outline)
        self.assertEqual(props([]), [])
        self.assertEqual(props([site(outline, tags={'construction': 'no'})]), [])
        self.assertEqual(props([grounds], countries_at=lambda p: ['BE'] * len(p)), [])
        self.assertEqual(props([grounds], elev=lambda lat, lon: 100. + (lon - FRAME.lon0) * 51_000), [])
        self.assertEqual(props([grounds], obstacles=signplacement.Context([outline])), [])
        clearance = furniture.RoadClearance([(11., ((-10., 9., 100.), (40., 9., 100.)))])
        self.assertEqual(props([grounds], clearance=clearance), [])

    def test_road_tile_uses_the_mapped_construction_polygon(self):
        outline = rectangle(1., 1., 47., 35.)
        outline = np.vstack((outline, outline[0]))
        lat, lon, _ = FRAME.enu_to_geodetic(*outline.T, 0.)
        feature = mapgeom.build('land_use', np.array(['works']),
                                [(mapgeom.POLYGON, [[np.column_stack((lon, lat))]])])
        feature.attrs.update({'class': np.array(['construction']), 'tags': np.array(['{"landuse":"construction"}'])})
        md = SimpleNamespace(cell=lambda *args, **kw: SimpleNamespace(layers={'land_use': feature}))
        with patch('countrybounds.bundled', return_value=SimpleNamespace(codes_at=lambda p: ['FR'] * len(p))):
            rows = areaprops.tile_rows(FRAME, BOX, md, flat, country='FR', keys=[0],
                                       french_yards=([], [], [], [], []), obstacles=signplacement.Context())
            ordinary = areaprops.tile_rows(FRAME, BOX, md, flat, country='FR', keys=[0])
        groups = {row[0] for row in rows}
        self.assertTrue({model.group for model in worksite.MODELS} <= groups)
        self.assertIn(areaprops.G_HOARD, groups)
        self.assertFalse(any(row[0] in worksite.COLLISION_BOXES for row in ordinary))

    def test_worksite_models_have_real_lod_and_collision_geometry(self):
        root = Path(__file__).resolve().parents[2] / 'mod/beamng_earth'
        folder = root / 'levels/beamng_earth/art/shapes/beamngEarth/fr_worksite_props'
        lua = (root / 'lua/ge/extensions/beamngEarth/trees.lua').read_text()
        ns = {'c': 'http://www.collada.org/2005/11/COLLADASchema'}
        for model in worksite.MODELS:
            with self.subTest(group=model.group):
                self.assertIn(model.group, lua)
                self.assertEqual(furniture.COLLISION_BOXES[model.group][0], model.height)
                dae = ElementTree.parse(folder / f'bne_{model.group}.dae')
                meshes = dae.findall('.//c:geometry', ns)
                self.assertEqual(len(meshes), 3)
                self.assertTrue(all(geo.findall('.//c:triangles', ns) for geo in meshes))
