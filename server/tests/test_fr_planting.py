"""Exercise the actual French area-prop path and delivered cluster meshes."""
from pathlib import Path
import json
import unittest
from unittest.mock import patch
from xml.etree import ElementTree

import numpy as np

import areaprops
import mapgeom
import signplacement
from test_fr_playgrounds import FRAME, BOX, CELL, Map, rectangle, feature_layer, level


def site(name='flowerbed', tags=None, rings=None, fid='w91'):
    return (fid, name, tags or {}, mapgeom.POLYGON, rings or [rectangle(-6., -2., 6., 2.)])


def plant(*land, frame=FRAME, box=BOX, infra=(), paths=(), occupied=(), french=True,
          fuel=(), elev=level, obstacles=(), stalls=(), walks=()):
    layers = {'land_use': feature_layer('land_use', *land)}
    if infra:
        layers['infrastructure'] = feature_layer('infrastructure', *infra)
    if paths:
        layers['roads'] = feature_layer('roads', *paths)
    surfaces = areaprops.yard_surfaces((), (), (), (), walks, stalls) if french else None
    extras = {'fuel': fuel} if fuel else {}
    return areaprops.tile_rows(frame, box, Map(**layers), elev, country='FR' if french else 'BE',
                                keys=[CELL], french_yards=surfaces, obstacles=signplacement.Context(obstacles),
                                occupied=occupied, **extras)


class PlantingTest(unittest.TestCase):
    def setUp(self):
        # Synthetic layouts must not need a network fetch for the country borders.
        borders = patch('countrybounds.bundled')
        self.countries = borders.start().return_value
        self.addCleanup(borders.stop)
        self.countries.codes_at.side_effect = lambda p: ['FR'] * len(p)

    def test_cache_and_border(self):
        import blockworker
        with patch('euguardrails.enabled', return_value=True):
            first = blockworker._settlement_details_key(FRAME, BOX, True)
            with patch('frplanting.VERSION', 'different'):
                self.assertNotEqual(first, blockworker._settlement_details_key(FRAME, BOX, True))
            with patch('frservices.facility_version', return_value='new'):
                self.assertNotEqual(first, blockworker._settlement_details_key(FRAME, BOX, True))
        self.countries.codes_at.side_effect = lambda p: ['FR', 'BE', 'FR', 'FR', 'FR'] * (len(p)//5)
        self.assertFalse(plant(site()))

    def test_clusters_owned_once_with_holes_and_boundaries(self):
        bed = site(rings=[rectangle(-8., -4., 8., 4.), rectangle(-1., -3., 1., 3.)[::-1]])
        rows = plant(bed)
        self.assertGreater(len(rows), 8)
        self.assertEqual(rows, plant(bed, infra=[bed]))
        self.assertEqual(rows, plant(bed, site(rings=bed[-1], fid='w92')))
        left = plant(bed, box=(-22., -22., 0., 22.))
        right = plant(bed, box=(0., -22., 22., 22.))
        self.assertEqual(sorted(rows), sorted(left+right))
        for group, x, y, z, *_ in rows:
            self.assertTrue(group.startswith('fr_bed_'))
            self.assertLessEqual(abs(x), 7.25)
            self.assertTrue(abs(x) >= 1.75 or abs(y) >= 3.415)
            self.assertAlmostEqual(z, 74., delta=.03)

    def test_explicit_tags_and_ordinary_unplanted_ground(self):
        for kind in ('park', 'commercial', 'grass', 'garden', 'roundabout', 'plaza', 'playground'):
            self.assertFalse(plant(site(kind)), kind)
        self.assertFalse(plant(site(), french=False))
        self.assertFalse(plant(site(tags={'location':'roof'})))
        self.assertTrue(plant(site('garden', {'garden:type':'ornamental'})))
        self.assertTrue(plant(site('traffic_island', {'landuse':'flowerbed'})))
        rows = plant(site('planter'))
        self.assertEqual({r[0] for r in rows}, {'fr_bed_trough'})
        area = {'ring': np.array(rectangle(-18.,-18.,18.,18.))}
        with patch('frservices.areas', return_value=[area]):
            self.assertEqual({r[0] for r in plant(site('grass'))}, {'fr_bed_sedge'})
            self.assertFalse(plant(site('grass', rings=[rectangle(-18., -18., 18., 18.)])))

    def test_routes_parking_pumps_and_bad_ground(self):
        bed = site()
        self.assertFalse(plant(bed, infra=[site('parking', fid='w8')]))
        self.assertFalse(plant(bed, obstacles=[np.array(bed[-1][0])]))
        self.assertFalse(plant(bed, elev=lambda lat, lon: np.full_like(lat, np.nan)))
        self.assertFalse(plant(bed, elev=lambda lat, lon: (lat-FRAME.lat0)*100000.))
        self.assertFalse(plant(bed, fuel=[dict(props=[], areas=[dict(pos=[0,0,0],half=[6,2,1])])]))
        path = ('w3','footway',{},mapgeom.LINE,[[(0.,-8.),(0.,8.)]])
        rows = plant(bed, paths=[path], occupied=[['bench',4.,0.]])
        self.assertTrue(rows)
        for _, x, y, *_ in rows:
            self.assertGreater(abs(x), 1.60)
            self.assertGreater(np.hypot(x-4.,y), 1.50)
        rows = plant(bed, stalls=[(0., 0., 0., 0., 0., 3., 6.)])
        self.assertTrue(rows)
        self.assertTrue(all(abs(r[1])>3.5 for r in rows))

    def test_assets_have_two_lods_and_registered_urban_materials(self):
        root = Path(__file__).resolve().parents[2]/'mod/beamng_earth'
        kit = root/'levels/beamng_earth/art/shapes/beamngEarth/fr_urban_furniture'
        materials = json.loads((kit/'main.materials.json').read_text())
        for model in ('box', 'sedge', 'coral', 'gold', 'trough', 'trough_winter'):
            tree = ElementTree.parse(kit/f'bne_fr_bed_{model}.dae')
            geoms = tree.findall('.//{*}geometry')
            self.assertEqual(len(geoms), 2)
            counts = []
            for geom in geoms:
                xyz = np.fromstring(geom.find('.//{*}float_array').text, sep=' ').reshape(-1,3)
                self.assertTrue(np.all(np.abs(xyz[:,:2]) <= (.75,.415)), model)
                self.assertLessEqual(xyz[:,2].max(), .56)
                tris = geom.findall('.//{*}triangles')
                self.assertTrue({t.attrib['material'].removesuffix('-mat') for t in tris} <= materials.keys())
                counts.append(sum(int(t.attrib['count']) for t in tris))
            self.assertLess(counts[0], 500)
            self.assertLess(counts[1], 80)
            self.assertLess(counts[1], counts[0])
