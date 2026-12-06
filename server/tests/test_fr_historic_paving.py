"""The same old-town paving reaches terrain roads, separate paths, sidewalks and frontages."""

import unittest
from unittest.mock import patch

import numpy as np

import europewalks
import franceroads
import frhistoricpaving as historic
import genground
import geodesy
import plazas
import roadcorners
import roads
import sidewalks
import streetfront
import surface
from test_roads import features


BAYONNE = geodesy.EnuFrame(43.4908, -1.4766)


def old_town(lines, classes, **kwargs):
    f = features(lines, classes, **kwargs)
    points = np.concatenate(lines)
    lat, lon, _ = BAYONNE.enu_to_geodetic(*points.T, 0.)
    f.lonlat[:] = np.column_stack((lon, lat))
    return f


def urban(lat, lon):
    return np.ones(np.shape(lat), bool)


class HistoricPavingTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(franceroads, "ON", True))
        self.enterContext(patch.object(europewalks, "enabled", return_value=True))

    def test_official_perimeters_and_local_street_filters(self):
        self.assertTrue(historic.contains(-1.4766, 43.4908))
        self.assertTrue(historic.contains(4.8276, 45.7603))  # Vieux Lyon
        self.assertFalse(historic.contains(-1.487, 43.498)) # Allées Marines
        geometry = [[(-12., off), (28., off)] for off in range(0, 80, 10)]
        f = old_town(geometry, ["residential", "tertiary", "living_street", "secondary", "residential", "service",
                                "residential", "residential"],
                     surfaces=[(1, "paving_stones"), (4, "asphalt"), (6, "concrete"), (7, "gravel")],
                     subclasses=[(5, "parking_aisle")])
        specs = roads.road_specs(f, urban)
        self.assertEqual([s.kind for s in specs], ["cobble", "cobble", "cobble", "paved", "paved", "paved",
                                                  "paved", "gravel"])
        self.assertEqual(roads.look_of(specs[0])["m"], historic.MATERIAL)
        self.assertEqual({walk.surface for _, walk in specs[0].street.walks()}, {historic.WALK_SURFACE})
        self.assertEqual(plazas.paving("paved", 43.4908, -1.4766), plazas.STONE)
        self.assertEqual(plazas.paving("concrete", 43.4908, -1.4766), plazas.ASPHALT)

    def test_pedestrian_line_carries_setts_into_both_terrain_painters(self):
        f = old_town([[(-18., 0.), (0., 0.), (18., 0.)], [(0., 0.), (0., 18.)], [(-18., -9.), (18., -9.)]],
                     ["residential", "residential", "pedestrian"], widths=[(2, 6.)])
        self.assertEqual(europewalks.mapped_walk(f, 2).surface, historic.WALK_SURFACE)
        self.assertIn((1, "id002", genground.PAVERS, 3., f, 2), genground.line_items([f], [], []))
        y, x = np.mgrid[-20.:21., -20.:21.]
        la, lo, _ = BAYONNE.enu_to_geodetic(x, y, 0.)
        blank = np.full(x.shape, surface.DIRT, np.uint8)
        painted = surface.paint_roads(blank, la, lo, [f], 1., urban)
        self.assertEqual(painted[11, 22], surface.COBBLE)
        self.assertEqual(painted[20, 22], surface.COBBLE)
        self.assertFalse(np.any(painted == surface.ASPHALT))
        box = float(lo.min()), float(la.min()), float(lo.max()), float(la.max())
        self.assertTrue(roadcorners.sett_pads([f], urban, None, box, .1))

    def test_walk_mesh_and_frontage_lay_the_same_setts(self):
        for v2 in (False, True):
            with self.subTest(v2=v2), patch.object(sidewalks, "V2", v2):
                b = sidewalks.Builder((0., 0., 0.))
                walk = {"pts": np.array([[0., 0., 0.], [12., 0., 0.]]), "side": 1, "caps": (False, False),
                        "height": .13, "surface": historic.WALK_SURFACE, "europe": True}
                b.add_walk(walk, 2.)
                self.assertIn(b.materials.index(historic.MATERIAL), b.arrays()[3])
        poly = np.array([[2., 2.], [6., 2.], [6., 6.], [2., 6.]])
        paving = streetfront._paving(poly, historic.WALK_SURFACE)
        self.assertEqual(paving["m"], historic.MATERIAL)
        sf = surface.Surface(None)
        self.addCleanup(sf.close)
        sf.add_fuel_pads(streetfront.pad_items(BAYONNE, (0., 0., 12., 12.), "old-town", [paving]))
        y, x = np.mgrid[0.:12., 0.:12.]
        la, lo, _ = BAYONNE.enu_to_geodetic(x, y, 0.)
        painted = sf.paint_ground_pads(np.full(x.shape, surface.DIRT, np.uint8), la, lo)
        self.assertEqual(painted[3, 3], surface.COBBLE)
