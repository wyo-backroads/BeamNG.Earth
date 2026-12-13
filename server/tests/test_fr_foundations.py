"""Actual terrain post, collision lattice and cross-tile ground for industrial DSM spikes."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import blockworker
import geodesy
import heightmap
import mapgeom
import sportsgrade


class Footings(unittest.TestCase):
    def setUp(self):
        gate = patch("frsurfaces.frame_in_france", return_value=True)
        gate.start()
        self.addCleanup(gate.stop)
        self.frame = geodesy.EnuFrame(48., 2.)
        self.ring = np.array([[-61., -38.], [61., -38.], [61., 38.], [-61., 38.], [-61., -38.]])
        self.layers = {}
        self.md = SimpleNamespace(cell=lambda k, layers, kind: SimpleNamespace(
            layers={name: self.layers.get(name) for name in layers}))
        self.dem = SimpleNamespace(sample=lambda lat, lon, zoom: self.ground(lat, lon))
        self.bounds = (-128., -128., 128., 128.)
        self.layer("warehouse")

    def layer(self, cls, key="buildings", **attrs):
        lat, lon, _ = self.frame.enu_to_geodetic(*self.ring.T, 0.)
        f = mapgeom.build(key, ["shell"], [(mapgeom.POLYGON, [[np.c_[lon, lat]]])])
        f.attrs = {k: np.array([v]) for k, v in dict(attrs, **{"class": cls, "src_record": "w11@2"}).items()}
        self.layers[key] = f

    def ground(self, lat, lon):
        x, y, _ = self.frame.geodetic_to_enu(lat, lon, 0.)
        # A partial roof return inside the walls and a separate containment bank.
        return 6. + 14. * ((x >= -59.) & (x < 2.) & (abs(y) < 37.)) + 3. * (abs(y - 50.) < 1.5)

    def test_partial_roof_is_removed_from_physics_block_and_replay(self):
        import json
        size = 256
        info, post = blockworker._terrain_sports(self.md, self.dem, self.frame, 0., 0., size)
        self.assertIsNotNone(post)
        raw = heightmap.grid_u(self.frame, self.ground, size=size)
        flat = post(raw.copy(), {})
        records = json.loads(json.dumps(info["sportPads"]))
        replay = sportsgrade.Grade(self.frame, records)
        np.testing.assert_array_equal(flat, replay.grid(raw.copy(), 0., 0.))
        drawn = heightmap.grid_u(self.frame, replay.wrap(self.ground), size=size)
        np.testing.assert_array_equal(heightmap.quantise(flat, 1 / 128.), heightmap.quantise(drawn, 1 / 128.))
        x, y = np.meshgrid(*heightmap.sample_coords(0., 0., size))
        self.assertLess(flat[(abs(x) < 61.) & (abs(y) < 38.)].max(), 6.01)
        np.testing.assert_array_equal(flat[y >= 45.], raw[y >= 45.])

    def test_tank_crosses_tile_and_duplicate_sources_share_one_pad(self):
        self.layer("storage_tank")
        self.layer("storage_tank", "infrastructure")
        for x in (-50., 50.):
            lat, lon, _ = self.frame.enu_to_geodetic(x, 0., 0.)
            frame = geodesy.EnuFrame(lat, lon)
            info, _ = blockworker._terrain_sports(self.md, self.dem, frame, 0., 0., 64)
            self.assertEqual(len(info.get("sportPads", ())), 1)
            self.assertEqual(info["sportPads"][0][1], 6.)

    def test_preserve_underground_elevated_and_hillside(self):
        for attrs in ({"is_underground": True}, {"min_height": 3.}, {"level": -1}):
            self.layer("warehouse", **attrs)
            self.assertIsNone(blockworker._terrain_sports(self.md, self.dem, self.frame, 0., 0., 256)[1])
        self.layer("warehouse")
        self.ground = lambda lat, lon: 60. + self.frame.geodetic_to_enu(lat, lon, 0.)[0] * .14
        self.assertIsNone(blockworker._terrain_sports(self.md, self.dem, self.frame, 0., 0., 256)[1])

    def test_exterior_level_and_rendered_building_agree_on_false_cliff(self):
        import buildings
        import cliffrocks
        import frfoundations
        self.ground = lambda lat, lon: self._roof(lat, lon)
        corrected = frfoundations.wrap(self.md, self.dem, self.frame, self.bounds, self.ground)
        items = buildings.tile_buildings(self.frame, *self.bounds, [self.layers["buildings"]], corrected)
        self.assertEqual(len(items), 1)
        self.assertLess(items[0][2] - items[0][1], .01)
        for mesh in (buildings.build_parts(items)[0], buildings.collision_mesh(items)):
            self.assertTrue(len(mesh[2]))
            self.assertLess(np.min(mesh[0][:, 2]), 6.)
            self.assertGreater(np.max(mesh[0][:, 2]), 7.)
        x, y = np.meshgrid(np.arange(-100., 101., 4.), np.arange(-100., 101., 4.))
        lat, lon, _ = self.frame.enu_to_geodetic(x, y, 0.)
        cover = np.full(x.shape, 30, np.uint8)
        self.assertTrue(cliffrocks.qualifying_cells(self.ground(lat, lon), cover).any())
        self.assertFalse(cliffrocks.qualifying_cells(corrected(lat, lon), cover).any())

    def _roof(self, lat, lon):
        x, y, _ = self.frame.geodetic_to_enu(lat, lon, 0.)
        return 6. + 20. * ((abs(x) < 59.) & (abs(y) < 36.))

    def test_transport_crossing_blocks_pad_and_close_driveway_limits_its_extent(self):
        import frfoundations
        for y, expected in ((0., 0), (43., 1)):
            path = np.array([[-99., y], [99., y]])
            with patch("sportsgrade._pavement", return_value=[(2.5, path)]):
                records = frfoundations.mapped(self.md, self.dem, self.frame, self.bounds)
            self.assertEqual(len(records), expected)
            if records:
                self.assertLess(records[0][2] + records[0][4], 2.5)

    def test_water_tower_shaft_only_corrects_raised_ground_structure(self):
        import frfoundations
        self.layers.clear()
        tower = mapgeom.build("infrastructure", ["tank"], [(mapgeom.POINT, [[np.array([[2., 48.]])]])])
        tower.attrs = {"class": np.array(["water_tower"]), "height": np.array([42.])}
        self.layers["infrastructure"] = tower

        def roof(lat, lon):
            x, y, _ = self.frame.geodetic_to_enu(lat, lon, 0.)
            return 125. + 40. * (x*x + y*y < 22.)
        self.ground = roof
        with patch("worldprops._french_water", return_value=True):
            pads = frfoundations.mapped(self.md, self.dem, self.frame, self.bounds)
            self.assertEqual([p[1] for p in pads], [125.])
            tower.attrs["tags"] = np.array(['{"location":"rooftop"}'])
            self.assertFalse(frfoundations.mapped(self.md, self.dem, self.frame, self.bounds))

    def test_outside_france_skips_lookup_and_preserves_ground(self):
        import frfoundations
        with patch("frsurfaces.frame_in_france", return_value=False):
            elev = self.ground
            self.assertIs(frfoundations.wrap(object(), object(), self.frame, self.bounds, elev), elev)
            self.assertEqual(frfoundations.cache_parts(self.frame, self.bounds), ())
