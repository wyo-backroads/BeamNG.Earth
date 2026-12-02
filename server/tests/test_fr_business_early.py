"""Advertise only verified walls of the visual French storefront mesh."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import blockworker
import buildings
import geotiles
import roads
from test_buildings import rect


class EarlyStorefrontTest(unittest.TestCase):
    def setUp(self):
        self.tile = geotiles.geobox(66210, 43902)
        self.spec = buildings.plan(rect(15., 14., 18., 12.), {'class': 'restaurant'}, 0, 50.959, 1.85)
        self.spec.street, self.spec.sign = (0,), None

    def test_only_actual_safe_wall_spaces_are_advertised(self):
        x0, y0 = self.tile.box[:2]
        spec = self.spec
        expected = [*buildings.drawn_ring(spec)[0] + [x0, y0], *buildings.drawn_ring(spec)[1] + [x0, y0]]
        row, = buildings.storefront_faces([(spec, 3., 3.25)], x0, y0)
        np.testing.assert_allclose(row[:4], expected, atol=.001)
        self.assertAlmostEqual(row[4], 6.10, 3)
        self.assertEqual(buildings.storefront_faces([(spec, 3., 4.2)], x0, y0), [])
        spec.min_h = 1.5
        self.assertEqual(buildings.storefront_faces([(spec, 3., 3.25)], x0, y0), [])

    def test_old_cached_legacy_and_native_serialization(self):
        items = [(self.spec, 3., 3.25)]
        tile = self.tile
        with patch('franceroads.ON', True), patch('streetfront.country_at_tile', return_value='FR'):
            bld, _ = buildings.road_tile(tile.frame, tile, None, None, None, items=items, custom=[], entries=[], radii=[])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            roads.write_tile(directory, '/v', 1, tile, None, [], bld=bld[:3])
            cached = json.loads((path / f'roads_1_{tile}_None.json').read_text())
            self.assertIn('bld', cached)
            self.assertNotIn('storefrontFaces', cached)
            payload = SimpleNamespace(chunks=[], ctx=None, walks_raw=[], dmesh=None, bld=bld, props=[],
                                      wires=None, park=None, tmesh=None, fuel=None, rmesh=None,
                                      guardrail_rows=None, garage_sound=(), wells=())
            blockworker._write_geo_content(directory, '/v', tile, payload)
            stored = json.loads((path / f'rg_{tile.key}.json').read_text())
            self.assertEqual(stored['storefrontFaces'], bld[3])
            self.assertIn('bldcol', stored)
            self.assertIn('bld', stored)


if __name__ == '__main__':
    unittest.main()
