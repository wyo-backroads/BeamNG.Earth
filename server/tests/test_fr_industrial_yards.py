from pathlib import Path
from types import SimpleNamespace
import unittest
from xml.etree import ElementTree

import numpy as np

import areaprops
import fast
import frindustrialyards as yards
import geodesy
import mapgeom
import signplacement
from test_areaprops import FakeMD, flat, rect


FRAME = geodesy.EnuFrame(48.8307, 2.3588)
BOX = (-100., -90., 100., 90.)
SITE = rect(-95., -85., 95., 85.)
WAREHOUSE = rect(-66., -23., 66., 24.)
ROAD = ('service', SimpleNamespace(cls='service', kind='paved', width=7.),
        np.array([[-44., -100., 0.], [-44., 100., 0.]]), None)


def polygon(layer, kind, points, tags='{}'):
    ring = np.asarray([*points, points[0]])
    lat, lon, _ = FRAME.enu_to_geodetic(*ring.T, 0.)
    data = mapgeom.build(layer, np.array([f'{layer}-1']), [(mapgeom.POLYGON, [[np.c_[lon, lat]]])])
    data.attrs.update({'class': np.array([kind]), 'tags': np.array([tags])})
    return data


@unittest.skipUnless(getattr(fast._ef, 'VERSION', 0) >= areaprops.NATIVE, 'earthfast for area placement')
class IndustrialYardsTest(unittest.TestCase):
    def scene(self, *, land='industrial', tags='{}', warehouse=True, parking=None, elev=flat, french=True):
        layers = {'land_use': polygon('land_use', land, SITE, tags)}
        if warehouse:
            layers['buildings'] = polygon('buildings', 'warehouse', WAREHOUSE)
        if parking is not None:
            layers['infrastructure'] = polygon('infrastructure', 'parking', parking)
        surfaces = areaprops.yard_surfaces((), (), (), (), (), ()) if french else None
        return areaprops.tile_rows(FRAME, BOX, FakeMD(**layers), elev, (ROAD,), 'FR' if french else 'BE', keys=['k'],
                                   french_yards=surfaces, obstacles=signplacement.Context((WAREHOUSE,)))

    def test_typed_warehouse_yard_has_varied_equipment_with_clear_lanes(self):
        rows = self.scene()
        self.assertEqual(rows, self.scene())
        self.assertGreaterEqual(len({row[0] for row in rows}), 2)
        self.assertLessEqual(len(rows), yards.TILE_LIMIT)
        roof = signplacement.Context((WAREHOUSE,))
        road = signplacement.pavement([(3.5, ROAD[2])])
        self.assertTrue(all(roof.clear(row[1:3], 4.) and road.clear(row[1:3], 3.) for row in rows))

    def test_skips_undeveloped_abandoned_steep_and_occupied_yards(self):
        self.assertEqual(self.scene(warehouse=False), [])
        self.assertEqual(self.scene(land='commercial'), [])
        self.assertEqual(self.scene(french=False), [])
        self.assertEqual(self.scene(tags='{"abandoned":"yes"}'), [])
        self.assertEqual(self.scene(parking=SITE), [])
        self.assertEqual(self.scene(elev=lambda lat, lon: (lat-FRAME.lat0) * 90_000.), [])

    def test_tile_places_worksite_equipment_on_mapped_construction_land(self):
        rows = self.scene(land='construction', warehouse=False)
        site_props = [row for row in rows if row[0].startswith('fr_site_')]
        self.assertGreaterEqual(len(site_props), 3)
        paved = signplacement.pavement([(3.5, ROAD[2])])
        self.assertTrue(all(paved.clear(row[1:3], 1.25) for row in site_props))

    def test_each_yard_model_has_two_render_levels_and_one_collider(self):
        root = Path(__file__).resolve().parents[2] / 'mod/beamng_earth'
        model_root = root / 'levels/beamng_earth/art/shapes/beamngEarth/fr_industrial_yards'
        lua = (root / 'lua/ge/extensions/beamngEarth/trees.lua').read_text()
        for group, _, _ in yards.MODELS:
            root_node = ElementTree.parse(model_root / f'bne_{group}.dae')
            ns = {'c': 'http://www.collada.org/2005/11/COLLADASchema'}
            self.assertEqual(len(root_node.findall('.//c:geometry', ns)), 3)
            self.assertIn(group, lua)


if __name__ == '__main__':
    unittest.main()
