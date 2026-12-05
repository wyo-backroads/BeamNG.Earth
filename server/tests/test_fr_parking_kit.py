import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest import mock
from xml.etree import ElementTree as ET

import numpy as np

import frparkingkit as kit
import furniture
import geodesy
import mapgeom
import signmesh
import signplacement


ROOT = Path(__file__).resolve().parents[2]
FRAME = geodesy.EnuFrame(48.8444, 2.2994)
BOX = (-20., -20., 80., 80.)


def features(rows):
    attrs = {'class': [], 'tags': [], 'src_record': []}
    points = []
    for i, (cls, tag, point) in enumerate(rows):
        lat, lon, _ = FRAME.enu_to_geodetic(*point, 0.)
        attrs['class'].append(cls)
        attrs['tags'].append(json.dumps(tag))
        attrs['src_record'].append(f'n{i + 1}@3')
        points.append((lon, lat))
    n = len(points)
    parts = np.arange(n + 1, dtype=np.int64)
    return mapgeom.Features('infrastructure', np.asarray(attrs['src_record']), np.ones(n, np.uint8),
                            parts, parts, parts, np.asarray(points), attrs={k: np.asarray(v) for k, v in attrs.items()})


def road():
    spec = SimpleNamespace(width=6., cls='residential', kind='paved', link=False, oneway=False, dir=1)
    return [('r', spec, np.array([[-50., 0., 16.], [100., 0., 16.]]), None)]


class FrenchParkingKitTest(unittest.TestCase):
    def test_source_variants_and_meters_use_only_explicit_tags(self):
        f = features([('vending_machine', {'vending': 'parking_tickets'}, (0., 4.)),
                      ('vending_machine', {'vending': 'public_transport_tickets'}, (8., 4.)),
                      ('vending_machine', {'vending': 'parking_tickets', 'indoor': 'yes'}, (16., 4.)),
                      ('parking_space', {'parking_space': 'disabled', 'wheelchair': 'yes'}, (24., 3.)),
                      ('parking_space', {'parking_space': 'reserved'}, (30., 4.)),
                      ('parking_entrance', {'access': 'visitors'}, (36., 4.)),
                      ('parking_entrance', {'access': 'private'}, (44., 4.)),
                      ('parking_entrance', {'fee': 'yes', 'parking': 'underground'}, (51., 4.)),
                      ('parking', {'parking': 'street_side', 'parking:disc': 'yes'}, (59., 4.)),
                      ('parking_entrance', {}, (66., 4.)),
                      ('parking', {'fee': 'yes'}, (71., 4.))])
        rows = kit.mapped(FRAME, [f, f])
        self.assertEqual(rows, kit.mapped(FRAME, [f]))
        self.assertEqual({r.ident: r.kind for r in rows},
                         {'n1': kit.METER, 'n4': kit.DISABLED, 'n5': kit.RESERVED, 'n6': kit.VISITORS,
                          'n8': kit.PAID, 'n9': kit.DISK, 'n10': kit.PLAIN})

    def test_build_uses_road_side_clearance_and_owns_shifted_props_once(self):
        src = [kit.Source('meter', (2., 4.), kit.METER),
               kit.Source('bay', (19., 3.1), kit.DISABLED),
               kit.Source('ticket sign', (40., 5.), kit.PAID)]
        ground = lambda xy: np.full(len(xy), 16.)
        args = dict(ground=ground, country_at=lambda *_: 'FR')
        meters, mesh, records = kit.build(FRAME, BOX, src, road(), **args)
        self.assertEqual(len(meters), 1)
        self.assertEqual(meters[0][:4], [kit.METER, 2., 4., 16.])
        self.assertEqual({r['code'] for r in records}, {kit.METER, kit.DISABLED, kit.PAID})
        self.assertTrue(mesh.t)
        used = set(mesh.tm)
        self.assertTrue({signmesh.BLUE, signmesh.print_ink(signmesh.GLYPH_WHITE)} <= used)
        other_boxes = [(-20., -20., 80., 3.4), (-20., 3.4, 80., 80.)]
        seen = [r['id'] for box in other_boxes for r in kit.build(FRAME, box, src, road(), **args)[2]]
        self.assertCountEqual(seen, [row.ident for row in src])
        building = signplacement.Context([[(1., 4.5), (3., 4.5), (3., 8.), (1., 8.)]])
        rows, *_ = kit.build(FRAME, BOX, src, road(), obstacles=building, **args)
        self.assertEqual(rows, [])
        existing = [{'code': 'C1C', 'pos': [40., 6., 16.]}]
        self.assertEqual(len(kit.build(FRAME, BOX, src, road(), records=existing, **args)[2]), 2)

    def test_parking_source_reuses_signal_infra_fetch(self):
        data = mock.Mock()
        data.cell.return_value.layers = {'infrastructure': features(
            [('vending_machine', {'vending': 'parking_tickets'}, (11., 4.))])}
        result = []
        furniture.signals_for(data, FRAME, [(12, 64, 64)], parking_kit_out=result)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].kind, kit.METER)
        data.cell.assert_called_once()

    def test_packaged_meter_matches_lod_material_and_prop_catalog(self):
        mod = ROOT / 'mod/beamng_earth'
        folder = mod / 'levels/beamng_earth/art/shapes/beamngEarth/fr_urban_furniture'
        asset = ET.parse(folder / 'bne_fr_parking_meter.dae')
        ns = {'c': 'http://www.collada.org/2005/11/COLLADASchema'}
        materials = json.loads((folder / 'parking_meter.materials.json').read_text())
        self.assertEqual({m.get('name') for m in asset.findall('.//c:material', ns)}, set(materials))
        counts = [sum(int(t.get('count')) for t in g.findall('.//c:triangles', ns))
                  for g in asset.findall('.//c:geometry', ns)]
        self.assertEqual(len(counts), 3)
        self.assertGreater(counts[0], counts[1])
        self.assertLess(counts[0], 460)
        catalog = mod / 'lua/ge/extensions/beamngEarth/trees.lua'
        text = catalog.read_text()
        self.assertIn('fr_parking_meter = 1.45', text)
        self.assertIn("FR_URBAN_FURNITURE .. '/parking_meter.materials.json'", text)


if __name__ == '__main__':
    unittest.main()
