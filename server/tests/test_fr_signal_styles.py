import json
from pathlib import Path
import struct
import unittest
from unittest.mock import patch
from xml.etree import ElementTree

import numpy as np
from PIL import Image

import furniture
import navgraph
import roads


ASSETS = (Path(__file__).resolve().parents[2] /
          'mod/beamng_earth/levels/beamng_earth/art/shapes/beamngEarth/fr_signals')
NS = {'m': 'http://www.collada.org/2005/11/COLLADASchema'}


class FrenchSignalStylesTest(unittest.TestCase):
    def test_static_and_active_graph_choose_same_shapes_at_the_same_spots(self):
        nodes = {'center': [0., 0., 0., 4]}
        rows, arms, approaches = [], [], {}
        for fid, unit in zip(('east', 'west', 'north', 'south'), ((1, 0), (-1, 0), (0, 1), (0, -1))):
            end = np.array((*unit, 0.), dtype=float) * 80
            xy = np.array([[0., 0., 0.], end])
            width, cls = (10., 'tertiary') if unit[0] else (6., 'residential')
            spec = roads.Spec(width, 'paved', True, cls, False)
            rows.append((fid, spec, xy, 0.))
            nodes[fid] = [*end, 3]
            arms.append((fid, spec, np.array(unit, dtype=float), xy[0], 0, 80.))
            approaches['center', fid, 0] = (fid, True)
        mapped = np.array([[.1, 0.]])
        box = (-90., -90., 90., 90.)
        lines = [(spec.width / 2, points) for _, spec, points, _ in rows]
        with patch.dict('os.environ', {'BNE_EU_ROAD_DETAILS': 'on'}):
            for signals, expected in ((mapped, ['signal_fr_curve'] * 2 + ['signal_fr_post'] * 2),
                                      (None, ['signal_fr_post'] * 4)):
                with self.subTest(mapped=signals is not None):
                    static = furniture.junction_props(rows, box, country='FR', signals=signals)
                    dynamic, = navgraph._signals({'center': arms}, approaches, nodes, country='FR',
                                                 signals=signals, lines=lines)
                    poses = {(row[0], *row[1:5]) for row in static}
                    self.assertEqual(poses, {(row[11], *row[7:11]) for row in dynamic['app']})
                    self.assertEqual(sorted(group for group, *_ in poses), expected)
                    self.assertEqual({row[6] for row in dynamic['app']}, {0, 1})
            no_mapped_signals = np.empty((0, 2))
            static = furniture.junction_props(rows, box, country='FR', signals=no_mapped_signals)
            dynamic = navgraph._signals({'center': arms}, approaches, nodes, country='FR',
                                        signals=no_mapped_signals, lines=lines)
            self.assertFalse(any(row[0] in furniture.SIGNAL_HEIGHTS for row in static))
            self.assertFalse(any(junction['kind'] == 'signal' for junction in dynamic))

    def test_original_models_have_lods_collision_and_one_palette_per_active_head(self):
        materials = json.loads((ASSETS / 'main.materials.json').read_text())
        lens = materials['bne_fr_signal_active']['Stages'][0]
        self.assertTrue(lens['instanceDiffuse'] and lens['instanceEmissive'])
        for map_name in ('baseColorMap', 'colorPaletteMap', 'emissiveMap'):
            path = ASSETS / Path(lens[map_name]).name
            data = path.read_bytes()
            self.assertEqual(data[:4], b'DDS ')
            self.assertEqual(data[84:88], b'DX10')
            self.assertEqual(struct.unpack_from('<I', data, 128)[0], 98)  # BC7 UNORM
            self.assertEqual(struct.unpack_from('<I', data, 28)[0], 1)    # no cross-lens mip blending
        with Image.open(ASSETS / Path(lens['colorPaletteMap']).name) as palette:
            self.assertEqual([palette.getpixel((x, 8)) for x in (8, 24, 40)],
                             [(255, 0, 0, 255), (0, 255, 0, 255), (0, 0, 255, 255)])
        for style, head_count in (('curve', 2), ('post', 2), ('speed', 1), ('curve_static', 0), ('post_static', 0)):
            with self.subTest(style=style):
                root = ElementTree.parse(ASSETS / f'bne_fr_signal_{style}.dae')
                masters = root.findall('./m:library_geometries/m:geometry', NS)
                self.assertEqual(len(masters), 3)
                for number, geom in enumerate(masters[:2]):
                    uv = next(el for el in geom.findall('.//m:float_array', NS) if el.get('id').endswith('-uv-a'))
                    uv_x = np.fromstring(uv.text, sep=' ')[::2]
                    active = [t for t in geom.findall('.//m:triangles', NS)
                              if t.get('material') == 'bne_fr_signal_active-mat']
                    if not head_count:
                        self.assertEqual(len(active), 0)
                        continue
                    layer, = active
                    self.assertEqual(int(layer.get('count')), head_count * 3 * (8 if number == 0 else 4))
                    indexes = np.fromstring(layer.find('m:p', NS).text, sep=' ', dtype=int)
                    self.assertEqual(set(np.floor(uv_x[indexes] * 4)), {0, 1, 2})


if __name__ == '__main__':
    unittest.main()
