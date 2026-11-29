"""French toll meshes keep the surveyed traffic openings clear."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import frtolls
import signmesh


class FrenchTollMeshTests(unittest.TestCase):
    def test_canopy_and_booth_keep_both_senses_open(self):
        lanes = (frtolls.Lane(-4.2, 3.15, -1, ('telepeage', 'arrow')),
                 frtolls.Lane(0., 3.2, 1, ('card',)),
                 frtolls.Lane(4.2, 3.15, 1, ('telepeage',)))
        feet = tuple(frtolls.Foot(x, y, .5) for x in (-6.4, 6.4) for y in (-2., 2.))
        pads = (frtolls.Pad(-2.1, 0., .5, 7., .95), frtolls.Pad(2.1, 0., .5, 7., .95),
                frtolls.Pad(0., 0., .5, 7., .95))  # a candidate that would block the centre lane
        m = signmesh.Mesh()
        self.assertTrue(frtolls.draw(m, (0., 0., .5), (0., 1.), lanes, pads, supports=feet, width=15.))
        points = np.asarray(m.p)
        low = points[points[:, 2] < .5 + frtolls.PANEL_CLEARANCE]
        self.assertGreater(len(low), 50)
        for lane in lanes:
            self.assertFalse(np.any(np.abs(low[:, 0] - lane.x) < lane.width / 2 - 1e-8))
        glass = m.materials.index(frtolls.TOLL_MATERIALS['glass'])
        green = m.materials.index(frtolls.TOLL_MATERIALS['green'])
        field = points[np.asarray(m.t)[np.asarray(m.tm) == green]]
        self.assertTrue(np.all(field[:, :, 1] > 4.5))
        self.assertTrue(np.all(np.cross(field[:, 1] - field[:, 0], field[:, 2] - field[:, 0])[:, 1] > 0.))
        self.assertIn(glass, m.tm)
        self.assertIn(signmesh.GLYPH, m.tm)
        self.assertIn(signmesh.GLYPH_WHITE, m.tm)
        self.assertEqual(np.ptp(points[points[:, 2] > 6.5, 0]), 15.)

    def test_unsafe_or_missing_supports_leave_mesh_untouched(self):
        lanes = (frtolls.Lane(0., 3.20, 1, ('card',)),)
        m = signmesh.Mesh()
        feet = (frtolls.Foot(0., 0., 0.), frtolls.Foot(3.1, 0., 0.))
        self.assertFalse(frtolls.draw(m, (0., 0., 0.), (0., 1.), lanes, supports=feet))
        self.assertFalse(frtolls.draw_advance(m, (0., 0., 0.), (0., 1.), lanes, supports=feet))
        self.assertEqual(m.p, [])

    def test_mapped_canopy_keeps_only_its_lane_equipment(self):
        lanes = (frtolls.Lane(-2.45, 3.1, 1, ('arrow',)), frtolls.Lane(2.45, 3.1, 1, ('arrow',)))
        pads = (frtolls.Pad(0., 0., 0., 6., 1.4),)
        m = signmesh.Mesh()
        self.assertTrue(frtolls.draw(m, (0., 0., 0.), (0., 1.), lanes, pads, width=11.,
                                     existing_roof=True, name='PÉAGE'))
        self.assertNotIn(m.materials.index(frtolls.TOLL_MATERIALS['roof']), m.tm)
        for key in ('glass', 'green'):
            self.assertIn(m.materials.index(frtolls.TOLL_MATERIALS[key]), m.tm)
        self.assertIn(signmesh.GLYPH_WHITE, m.tm)
        # The modular booth stays. A new roof, edge posts, and footings would reach outside the lanes.
        self.assertLess(np.max(np.abs(np.asarray(m.p)[:, 0])), 4.)

    def test_wide_advance_is_batched_and_can_be_serialized(self):
        options = (('car', 'left'), ('telepeage', 'card', 'cash', 'down'), ('truck', 'right'))
        lanes = tuple(frtolls.Lane(i * 3.9 - 23.4, 3.4, 1, options[i % len(options)]) for i in range(13))
        feet = (frtolls.Foot(-26., 0., 0.), frtolls.Foot(26., 0., 0.))
        m = signmesh.Mesh((0., 1., 0.))
        self.assertTrue(frtolls.draw_advance(m, (0., 5., 0.), (1., 0.), lanes, supports=feet, name='PÉAGE'))
        self.assertLess(len(m.p), 12000)
        self.assertLessEqual(len(set(m.tm)), 10)
        self.assertIn(signmesh.GLYPH_WHITE, m.tm)
        amber = m.materials.index(frtolls.TOLL_MATERIALS['amber'])
        field = np.asarray(m.p)[np.asarray(m.t)[np.asarray(m.tm) == amber]]
        self.assertTrue(np.all(field[:, :, 0] < -.15))
        self.assertTrue(np.all(np.cross(field[:, 1] - field[:, 0], field[:, 2] - field[:, 0])[:, 0] < 0.))
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / 'tolls.cdae'
            self.assertTrue(m.write(output))
            self.assertGreater(output.stat().st_size, 0)

    def test_materials_loaded_by_the_regional_sign_mesh(self):
        root = Path(__file__).resolve().parents[2]
        path = root / 'mod/beamng_earth/levels/beamng_earth/art/shapes/beamngEarth/regional_signs/main.materials.json'
        materials = json.loads(path.read_text())
        for name in frtolls.TOLL_MATERIALS.values():
            self.assertEqual(materials[name]['mapTo'], name)
        self.assertEqual(len({value['persistentId'] for value in materials.values()}), len(materials))
