import unittest
from unittest.mock import patch

import numpy as np

import buildings
import frcastleruins
import frlandmarkbuildings
import geodesy
import mapgeom


def rectangle(half_length, half_width):
    return np.array([[-half_length, -half_width], [half_length, -half_width],
                     [half_length, half_width], [-half_length, half_width]])


class FrenchLandmarkFamiliesTest(unittest.TestCase):
    def setUp(self):
        for mock in (patch.object(buildings.francehouses, 'ON', True),
                     patch('house_regions.profile', return_value='normandy')):
            mock.start()
            self.addCleanup(mock.stop)

    def test_large_named_church_accepts_surveyed_eaves_and_ordinary_churches_keep_their_style(self):
        where = dict(lat=49.6023, lon=.4179)
        large = buildings.plan(rectangle(24., 8.), {
            'name': 'Église Saint-Martin', 'class': 'religious', 'architecture': 'gothic',
            'roof_shape': 'hipped', 'height': 11.8, 'height_src': 'ign_bdtopo_eave', 'seed_id': 'parish',
        }, **where)
        self.assertEqual(large.fr_landmark[0], 'parish_spire')
        self.assertAlmostEqual(large.height, 11.8)
        self.assertGreater(large.fr_landmark[1], large.height + 7.)
        near, = buildings.build_parts([(large, -1., 0.)], with_lod=True)
        for mesh in (near, near[6], buildings.collision_mesh([(large, -1., 0.)])):
            self.assertAlmostEqual(mesh[0][:, 2].max(), large.fr_landmark[1], places=4)
        village = buildings.plan(rectangle(16., 8.), {'class': 'church'}, **where)
        self.assertEqual(village.fr_church, 'normandy')
        self.assertIsNone(village.fr_landmark)

    def test_ruin_requires_evidence_of_a_castle(self):
        kind = frlandmarkbuildings.kind
        self.assertEqual(kind({'building': 'ruins', 'historic': 'castle'}), 'castle_ruin')
        self.assertEqual(kind({'ruins:building': 'castle'}), 'castle_ruin')
        self.assertEqual(kind({'name': 'Vestiges du Château de Test'}), 'castle_ruin')
        self.assertIsNone(kind({'name': 'Château d’Eau', 'building': 'ruins'}))
        self.assertIsNone(kind({'name': 'Château de Test', 'historic': 'ruins'}))
        self.assertIsNone(kind({'name': 'Ruines du Château', 'class': 'restaurant'}))
        self.assertEqual(kind({'building': 'castle', 'ruins': 'no'}), 'fort')

    def test_ruin_courtyard_and_wall_grade_survive_every_render_path(self):
        # Evidence and name as received for the Overture footprint w575612444.
        centre = (45.32247416, 5.2792635)
        frame = geodesy.EnuFrame(*centre)
        self.assertTrue(frcastleruins.catalogue_evidence('Château de Bressieux', None, *centre))
        self.assertFalse(frcastleruins.catalogue_evidence('Château de Bressieux', None, 45.328, centre[1]))
        self.assertFalse(frcastleruins.catalogue_evidence('Auberge du Château', None, *centre))
        restored = buildings.plan(rectangle(26., 14.), {'name': 'Château de Bressieux', 'ruins': 'no'},
                                  lat=centre[0], lon=centre[1])
        self.assertIsNone(restored.fr_ruin)
        loops = []
        for unclosed in (rectangle(26., 14.), rectangle(21., 10.)):
            loop = np.vstack((unclosed, unclosed[0]))
            lat, lon, _ = frame.enu_to_geodetic(*loop.T, 0.)
            loops.append(np.column_stack((lon, lat)))
        layer = mapgeom.build('buildings', np.array(['castle']), [(mapgeom.POLYGON, [loops])])
        layer.attrs.update({'class': np.array(['']), 'name': np.array(['Château de Bressieux']),
                            'src_record': np.array(['w575612444@4']), 'src_dataset': np.array(['OpenStreetMap'])})
        slope = lambda lat, _: 100. + 15000.*(lat-centre[0])
        items = buildings.tile_buildings(frame, -50, -32, 50, 32, [layer], slope, structures=({}, []))
        self.assertEqual(len(items), 1)
        spec, _, _ = items[0]
        ruin = spec.fr_ruin
        self.assertIsNotNone(ruin)
        self.assertEqual(len(ruin.walls), 2)
        self.assertGreater(float(np.ptp(ruin.ground)), 2.)
        self.assertGreater(float(np.ptp(ruin.crest)), 2.)
        top = float(np.max(ruin.ground+ruin.crest))
        near, = buildings.build_parts(items, with_lod=True)
        for mesh in (near, near[6], buildings.collision_mesh(items)):
            self.assertTrue(np.isfinite(mesh[0]).all())
            self.assertAlmostEqual(mesh[0][:, 2].max(), top, places=4)
            self.assertLess(len(mesh[2]), 250)
            centres = mesh[0][mesh[2]].mean(axis=1)
            self.assertFalse(((abs(centres[:, 0]-50.) < 20.) & (abs(centres[:, 1]-32.) < 9.)).any())


if __name__ == '__main__':
    unittest.main()
