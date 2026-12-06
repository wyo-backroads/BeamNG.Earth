import unittest
from unittest.mock import patch

import numpy as np

import buildings
import frfourviere
import geodesy
import mapgeom


def rectangle(x, y, half_length, half_width):
    return np.array([[-half_length, -half_width], [half_length, -half_width],
                     [half_length, half_width], [-half_length, half_width]]) + (x, y)


class FourviereRuntimeTest(unittest.TestCase):
    def setUp(self):
        self.frame = geodesy.EnuFrame(*frfourviere.SITE)
        self.main = rectangle(0., 0., 37.5, 14.)
        self.towers = [rectangle(x, y, 4., 4.) for x, y, _ in
                       (self.frame.geodetic_to_enu(lat, lon, 0.) for _, lat, lon, _ in frfourviere.TOWERS)]
        self.annex = rectangle(-3., -29., 10., 7.)
        x, y, _ = self.frame.geodetic_to_enu(45.7623409, 4.8219922, 0.)
        self.steps = rectangle(x, y, 1.4, 2.6)
        french = patch.object(buildings.francehouses, 'ON', True)
        french.start()
        self.addCleanup(french.stop)

    def layer(self, layer, ids, rings, **attrs):
        shapes = []
        for ring in rings:
            closed = np.vstack((ring, ring[0]))
            lat, lon, _ = self.frame.enu_to_geodetic(*closed.T, 0.)
            shapes.append((mapgeom.POLYGON, [[np.column_stack((lon, lat))]]))
        result = mapgeom.build(layer, np.array(ids), shapes)
        result.attrs.update({key: np.array(values) for key, values in attrs.items()})
        return result

    def outlines(self, main_way=frfourviere.MAIN_WAY, entrance_way=frfourviere.ENTRANCE_WAY):
        kiosk = rectangle(-59., 23., 3.5, 3.5)
        separate = rectangle(-50., -24., 3.5, 3.5)
        return self.layer('buildings', ['basilica', 'force', 'justice', 'prudence', 'temperance', 'annex', 'steps',
                                        'kiosk', 'outbuilding'],
                          [self.main, *self.towers, self.annex, self.steps, kiosk, separate],
                          src_record=[main_way+'@40', *(x[0]+'@4' for x in frfourviere.TOWERS),
                                      'w60752859@9', entrance_way+'@5', 'w125690872@5', 'w99998@1'],
                          name=['Basilique Notre-Dame de Fourvière', '', '', '', '',
                                'Chapelle Saint-Thomas', 'Basilique Notre-Dame de Fourvière',
                                'Information', 'Basilique Notre-Dame de Fourvière'],
                          **{'class': ['church', 'tower', 'tower', 'tower', 'tower', 'chapel', 'cathedral',
                                       'kiosk', 'cathedral'],
                             'height': [25., 38., 38., 40., 40., 13., 2.5, 4.5, 2.5]})

    def build(self, bounds, outlines, parts=None, **kwargs):
        def ground(lat, lon):
            return 292. - 8000. * (lon - self.frame.lon0)

        return buildings.tile_buildings(self.frame, *bounds, outlines, ground,
                                        part_layers=parts or (), structures=({}, []), **kwargs)

    def test_one_owner_ignores_paired_generic_parts_and_keeps_annexes(self):
        outlines = self.outlines()
        parts = self.layer('building_parts', ['nave', 'tower'], [self.main, self.towers[0]],
                           building_id=['basilica', 'force'], height=[24., 38.], min_height=[0., 0.])
        east = self.build((-5., -55., 56., 43.), [outlines, outlines], [parts])
        west = self.build((-62., -55., -5., 43.), [outlines], [parts])
        self.assertEqual(len(east + west), 4)
        self.assertEqual(len(west), 2)
        (landmark,) = [item for item in east if item[0].fr_fourviere is not None]
        self.assertTrue(all(item[0].fr_fourviere is None for item in west))
        spec, gmin, gmax = landmark
        self.assertEqual(spec.cls, buildings.landmarks.LANDMARK)
        self.assertEqual(spec.height, 40.)
        self.assertGreater(gmax - gmin, 6.)
        self.assertAlmostEqual(np.dot(spec.fr_fourviere.west, spec.fr_fourviere.north), 0., places=10)
        self.assertLess(spec.fr_fourviere.west[0], -.98)
        self.assertEqual([tower[2] for tower in spec.fr_fourviere.towers], [38., 38., 40., 40.])
        simplified, = buildings._sky_simplify([landmark], copy=True)
        np.testing.assert_array_equal(simplified[0].ring, spec.ring)

    def test_name_fallback_only_covers_the_low_entrance_between_the_stairs(self):
        items = self.build((-65., -55., 60., 50.), [self.outlines(main_way='w99999', entrance_way='w12345')])
        self.assertEqual(len(items), 4)
        self.assertEqual(sum(item[0].fr_fourviere is not None for item in items), 1)
        self.assertEqual(sum(item[0].cls == 'cathedral' for item in items), 1)

    def test_partial_layer_keeps_standalone_tower(self):
        way, _, _, height = frfourviere.TOWERS[0]
        tower = self.layer('buildings', ['one_tower'], [self.towers[0]], src_record=[way+'@4'], height=[height],
                           **{'class': ['tower']})
        (item,) = self.build((-60., -55., 60., 50.), [tower])
        self.assertIsNone(item[0].fr_fourviere)

    def test_stock_mode_keeps_mapped_features_above_the_france_cutoff(self):
        with patch.object(buildings.francehouses, 'ON', False):
            items = self.build((-60., -55., 60., 50.), [self.outlines()])
        self.assertEqual(len(items), 8)
        self.assertTrue(all(item[0].fr_fourviere is None for item in items))

    def test_theatre_excludes_only_the_two_reported_footprint_revisions(self):
        self.frame = geodesy.EnuFrame(*frfourviere.THEATRE)
        theatre = self.layer('buildings', ['garden-a', 'garden-b', 'shed', 'new-survey'],
                             [rectangle(-72., 24., 3., 4.), rectangle(-33., 39., 3.5, 3.5),
                              rectangle(-16., 67., 3.5, 3.5), rectangle(-37., 52., 3.5, 3.5)],
                             src_record=['w125690879@2', 'w125690824@2', 'w125690979@1', 'w125690824@3'],
                             height=[13.6, 7.3, 2.6, 3.])
        bounds = (-90., -8., 12., 80.)
        self.assertEqual(len(self.build(bounds, [theatre])), 2)
        with patch.object(buildings.francehouses, 'ON', False):
            self.assertEqual(len(self.build(bounds, [theatre])), 4)
