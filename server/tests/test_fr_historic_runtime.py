import unittest
from unittest.mock import patch

import numpy as np

import buildings
import geodesy
import mapgeom
import osmyears


PORTE_DE_FRANCE = np.array([[5.7193317, 45.1936013], [5.7194382, 45.1936679],
                           [5.7195371, 45.1935901], [5.7194322, 45.1935223],
                           [5.7193317, 45.1936013]])


def layer(ids, outlines, **attrs):
    features = mapgeom.build('buildings', np.array(ids), [(mapgeom.POLYGON, [[ring]]) for ring in outlines])
    features.attrs.update({name: np.asarray(values) for name, values in attrs.items()})
    return features


def flat(lat, lon):
    return np.full_like(lat, 220.)


class HistoricTileTest(unittest.TestCase):
    frame = geodesy.EnuFrame(45.1935954, 5.7194348)
    bounds = (-35., -35., 35., 35.)

    def setUp(self):
        switch = patch.object(buildings.francehouses, 'ON', True)
        switch.start()
        self.addCleanup(switch.stop)

    def tile(self, *layers, **kwargs):
        return buildings.tile_buildings(self.frame, *self.bounds, layers, flat, **kwargs)

    def test_named_gate_replaces_stock_outline_in_near_collision_and_far(self):
        neighbour = PORTE_DE_FRANCE + [0.00023, 0.]
        footprints = layer(['gate', 'adjacent', 'duplicate'], [PORTE_DE_FRANCE, neighbour, PORTE_DE_FRANCE],
                           src_record=['w43899570@11', 'w5', 'w6'], height=[21., 8., 27.],
                           src_dataset=['OpenStreetMap'] * 3)
        parts = layer(['gate-part'], [PORTE_DE_FRANCE], building_id=['gate'], height=[14.], min_height=[0.])
        items = self.tile(footprints, footprints, part_layers=[parts])
        self.assertEqual(len(items), 2)
        (gate,), (other,) = ([item for item in items if item[0].fr_historic],
                             [item for item in items if not item[0].fr_historic])
        self.assertEqual(gate[0].height, 21.)
        self.assertEqual(other[0].cls, '')
        near = buildings.build([gate])
        lite = buildings.build([gate], lite=True)
        collision = buildings.collision_mesh([gate])
        skyline, = buildings._sky_mesh(buildings._sky_simplify([gate], copy=True))
        self.assertGreater(len(near[2]), len(lite[2]))
        self.assertLess(len(collision[2]), len(near[2]))
        self.assertEqual(len(buildings.collider_boxes([gate], *self.bounds[:2])), 0)
        np.testing.assert_allclose(lite[0], skyline[0])
        for mesh in (near, lite, collision, skyline):
            self.assertTrue(np.isfinite(mesh[0]).all())

        with patch.object(buildings.francehouses, 'ON', False):
            self.assertFalse(any(spec.fr_historic for spec, _, _ in self.tile(footprints)))

    def test_buildings_on_other_tiles_or_with_unrelated_ids_stay_unmodified(self):
        unrelated = layer(['shop'], [PORTE_DE_FRANCE], src_record=['w1'],
                          name=['Porte de France'], height=[21.], **{'class': ['retail']})
        (stock, _, _), = self.tile(unrelated)
        self.assertIsNone(stock.fr_historic)
        exact = layer(['gate'], [PORTE_DE_FRANCE], src_record=['w43899570'], height=[21.])
        self.assertEqual(buildings.tile_buildings(self.frame, 0.3, -35., 35., 35., [exact], flat), [])
        wrong_location = layer(['gate'], [PORTE_DE_FRANCE + [0.001, 0.]], src_record=['w43899570'], height=[21.])
        (stock, _, _), = buildings.tile_buildings(self.frame, 35., -35., 120., 35., [wrong_location], flat)
        self.assertIsNone(stock.fr_historic)

    @patch('house_regions.profile', return_value='alpine')
    def test_church_era_arrives_from_the_existing_year_lookup(self, _profile):
        corners = np.array([[-15., -8.], [15., -8.], [15., 8.], [-15., 8.], [-15., -8.]])
        lat, lon, _ = self.frame.enu_to_geodetic(*corners.T, 0.)
        footprints = layer(['church'], [np.column_stack((lon, lat))], src_record=['w4123@5'],
                           height=[24.], **{'class': ['church']})

        class Years:
            def years(self):
                return np.array([osmyears.key_of('w4123')], np.uint64), np.array([1298], np.int16)

        (dated, _, _), = self.tile(footprints, years=Years())
        (undated, _, _), = self.tile(footprints)
        self.assertEqual(dated.fr_church_era, 'gothic')
        self.assertEqual(dated.fr_church_top, 24.)
        self.assertIsNone(undated.fr_church_era)

        footprints.attrs['tags'] = np.array(['{"building:architecture":"roman"}'])
        (tagged, _, _), = self.tile(footprints, years=Years())
        self.assertEqual(tagged.fr_church_era, 'romanesque')
