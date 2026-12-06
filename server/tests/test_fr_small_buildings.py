"""The French footprint cutoff applies before render and physics meshes split."""
import unittest
from unittest.mock import patch

import numpy as np

import buildings
import geodesy
import mapgeom


def footprint(frame, lon, lat, width, depth):
    x, y, _ = frame.geodetic_to_enu(lat, lon, 0.)
    corners = np.array([[0., 0.], [width, 0.], [width, depth], [0., depth], [0., 0.]]) + (x, y)
    lat, lon, _ = frame.enu_to_geodetic(*corners.T, 0.)
    return (mapgeom.POLYGON, [[np.column_stack((lon, lat))]])


def layer(frame, outlines, theme="buildings", **columns):
    ids = np.array([f"{theme}-{i}" for i in range(len(outlines))])
    features = mapgeom.build(theme, ids, [footprint(frame, *coords) for coords in outlines])
    features.attrs.update({key: np.asarray(values) for key, values in columns.items()})
    return features


def items(frame, outlines, *, parts=(), min_size=None, free=()):
    return buildings.tile_buildings(frame, -3000., -3000., 3000., 3000., [outlines],
                                    lambda lat, lon: np.full_like(lat, 450.),
                                    part_layers=parts, min_size=min_size, structures=({}, free))


class FrenchSmallBuildingsTest(unittest.TestCase):
    def test_tiny_mapped_and_inferred_buildings_are_omitted_across_france(self):
        for lat, lon in ((46.16008, 5.65294), (48.4, -4.48), (42.698, 9.449)):
            with self.subTest(lat=lat, lon=lon), patch.object(buildings.francehouses, "ON", False):
                frame = geodesy.EnuFrame(lat, lon)
                outlines = layer(frame, [(lon, lat, 4., 5.), (lon + .0004, lat, 5., 6.),
                                         (lon + .0008, lat, 9., 10.)],
                                 src_dataset=["OpenStreetMap", "Microsoft ML Buildings", "OpenStreetMap"],
                                 height=[13., 13., 13.], **{"class": ["shed", "", "house"]})
                for min_size in (None, (10., 100.)):
                    (item,) = items(frame, outlines, min_size=min_size)
                    self.assertAlmostEqual(buildings._area2(item[0].ring) / 2, 90., delta=.2)
                    for mesh in (buildings.build([item]), buildings.build([item], lite=True),
                                 buildings.collision_mesh([item]), *buildings._sky_mesh([item])):
                        self.assertGreater(np.asarray(mesh[0])[:, 0].min() - 3000., 30.)

    def test_country_is_taken_from_each_footprint_in_a_border_tile(self):
        frame = geodesy.EnuFrame(47.578, 7.585)
        outlines = layer(frame, [(7.577, 47.594, 4., 5.), (7.590, 47.560, 4., 5.)],
                         height=[8., 8.], **{"class": ["shed", "shed"]})
        (item,) = items(frame, outlines)
        self.assertFalse(item[0].fr_materials)

    def test_tiny_parent_is_omitted_without_removing_details_on_larger_buildings(self):
        lat, lon = 46.16008, 5.65294
        frame = geodesy.EnuFrame(lat, lon)
        outlines = layer(frame, [(lon, lat, 4., 5.), (lon + .0008, lat, 10., 10.)],
                         height=[9., 9.], **{"class": ["house", "house"]})
        parts = layer(frame, [(lon, lat, 4., 5.), (lon + .0008, lat, 10., 10.),
                              (lon + .00083, lat, 3., 3.)], theme="building_parts",
                      building_id=["buildings-0", "buildings-1", "buildings-1"],
                      height=[9., 9., 13.], min_height=[0., 0., 9.])
        result = items(frame, outlines, parts=[parts])
        self.assertEqual(len(result), 2)
        self.assertEqual(sorted(round(buildings._area2(spec.ring) / 2) for spec, _, _ in result), [9, 100])

    def test_chimney_stays_when_the_only_building_is_omitted(self):
        lat, lon = 46.16008, 5.65294
        frame = geodesy.EnuFrame(lat, lon)
        outlines = layer(frame, [(lon, lat, 4., 5.)], height=[6.], **{"class": ["shed"]})
        self.assertEqual(items(frame, outlines), [])
        (item,) = items(frame, outlines, free=[(40., 40., 4., 35., "chimney")])
        self.assertEqual(item[0].cls, "chimney")
