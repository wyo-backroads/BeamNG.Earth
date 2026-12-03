import unittest
from unittest.mock import patch

import numpy as np

import buildings
from frchurchprofiles import STYLES, construction_period, era_from, for_region
import geodesy
import mapgeom


class FrenchChurchEraTest(unittest.TestCase):
    def test_exact_year_iso_date_and_source_years_are_supported(self):
        for tag, period, era in (
            ({'start_date': '1082'}, (1082, 1082), 'romanesque'),
            ({'construction:date': '1270-05-23'}, (1270, 1270), 'gothic'),
            ({'construction_date': '1542-07'}, (1542, 1542), 'renaissance'),
            ({'_year': np.nan, '_osm_year': np.int16(1690)}, (1690, 1690), 'baroque'),
            ({'_year': np.nan, '_osm_year': None, '_bdtopo_year': np.float32(1690)}, (1690, 1690), 'baroque'),
            ({'_osm_year': 1250, '_bdtopo_year': 1680}, (1250, 1250), 'gothic'),
            ({'_year': 1781}, (1781, 1781), 'neoclassical'),
            ({'start_date': '1880', '_osm_year': 1300}, (1880, 1880), 'revival'),
            ({'start_date': '1996-02-29'}, (1996, 1996), None),
        ):
            with self.subTest(tag=tag):
                self.assertEqual(construction_period(tag), period)
                self.assertEqual(era_from(tag), era)

    def test_uncertain_dates_only_choose_an_era_when_its_whole_period_agrees(self):
        for text, period, era in (
            ('C13', (1201, 1300), 'gothic'),
            ('fin du XIIe siècle', (1167, 1200), 'gothic'),
            ('C12', (1101, 1200), None),
            ('1450s', (1450, 1459), 'gothic'),
            ('1170-1190', (1170, 1190), 'gothic'),
            ('1470..1530', (1470, 1530), None),
            ('~1150', (1140, 1160), None),
            ('vers 1660', (1650, 1670), 'baroque'),
            ('before 1500', (500, 1499), None),
            ('>=1950', (1950, 2100), None),
        ):
            with self.subTest(date=text):
                attrs = {'start_date': text}
                self.assertEqual(construction_period(attrs), period)
                self.assertEqual(era_from(attrs), era)

    def test_unsupported_or_misleading_dates_keep_the_regional_default(self):
        for text in ('several years ago', 'built 1230 then rebuilt 1660', '2019-02-29', '1300..1150',
                     '1160-00-13', '1288 BC', '9999', 1234.5, np.inf, True):
            with self.subTest(date=text):
                self.assertIsNone(construction_period({'start_date': text}))
                self.assertIsNone(era_from({'start_date': text}))
        self.assertIsNone(era_from({'start_date': 'before 1500', '_osm_year': 1499}))
        self.assertIsNone(era_from({'opening_date': '1285', 'name': '1266 church'}))

    def test_explicit_architecture_takes_precedence_including_revival(self):
        for value, expected in (
            ('néo-gothique', 'gothic'), ('gothic_revival', 'gothic'), ('gothique flamboyant;gothic', 'gothic'),
            ('néo-roman', 'romanesque'), ('French renaissance', 'renaissance'), ('modernism', 'modern'),
            ('gothic;baroque', None), ('byzantine', None),
        ):
            with self.subTest(style=value):
                self.assertEqual(era_from({'building:architecture': value, 'start_date': '1388'}), expected)
        self.assertEqual(era_from({'building:architecture': 'unknown', 'architecture': 'rococo'}), 'baroque')
        self.assertEqual(era_from({'building:architecture': 'gothic_revival', 'start_date': '1887'}), 'gothic')

    def test_period_detail_preserves_regional_colours_and_local_roof_finishes(self):
        for region, base in STYLES.items():
            with self.subTest(region=region):
                self.assertIs(for_region(region), base)
                self.assertIs(for_region(region, 'modern'), base)
                gothic = for_region(region, 'gothic')
                self.assertEqual((gothic.crown, gothic.pointed, gothic.dressed), ('gothic_needle', True, True))
                for era in ('romanesque', 'gothic', 'renaissance', 'baroque', 'neoclassical', 'revival'):
                    profile = for_region(region, era)
                    self.assertEqual((profile.masonry, profile.wall_tint, profile.roof, profile.crown_roof),
                                     (base.masonry, base.wall_tint, base.roof, base.crown_roof))
        self.assertEqual(for_region('north', 'romanesque').crown, 'hip')
        self.assertEqual(for_region('mediterranean', 'romanesque').crown, 'bell_wall')
        self.assertEqual(for_region('alpine', 'baroque').crown, 'onion')

    def test_raw_map_style_reaches_native_church_geometry(self):
        frame = geodesy.EnuFrame(50.71, 2.16)
        ring = np.array([[0., 0.], [28., 0.], [28., 13.], [0., 13.], [0., 0.]])
        lat, lon, _ = frame.enu_to_geodetic(*ring.T, 0.)
        feature = mapgeom.build('buildings', np.array(['church-era']),
                                [(mapgeom.POLYGON, [[np.column_stack((lon, lat))]])])
        feature.attrs.update({'class': np.array(['church']), 'start_date': np.array(['1887'])})
        bounds = (-4., -4., 38., 20.)
        with patch.object(buildings.francehouses, 'ON', True), patch('house_regions.profile', return_value='north'):
            feature.attrs['tags'] = np.array(['{"building:architecture":"gothic_revival"}'])
            gothic, = buildings.tile_buildings(frame, *bounds, [feature], lambda lat, _: np.zeros_like(lat),
                                                structures=({}, []))
            feature.attrs['tags'] = np.array(['{}'])
            regional, = buildings.tile_buildings(frame, *bounds, [feature], lambda lat, _: np.zeros_like(lat),
                                                  structures=({}, []))
        self.assertEqual((gothic[0].fr_church_era, regional[0].fr_church_era), ('gothic', 'revival'))
        np.testing.assert_array_equal(gothic[0].ring, regional[0].ring)
        self.assertFalse(np.array_equal(buildings.build([gothic], lite=True)[0],
                                        buildings.build([regional], lite=True)[0]))
