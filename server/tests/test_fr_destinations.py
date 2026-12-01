import unittest

import frdestinations


class TourismTest(unittest.TestCase):
    def test_distinctive_signed_landmarks_get_a_kind(self):
        cases = {'Château de Chambord': 'castle', 'Vestiges du Château de Guînes': 'castle',
                 'Musée des Beaux-Arts': 'museum', 'Cathédrale Notre-Dame': 'monument',
                 'Vignobles de Sancerre': 'vineyard', "Route des Vins d'Alsace": 'vineyard'}
        for name, kind in cases.items():
            with self.subTest(name=name):
                self.assertEqual(frdestinations.tourist_kind(name), kind)

    def test_untyped_towns_streets_and_other_facilities_keep_ordinary_style(self):
        for name in ('Château-Thierry', 'Château du Loir', 'Le Château-d’Olonne',
                     'Château du Loir - Centre', 'Rue du Musée', 'Route du Château',
                     'Quartier de la Cathédrale', 'Aéroport de Paris', 'Chambord'):
            with self.subTest(name=name):
                self.assertIsNone(frdestinations.tourist_kind(name))

    def test_brown_colour_and_typed_symbols_supply_explicit_evidence(self):
        tourism = frdestinations.tourist_kind
        self.assertEqual(tourism('La Visitation', colour=' marron '), 'tourism')
        self.assertEqual(tourism('La Visitation', symbol='tourism=museum'), 'museum')
        self.assertEqual(tourism('Chambord', symbol='historic:castle'), 'castle')
        self.assertEqual(tourism('Château du Plessis-Macé', symbol='historic'), 'castle')
        self.assertEqual(tourism('La Visitation', symbol='fr:museum_of_france'), 'museum')
        self.assertEqual(tourism('La Brière', symbol='fr:briere_regional_park'), 'tourism')
        self.assertEqual(tourism('Site des Deux Caps', symbol='world_heritage_site'), 'tourism')
        self.assertIsNone(tourism('Aéroport de Paris', colour='brown', symbol='airport'))
