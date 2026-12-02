"""Verified storefront localities are geographical and optional."""

import unittest
from unittest.mock import patch

import frbusinessplaces


class TownSubtitleTest(unittest.TestCase):
    def test_known_communes_and_border_uncertainty(self):
        coords = [(48.8584, 2.2945), (50.9542, 1.8526), (44.7466469, 6.5805493),
                  (50.7037, 2.8885), (50.7002, 2.8902), (51.4401, 5.4812)]
        expected = ['Paris', 'Calais', 'La Roche-de-Rame', None, None, None]
        rows = [dict(lat=lat, lon=lon) for lat, lon in coords]
        frbusinessplaces.annotate(rows)
        self.assertEqual([r.get('town') for r in rows], expected)
        # The next overlapping Places response reuses both known and omitted points.
        with patch('frbusinessplaces._lookup', side_effect=AssertionError('already verified')):
            rows = [dict(lat=lat, lon=lon) for lat, lon in reversed(coords)]
            frbusinessplaces.annotate(rows)
            self.assertEqual([r.get('town') for r in rows], expected[::-1])

    def test_missing_optional_data_leaves_place_unchanged(self):
        rows = [{'lat': 48.8584, 'lon': 2.2945, 'name': 'Museum'}]
        with patch('frbusinessplaces._dataset', return_value=(None, {})):
            frbusinessplaces.annotate(rows)
        self.assertNotIn('town', rows[0])


if __name__ == '__main__':
    unittest.main()
