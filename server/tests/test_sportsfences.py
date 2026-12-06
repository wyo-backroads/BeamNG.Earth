"""The inferred sports fences share the mapped fence stream and leave real accesses clear."""

import json
import unittest

import numpy as np

import fences
import geodesy
import mapgeom
import roads
import sportsfences


class SportsFenceTest(unittest.TestCase):
    def setUp(self):
        self.frame = geodesy.EnuFrame(43.5, -1.48)
        self.box = (0., 0., 65., 65.)
        self.outline = np.array([[10., 10.], [44., 10.], [44., 28.], [10., 28.]])

    def rows(self, sport='tennis', tags=None, **kwargs):
        box = kwargs.pop('box', self.box)
        return sportsfences.rows(self.frame, box, lambda la, lo: np.full(np.shape(la), 6.),
                                 [(sport, self.outline, tags or {})], **kwargs)

    def feature(self, points, cls, tags, kind=mapgeom.LINE):
        points = np.asarray(points, np.float64)
        lat, lon, _ = self.frame.enu_to_geodetic(*points.T, 0.)
        return mapgeom.Features('infrastructure', np.array([cls]), np.array([kind], np.uint8),
                                np.array([0, 1], np.int64), np.array([0, 1], np.int64),
                                np.array([0, len(points)], np.int64), np.column_stack((lon, lat)),
                                attrs={'class': np.array([cls]), 'tags': np.array([json.dumps(tags)])})

    def span(self, row):
        scale = row[6] / fences.CHAIN_H
        angle = np.radians(row[4])
        direction = np.array([np.cos(angle), np.sin(angle)])
        centre = row[1:3] - direction * fences.CHAIN_OX * scale
        half = direction * fences.CHAIN_LEN * scale / 2
        return np.stack((centre - half, centre + half))

    def test_tennis_gets_tall_chain_link_and_an_access_gap(self):
        rows = self.rows()
        self.assertTrue(rows)
        self.assertTrue(all(row[0] == fences.G_CHAIN for row in rows))
        self.assertAlmostEqual(np.median([row[6] for row in rows]), 3.1, delta=.3)
        panels = [span for row in rows if np.allclose((span := self.span(row))[:, 1], 10.)]
        self.assertAlmostEqual(sum(np.ptp(panel[:, 0]) for panel in panels), 32., delta=.08)
        self.assertFalse(any(panel[:, 0].min() < 18.5 < panel[:, 0].max() for panel in panels))

    def test_basketball_and_explicit_enclosures(self):
        self.assertTrue(self.rows('basketball'))
        self.assertFalse(self.rows('basketball', {'fenced': 'no'}))
        self.assertFalse(self.rows('tennis', {'location': 'roof'}))
        for field in ('soccer', 'american_football', 'athletics'):
            self.assertFalse(self.rows(field))
        self.assertTrue(self.rows('soccer', {'fenced': 'yes'}))

    def test_mapped_fence_takes_priority_and_gates_remain_open(self):
        mapped = self.feature([[10., 28.], [44., 28.]], 'fence', {'barrier': 'fence', 'fence_type': 'chain_link'})
        gate = self.feature([[29., 10.]], 'gate', {'barrier': 'gate'}, mapgeom.POINT)
        rows = self.rows(infrastructure=(mapped, gate))
        panels = [self.span(row) for row in rows]
        self.assertFalse(any(np.allclose(panel[:, 1], 28., atol=.01) for panel in panels))
        bottom = [panel for panel in panels if np.allclose(panel[:, 1], 10., atol=.01)]
        self.assertTrue(any(panel[:, 0].min() < 18.5 < panel[:, 0].max() for panel in bottom))
        self.assertFalse(any(panel[:, 0].min() < 29.0 < panel[:, 0].max() for panel in bottom))

    def test_plain_mapped_fence_uses_fallback_where_normal_fences_omit_it(self):
        plain = self.feature([[10., 28.], [44., 28.]], 'fence', {'barrier': 'fence'})

        def north(rows):
            return [row for row in rows if np.allclose(self.span(row)[:, 1], 28., atol=.01)]

        self.assertTrue(north(self.rows(infrastructure=(plain,))))
        self.assertFalse(north(self.rows(infrastructure=(plain,), french=True)))

    def test_paths_and_carriageways_cut_fence_panels(self):
        road = roads.Spec(7., 'paved', True, 'residential')
        line = np.array([[38., 2., 6.], [38., 15., 6.]])
        path = np.array([[3., 22.], [14., 22.]])
        rows = self.rows(roads=(('street', road, line, 0.),), paths=(path,))
        spans = [self.span(row) for row in rows]
        self.assertFalse(any(np.allclose(panel[:, 1], 10., atol=.01) and panel[:, 0].min() < 38. < panel[:, 0].max()
                             for panel in spans))
        self.assertFalse(any(np.allclose(panel[:, 0], 10., atol=.01) and panel[:, 1].min() < 22. < panel[:, 1].max()
                             for panel in spans))

    def test_tile_split_and_ring_reversal_preserve_the_geometry(self):
        whole = self.rows()
        west = self.rows(box=(0., 0., 27., 65.))
        east = self.rows(box=(27., 0., 65., 65.))
        self.assertEqual(sorted(whole), sorted(west + east))
        self.outline = self.outline[::-1]

        def spans(rows):
            return {tuple(sorted(tuple(np.rint(point * 10.).astype(int)) for point in self.span(row))) for row in rows}

        self.assertEqual(spans(self.rows()), spans(whole))


if __name__ == '__main__':
    unittest.main()
