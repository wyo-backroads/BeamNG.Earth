from types import SimpleNamespace
from unittest import TestCase

import numpy as np

import blockworker
import frposters
import frsettlementdetails as details
import geodesy
import mapgeom
import revisit
import signplacement


FRAME = geodesy.EnuFrame(43.48725, -1.48086)
LINE = np.array([[-320., 0., 16.], [320., 0., 16.]])
STREET = SimpleNamespace(urban=True, cls='secondary', width=9., kind='paved', link=False, mountain=False,
                         kmh=50, street=None)
WALK = {'fid': 'street', 'pts': LINE + (0., 5.90, 0.), 'w': 2.6, 'side': 1, 'height': .12}


def ground(points):
    return np.full(len(points), 16.)


def feature(kind, category, xy):
    xy = np.asarray(xy, float)
    lat, lon, _ = FRAME.enu_to_geodetic(*xy.T, 0.)
    return mapgeom.Features('infrastructure', np.array(['n1']), np.array([kind], dtype=np.uint8),
                            np.array([0, 1]), np.array([0, 1]), np.array([0, len(xy)]), np.c_[lon, lat],
                            attrs={'class': np.array([category])})


class SettlementDetailsTest(TestCase):
    def station(self, group=details.NOTICE, spacing=95.):
        stations = frposters._stations(FRAME, 'street', LINE[:, :2], (-240., -20., 240., 20.), spacing)
        x = next(point[0] for point, _, index in stations if (index % 3 == 0) == (group == details.NOTICE))
        return x, (x-30., -20., x+30., 20.)

    def run_rows(self, box, *, walks=(WALK,), spec=STREET, props=(), z_at=ground, obstacles=None, **kwargs):
        roads = [('street', spec, LINE, None)]
        args = {'development': None, 'mapped': ()}
        return details.rows(FRAME, box, roads, walks, z_at, signplacement.pavement([(spec.width/2., LINE)]),
                            obstacles or signplacement.Context(), props, **(args | kwargs))

    def test_quiet_stretch_gets_one_notice_or_planter_on_the_sidewalk(self):
        for asset in (details.NOTICE, details.PLANTER):
            x, box = self.station(asset)
            rows = self.run_rows(box, props=[['streetlight', x+8., 4.8, 16.]])
            row, = rows
            self.assertEqual(row[0], asset[0])
            self.assertAlmostEqual(row[1], x, places=2)
            self.assertTrue(6.4 < row[2] < 7.2)
            self.assertEqual(row[3:7], [16.12, 0., 1., asset[3]])

    def test_recent_details_or_missing_mapping_keep_the_gap_unchanged(self):
        x, box = self.station()
        mapped_bench = feature(mapgeom.POINT, 'bench', [(x+34., 6.0)])
        self.assertEqual(self.run_rows(box, mapped=[mapped_bench]), [])
        self.assertEqual(self.run_rows(box, props=[['fr_cafe_set', x-26., 6., 16.]]), [])
        self.assertEqual(self.run_rows(box, signs=[(x+25., 4.)]), [])
        self.assertEqual(self.run_rows(box, mapped=lambda: None), [])

        def incomplete_mapping():
            revisit.fault(here=True)
            return []

        self.assertEqual(self.run_rows(box, mapped=incomplete_mapping), [])

    def test_narrow_walk_crossing_driveway_wall_and_parking_are_clear(self):
        x, box = self.station()
        for walk in (dict(WALK, w=1.35), dict(WALK, fid='island'), dict(WALK, drives=[(x+319., x+321.)])):
            self.assertEqual(self.run_rows(box, walks=[walk]), [])
        crossing = {'a': (x, -4.5, 16.), 'b': (x, 6.5, 16.), 'w': 3.}
        self.assertEqual(self.run_rows(box, crossings=[crossing]), [])
        obstacle = signplacement.Context([[(x-.25, 5.4), (x+.25, 5.4), (x+.25, 5.8), (x-.25, 5.8)]])
        self.assertEqual(self.run_rows(box, obstacles=obstacle), [])
        self.assertEqual(self.run_rows(box, parking=[(x, 4.0, 16., 0.)]), [])

    def test_developed_verge_is_clear_of_slopes_roads_and_mapped_boundaries(self):
        x, box = self.station(spacing=118.)
        hamlet = SimpleNamespace(**(vars(STREET) | {'cls': 'residential', 'urban': False, 'kmh': None}))
        developed = SimpleNamespace(sample=lambda *_: SimpleNamespace(frontage=.64, residential=.27, tier=1))
        fields = SimpleNamespace(sample=lambda *_: SimpleNamespace(frontage=.01, residential=.02, tier=0))
        actual = self.run_rows(box, walks=(), spec=hamlet, development=developed)
        row, = actual
        self.assertEqual((row[0], abs(row[2]), row[3]), (details.PLANTER[0], 7.3, 16.))
        self.assertEqual(self.run_rows(box, walks=(), spec=hamlet, development=fields), [])
        self.assertEqual(self.run_rows(box, walks=(), spec=hamlet, development=developed,
                                       z_at=lambda points: 16. + points[:, 1]*.45), [])
        boundaries = [feature(mapgeom.LINE, 'fence', [(x-2., y), (x+2., y)]) for y in (-6.4, 6.4)]
        boundaries[1].ids = np.array(['n2'])
        self.assertEqual(self.run_rows(box, walks=(), spec=hamlet, development=developed, mapped=boundaries), [])

    def test_sidewalk_owns_the_prop_when_the_road_is_across_a_tile_edge(self):
        x, box = self.station()
        north = (box[0], 1., box[2], box[3])
        south = (box[0], box[1], box[2], 1.)
        whole = self.run_rows(box)
        self.assertEqual(whole, self.run_rows(north))
        self.assertEqual([], self.run_rows(south))

    def test_a_station_on_parallel_splits_is_only_filled_once(self):
        x, box = self.station()
        roads = [(f'street~{side}', STREET, LINE + (0., 9.*side, 0.), None) for side in (-1, 1)]
        walks = [dict(WALK, side=side, pts=LINE + (0., 14.9*side, 0.)) for side in (-1, 1)]
        pavement = signplacement.pavement([(4.5, line) for _, _, line, _ in roads])

        def rows(bounds):
            return details.rows(FRAME, bounds, roads, walks, ground, pavement, signplacement.Context(), (),
                                development=None, mapped=())

        whole = rows(box)
        self.assertEqual(len(whole), 1)
        self.assertEqual(whole, rows((box[0], box[1], box[2], 0.)) + rows((box[0], 0., box[2], box[3])))

    def test_production_uses_poster_and_settlement_passes_with_mixed_parking_rows(self):
        _, box = self.station()
        roads = [('street', STREET, LINE, None)]
        props = []
        blockworker._add_town_details(FRAME, box, roads, (WALK,), [], [], ground, signplacement.Context(), props, [],
                                      development=None, mapped=lambda: (), crossings=(), guardrails=(),
                                      parking=[(box[0], -10., 16., 0.), (box[2], -10., 16., 0., True, 2., 5.)])
        self.assertTrue(props)
        self.assertTrue(all(row[0] in (*frposters.POSTERS, details.NOTICE[0], details.PLANTER[0]) for row in props))
