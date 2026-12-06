"""French median placement through the production road tile builder."""

from types import SimpleNamespace
from unittest import TestCase, mock

import numpy as np

import countrybounds
import europewalks
import franceroads
import frmedians
import geodesy
import mapgeom
import roads
import sidewalks


FRAME = geodesy.EnuFrame(48.85, 2.34)
NUMBER = {'east': 1, 'west': 2, 'driveway': 3, 'reserve': 4}


def _road(fid, xy, *, kind='secondary', name='Boulevard du Centre', width=5.5, lanes=1, oneway=True,
          divider='', **tags):
    xy = np.asarray(xy, float)
    lat, lon, _ = FRAME.enu_to_geodetic(*xy.T, 0.)
    layer = mapgeom.build('roads', np.array([fid]), [(mapgeom.LINE, [[np.c_[lon, lat]]])])
    fields = dict(name=name, src_record=f'w{NUMBER[fid]}@4', osm_width=width, osm_lanes=lanes,
                  osm_maxspeed=50., osm_sidewalk='no', osm_divider=divider, **tags)
    layer.attrs.update({key: np.array([value]) for key, value in fields.items()})
    layer.attrs.update({'class': np.array([kind]), 'subtype': np.array(['road'])})
    if oneway:
        layer.rules['oneway'] = mapgeom.rule_table([(0, 1., (0., 1.))], 'float')
    return layer


def _build(layers, country='FR', border=None):
    walks, paths = [], []
    if border is None:
        border = SimpleNamespace(codes=[None, 'FR'], codes_at=lambda pts: ['FR']*len(pts))
    with mock.patch.object(europewalks, 'enabled', return_value=True), \
            mock.patch.object(franceroads, 'ON', True), mock.patch.object(countrybounds, 'bundled', return_value=border):
        chunks = roads.build_tile(FRAME, 0, 0, layers, lambda lat, lon: np.zeros_like(lat), country=country,
                                  terrain_paint=False, walks=walks, roads_out=paths)
    return [walk for walk in walks if walk.get('median')], paths, chunks


class FrenchUrbanMedianTest(TestCase):
    def test_divided_road_without_sidewalks_uses_both_road_edges_and_keeps_driveway_open(self):
        east = _road('east', ((8, 100), (235, 100)))
        west = _road('west', ((235, 109), (8, 109)))
        driveway = _road('driveway', ((112, 80), (112, 130)), kind='service', width=4., oneway=False)
        walks, paths, _ = _build([east, west, driveway])
        self.assertCountEqual([walk['fid'] for walk in walks], ['east', 'east', 'west', 'west'])
        self.assertFalse(any(roads.has_sidewalks(sp) for fid, sp, _, _ in paths if fid != 'driveway'))
        for walk in walks:
            a, b = sidewalks._slab_edges(walk)
            self.assertTrue(np.all((a[:, 1] >= 102.749) & (a[:, 1] <= 106.251)))
            self.assertTrue(np.all((b[:, 1] > 102.75) & (b[:, 1] < 106.25)))
            self.assertTrue(np.max(a[:, 0]) < 110. or np.min(a[:, 0]) > 114.)

    def test_parallel_roads_without_a_common_centre_are_not_paired(self):
        east = _road('east', ((8, 100), (235, 100)))
        for unrelated in (_road('west', ((235, 109), (8, 109)), name='Rue Différente'),
                          _road('west', ((8, 109), (235, 109))),
                          _road('west', ((235, 105.4), (8, 105.4)))):
            self.assertEqual(_build([east, unrelated])[0], [])

    def test_mapped_reserve_preserves_lanes_and_replaces_centre_paint_only_where_raised(self):
        median = _road('reserve', ((8, 160), (235, 160)), width=8.1, lanes=2, oneway=False, divider='median')
        walks, paths, chunks = _build([median])
        walk, = walks
        self.assertAlmostEqual(walk['w'], .8)
        self.assertAlmostEqual(paths[0][1].width, 8.1)
        self.assertEqual(roads.lane_layout(paths[0][1])[1], 2)
        x = np.asarray(walk['pts'])[:, 0]
        paint = [np.asarray(c['n']) for c in chunks if c['m'] == franceroads.PAINT_MATERIAL and len(c['n']) >= 2
                 and np.max(np.abs(np.asarray(c['n'])[:, 1]-160.)) < .2]
        self.assertTrue(paint)
        self.assertTrue(all(p[:, 0].max() < x.min() or p[:, 0].min() > x.max() for p in paint))
        for divider, attrs in (('', {}), ('solid_line', {}), ('median', {'osm_lanes_both_ways': '1'}),
                               ('median', {'osm_placement_forward': 'right_of:1'})):
            control = _road('reserve', ((8, 160), (235, 160)), width=8.1, lanes=2, oneway=False,
                            divider=divider, **attrs)
            self.assertEqual(_build([control])[0], [])
        parking = paths[0][1]._replace(street=europewalks.Street(None, None, .6, False))
        self.assertEqual(frmedians.reserve_width(parking, median, 0, {'divider': 'median'}), 0.)

    def test_actual_border_cuts_a_slab_inside_a_mixed_tile(self):
        _, border_lon, _ = FRAME.enu_to_geodetic(110., 160., 0.)
        index = SimpleNamespace(codes=[None, 'FR', 'BE'],
                                codes_at=lambda pts: np.where(pts[:, 1] < border_lon, 'FR', 'BE'))
        median = _road('reserve', ((8, 160), (235, 160)), width=8.1, lanes=2, oneway=False, divider='median')
        for country in ('FR', 'BE'):
            walk, = _build([median], country=country, border=index)[0]
            self.assertLess(np.max(np.asarray(walk['pts'])[:, 0]), 110.01)
