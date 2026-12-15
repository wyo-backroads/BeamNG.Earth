"""The attributed crossing owns an untyped shell without seizing the offices."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
import numpy as np

import buildings
import frstructureowners
import frtollsites
import geodesy
import mapgeom
from test_worldprops import FakeMD, box, feats


class TollGroundTests(TestCase):
    def setUp(self):
        self.frame = geodesy.EnuFrame(48., 2.)
        self.tile = (0., 0., 256., 256.)

    def test_named_but_untyped_canopy_requires_distinct_verified_members(self):
        shape = box(100., 100., 44., 15.)
        info = {'class': '', 'name': 'Péage-du-Port', 'src_record': 'w991@1'}
        layer = feats('buildings', [
            ('roof', shape, info),
            ('office', shape, dict(info, name='Bureau du péage')),
            ('shop', shape, dict(info, **{'class': 'shop'})),
            ('gallery', shape, dict(info, min_height=6.)),
            ('service', box(145., 100., 25., 18.), info),
        ], mapgeom.POLYGON, self.frame)
        passages = [(94., 100.), (108., 100.)]
        for pts, expected in ((passages, {'roof'}), (passages[:1], set())):
            with patch.object(buildings, '_stock_toll_points', return_value=([(p, True) for p in pts], None)):
                self.assertEqual(buildings.stock_toll_roof_ids(self.frame, self.tile, [layer]), expected)
            found = frtollsites._source_roofs(FakeMD({'buildings': layer}), [None], self.frame, np.asarray(pts), pts)
            self.assertEqual({r.id for r in found if r.replaceable}, expected)

    def test_unmeasured_apron_shell_checks_corners_interior_and_lane_edges(self):
        lane = np.array([[0., 20., 200., 20.]]), np.array([3.])
        roof = np.asarray(box(50., 20., 35., 13.))
        pond = np.asarray(box(90., 30., 8., 12.))
        deck = np.asarray([[90., 45.], [140., 45.]])
        guard = frstructureowners.TollGround(self.frame, (0., 0.), [(50., 20.)], [roof], lane,
                                             [deck], (), [(pond, [])])
        def flat(lat, lon):
            return np.zeros_like(lat)
        def rejected(x, y, elev=flat, **attrs):
            shell = np.asarray(box(x, y, 8., 8.))[:-1]
            layer = SimpleNamespace(attrs={key: np.array([value]) for key, value in attrs.items()})
            return guard.rejects(shell, layer, 0, attrs, elev)
        self.assertTrue(rejected(80., 26.))
        self.assertTrue(rejected(50., 30.))
        self.assertTrue(rejected(110., 51.))
        self.assertTrue(rejected(96., 30.))
        self.assertFalse(rejected(55., 40.))
        self.assertFalse(rejected(50., 20., min_height=7.))
        self.assertFalse(rejected(50., 20., **{'class': 'office'}))
        def hole(lat, lon):
            x, y, _ = self.frame.geodetic_to_enu(lat, lon, 0.)
            return np.where(np.hypot(x-55., y-40.) < .9, -2., 0.)
        self.assertTrue(rejected(55., 40., hole))


    def test_mainline_with_merged_source_id_needs_precise_and_attributed_crossing(self):
        import signroads
        from test_fr_toll_sites import flat, station

        paths, _, _ = station(0.)
        fid, road, line, _ = paths[0]
        road = road._replace(width=14., drive_width=13.7, link=False, lanes=2)
        pavements = signroads.Pavements([(fid, road, line, 14.)])
        tags = {'operator': 'Test', 'osm_toll_mainline': True, 'osm_toll_ways': [1234],
                'highway:ref': 'A', 'name': 'Test'}
        for offset, info, expected in ((.2, tags, True), (.7, tags, False), (.1, dict(tags, operator=''), False)):
            nodes = [(0., offset, 'toll_booth', info, '1')]
            site, = frtollsites.plans(self.frame, (-100., -100., 100., 100.), flat, pavements, nodes)
            self.assertEqual(any(pad.divider for pad in site.pads), expected)

    def test_separate_ribbons_keep_open_passages_and_real_blockers(self):
        import signplacement
        import signroads
        from test_fr_toll_sites import flat, station

        paths, _, roofs = station(0., 8.3)
        _, road, line, _ = paths[0]
        road = road._replace(lanes=1, link=True, kmh=50., paint_offset=0.)
        barrier = signplacement.Context([np.asarray(box(0., 3., 2., 2.))])
        for gap, block, fits in ((4.8, None, False), (5.5, None, True), (5.5, barrier, False)):
            offsets = (-gap, 0., gap)
            traffic = signroads.Pavements([(f'osm:w{k}', road, line+[0., y, 0.], 8.3)
                                           for k, y in enumerate(offsets, 1)])
            nodes = [(0., y, 'toll_booth', {'osm_toll_ways': [k]}, str(k))
                     for k, y in enumerate(offsets, 1)]
            site, = frtollsites.plans(self.frame, (-100., -100., 100., 100.), flat, traffic,
                                      nodes, roofs, barriers=block)
            self.assertEqual(any(pad.divider for pad in site.pads), fits)
            for pad in site.pads:
                self.assertTrue(all(abs(pad.x-ln.x)-pad.width/2. > 2. for ln in site.lanes))

    def test_free_flow_span_clears_adjacent_road_without_extra_readers(self):
        import signroads
        from test_fr_toll_sites import flat, station

        paths, _, _ = station(0., 8.3)
        _, road, line, _ = paths[0]
        road = road._replace(lanes=1, link=True, kmh=50., paint_offset=0.)
        other = road._replace(width=4.5, drive_width=4.3)
        traffic = signroads.Pavements([('a', road, line, 8.3), ('b', other, line+[0., 7.6, 0.], 4.5)])
        nodes = [(0., 0., 'toll_gantry', {'operator': 'Test'}, '1')]
        site, = frtollsites.free_flow_plans(self.frame, (-100., -100., 100., 100.), flat, traffic, nodes)
        self.assertEqual(len(site.lanes), 1)
        self.assertGreater(max(abs(f.x) for f in site.supports), 9.85)
        self.assertFalse(site.pads)
