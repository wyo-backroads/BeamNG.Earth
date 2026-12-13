"""Connected ramp tapers, physical dash dimensions and source-stable clipping."""
import unittest
from unittest.mock import patch
from pathlib import Path
import sys
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import roads
import roadmarkings
import rampmerges
import geodesy
from test_roads import features, rules, FRAME, LAT, LON

def interchange(entrance=False, reverse=False):
    ramp = [(300, 100), (200, 80), (150, 20), (-20, 10)] if entrance else [
        (300, 100), (400, 80), (450, 20), (650, 10)]
    direction = -1. if entrance else 1.
    f = features([[(-600, 100), (200, 100)], [(200, 100), (300, 100)], [(300, 100), (850, 100)],
                  ramp[::-1] if reverse else ramp], ['motorway']*4, ids=['upstream', 'before', 'after', 'ramp'])
    f.rules['oneway'] = rules([(0, 1.), (1, 1.), (2, 1.), (3, -direction if reverse else direction)], 'float')
    f.rules['subclass'] = rules([(3, 'link')])
    return f

def relocate(f, lat, lon):
    f.lonlat[:, 0] = lon+(f.lonlat[:, 0]-LON)*np.cos(np.radians(LAT))/np.cos(np.radians(lat))
    f.lonlat[:, 1] += lat-LAT
    return geodesy.EnuFrame(lat, lon, 0.)

def fixture(entry=True,reverse=False):
    f=interchange(entry,reverse)
    frame=relocate(f,42.,-85.)
    return frame,f


BOX = (-500., -100., 500., 100.)


def rows(entry=False, reverse=False, side=-1, state='MI', count=1):
    main = roads.Spec(roads.carriageway('motorway', 'paved', False, oneway=True, lanes=2),
                      'paved', False, 'motorway', True, dir=1, lanes=2, state=state or 'GA')
    ramp = main._replace(width=roads.carriageway('motorway', 'paved', False, oneway=True,
                                               lanes=count, link=True), link=True, lanes=count,
                         dir=-1 if entry else 1)
    p = np.array([[0., 0., 10.], [-200. if entry else 200., side*40., 10.]])
    if reverse:
        p, ramp = p[::-1], ramp._replace(dir=-ramp.dir)
    return [('main', main, np.array([[-500., 0., 10.], [500., 0., 10.]]), -85.),
            ('ramp', ramp, p, -85.)]


class MergeTest(unittest.TestCase):
    def test_ground_taper_outside_sampled_part_keeps_normal_width(self):
        from roadlayoutcache import LayoutCache
        from test_roads import flat
        # A source road can have a taper on a different ground/bridge part.
        # Its descriptor exists, but taper_widths legitimately returns None here.
        for entry in (False, True):
            for feature in range(4):
                with self.subTest(entry=entry, feature=feature), \
                        patch.object(rampmerges, '_cache', LayoutCache()):
                    frame, feats = fixture(entry)
                    tapers = [[] for _ in range(len(feats))]
                    with patch.object(roads, 'road_tapers', return_value=tapers):
                        expected = rampmerges.ground(frame, [feats])
                    self.assertEqual(len(expected), 1)
                    tapers[feature] = [(-84., 42., 8., 20.)]
                    self.assertIsNone(roads.taper_widths(6., tapers[feature], [-85.], [42.]))
                    feats._road_revision = 1
                    with patch.object(roads, 'road_tapers', return_value=tapers):
                        actual = rampmerges.ground(frame, [feats])
                        self.assertEqual(len(actual), 1)
                        for key in ('guide', 'outer', 'span'):
                            np.testing.assert_allclose(actual[0][key], expected[0][key])
                        mid = actual[0]['guide'][len(actual[0]['guide']) // 2]
                        tx, ty = int(mid[0] // roads.TILE), int(mid[1] // roads.TILE)
                        chunks = roads.build_tile(frame, tx, ty, [feats], flat, terrain_paint=False)
                        self.assertTrue(any('ramp_merge' in c for c in chunks))

    def test_mainline_edges_are_continuous_at_source_joins_beside_a_ramp(self):
        from test_roads import flat
        for entry in (False,True):
            frame, feats = fixture(entry)
            chunks = [c for tx in (-1,0,1,2,3)
                      for c in roads.build_tile(frame,tx,0,[feats],flat,terrain_paint=False)]
            yellow = [np.asarray(c['n']) for c in chunks if c['m']=='line_yellow']
            # The before/after source pieces meet beside the exit at x=300.
            # Their circular blockers formerly erased both ends of the edge.
            for x in np.arange(295.,305.,.25):
                self.assertTrue(any(q[:,0].min()-.002 <= x <= q[:,0].max()+.002
                                    and q[:,1].min()>100 for q in yellow), (entry,x))

    def test_longer_merge_stays_on_asphalt_outside_through_lanes(self):
        for entry in (False, True):
            for side in (-1, 1):
                for count in (1, 2):
                    source = rows(entry, side=side, count=count)
                    with patch.object(rampmerges, 'EXTEND', 0.):
                        old = rampmerges.plans(source)[0]
                    p = rampmerges.plans(source)[0]
                    self.assertAlmostEqual((p['end']-p['start']) - (old['end']-old['start']), 30.)
                    np.testing.assert_allclose(p['guide'][-1], old['guide'][-1])
                    np.testing.assert_allclose(p['outer'][-1], old['outer'][-1])
                    outer = roads.densify(p['outer'], .25)
                    _, _, _, lateral, dm = rampmerges.project(p['path'], outer)
                    dr = rampmerges.project(p['source'], outer)[4]
                    paint = roadmarkings.profile(p['spec'].state).solid/2
                    self.assertTrue(np.all((dm <= source[0][1].width/2-paint+.01)
                                           | (dr <= source[1][1].width/2-paint+.01)))
                    self.assertTrue(np.all(lateral*p['side'] >= p['edge']-.01))

    def test_separator_paint_does_not_overlap_taper_edge(self):
        for entry in (False, True):
            for side in (-1, 1):
                for count in (1, 2, 3):
                    p = rampmerges.plans(rows(entry, side=side, count=count))[0]
                    marks = roadmarkings.paint(rampmerges.chunks([p], BOX))
                    solid = roadmarkings.profile(p['spec'].state).solid
                    for ch in marks:
                        if ch['p'] == 6:
                            line = roads.densify(np.asarray(ch['n']), .1)
                            distance = rampmerges.project(p['outer'], line)[4].min()
                            self.assertGreaterEqual(distance, (solid+ch['w'])/2+.08)

    def test_extension_crosses_connected_source_segment_boundary(self):
        source = rows()
        fid, sp, line, lon = source[0]
        source[0] = fid, sp, np.array([[-2., 0., 10.], [500., 0., 10.]]), lon
        source.append(('before', sp, np.array([[-500., 0., 10.], [-2., 0., 10.]]), lon))
        p = rampmerges.plans(source)[0]
        whole = rampmerges.plans(rows())[0]
        np.testing.assert_allclose(p['guide'], whole['guide'])
        np.testing.assert_allclose(p['outer'], whole['outer'])
        self.assertIn('before', p['mains'])

    def test_adjacent_merge_prevents_extension_overlap(self):
        source = rows()
        fid, sp, line, lon = source[1]
        source.append(('previous_ramp', sp, line + [-55., 0., 0.], lon))
        plans = rampmerges.plans(source)
        self.assertEqual(len(plans), 2)
        earlier, later = sorted(plans, key=lambda p: p['guide'][0, 0])
        self.assertGreaterEqual(later['guide'][0, 0] - earlier['guide'][-1, 0], .999)

    def test_tight_adjacent_merges_do_not_extend_into_each_other(self):
        from unittest.mock import patch
        source = rows()
        _, sp, line, lon = source[1]
        with patch.object(rampmerges, 'EXTEND', 0.):
            original = rampmerges.plans(source)[0]
        separation = original['guide'][-1, 0] - original['guide'][0, 0] + .75
        source.append(('previous_ramp', sp, line + [-separation, 0., 0.], lon))
        with patch.object(rampmerges, 'EXTEND', 0.):
            baseline = sorted(rampmerges.plans(source), key=lambda p: p['guide'][0, 0])
        plans = sorted(rampmerges.plans(source), key=lambda p: p['guide'][0, 0])
        gap = plans[1]['guide'][0, 0] - plans[0]['guide'][-1, 0]
        original_gap = baseline[1]['guide'][0, 0] - baseline[0]['guide'][-1, 0]
        self.assertGreaterEqual(gap, original_gap - 1e-6)
        self.assertGreater(gap, roadmarkings.profile(sp.state).solid)

    def test_curved_merge_extension_and_road_edges_stay_on_pavement(self):
        source = rows()
        fid, sp, _, lon = source[0]
        source[0] = (fid, sp, np.array([[-500.,-30.,10.],[-150.,-5.,10.],[0.,0.,10.],
                                        [80.,0.,10.],[200.,15.,10.],[500.,80.,10.]]), lon)
        fid, sp, _, lon = source[1]
        source[1] = (fid, sp, np.array([[0.,0.,10.],[35.,-6.,10.],[75.,-15.,10.],
                                        [120.,-25.,10.],[200.,-45.,10.]]), lon)
        p = rampmerges.plans(source)[0]
        self.assertLess(p['guide'][0, 0], -15.)
        points = roads.densify(p['outer'], .25)
        dm = rampmerges.project(p['path'], points)[4]
        dr = rampmerges.project(p['source'], points)[4]
        self.assertTrue(np.all((dm <= source[0][1].width/2-.2) | (dr <= source[1][1].width/2-.2)))
        self.assertTrue(np.all(rampmerges.project(p['path'], points)[3]*p['side'] >= p['edge']-.01))

    def test_orange_ramp_edge_is_white_until_pavements_separate(self):
        for entry in (False, True):
            for reverse in (False, True):
                for side in (-1,):
                    source = rows(entry, reverse, side=side)
                    plans = rampmerges.plans(source)
                    plan = plans[0]
                    self.assertGreater(plan['color_cut'], plan['cut'])
                    fid, sp, line, lon = source[1]
                    original = roads.extras(sp, line, lon)
                    painted = rampmerges.trim(fid, original, plans)
                    left = [(lk, p) for lk, _, p in painted if (lk.get('side') if lk.get('kind') == 'edge' else None) == sp.dir]
                    self.assertEqual({lk['m'] for lk, _ in left}, {'line_white', 'line_yellow'})
                    for lk, p in left:
                        s = rampmerges.project(plan['source'], p)[0]
                        if lk['m'] == 'line_white':
                            self.assertLessEqual(s.max(), plan['color_cut'] + 1e-6)
                            self.assertAlmostEqual(s.max(), plan['color_cut'])
                        else:
                            self.assertGreaterEqual(s.min(), plan['color_cut'] - 1e-6)
                            self.assertAlmostEqual(s.min(), plan['color_cut'])
                    # Colour replacement must not mutate the shared source style.
                    self.assertEqual(next(lk['m'] for lk, _, _ in original if (lk.get('side') if lk.get('kind') == 'edge' else None) == sp.dir), 'line_yellow')
                    inner = roads.offset_polyline(plan['source'], -plan['side']*sp.width/2)
                    at = rampmerges.project(plan['source'], inner)[0]
                    point = np.array([[np.interp(plan['color_cut'], at, inner[:, d]) for d in range(3)]])
                    distance = rampmerges.project(plan['path'], point)[4][0]
                    self.assertAlmostEqual(distance, source[0][1].width/2, places=5)
                    self.assertTrue(all(c['m'] == 'line_white' for c in rampmerges.chunks(plans, BOX)))

    def test_left_side_merges_keep_yellow_outside_edge_and_white_lane_dividers(self):
        from types import SimpleNamespace
        for entry in (False, True):
            for reverse in (False, True):
                source = rows(entry, reverse, side=1)
                plans = rampmerges.plans(source)
                self.assertEqual(len(plans), 1)
                fid, sp, line, lon = source[1]
                left = [(lk, p) for lk, _, p in rampmerges.trim(fid, roads.extras(sp, line, lon), plans)
                        if (lk.get('side') if lk.get('kind') == 'edge' else None) == sp.dir]
                self.assertTrue(left)
                self.assertTrue(all(lk['m'] == 'line_yellow' for lk, _ in left))
                tunnel = SimpleNamespace(parts=lambda cells, area: [(f, s, p[:, :2], p[:, 2], lo)
                                                                    for f, s, p, lo in source])
                for chunks in (rampmerges.chunks(plans, BOX), roads._deck_chunks(source, BOX),
                               roads._tunnel_chunks(tunnel, [], BOX)):
                    outer = [c for c in chunks if c.get('ramp_merge') and c['p'] == 2]
                    self.assertTrue(outer)
                    self.assertTrue(all(c['m'] == 'line_yellow' for c in outer))
                    dividers = [c for c in chunks if c.get('ramp_merge') and c['p'] == 6]
                    self.assertTrue(dividers)
                    self.assertTrue(all(c['m'] == 'line_white' for c in dividers))

    def test_colour_transition_is_stable_across_clipping_and_fixed_decks(self):
        from types import SimpleNamespace
        source = rows()
        plan = rampmerges.plans(source)[0]
        split_x = rampmerges.sample(plan['source'], plan['color_cut'])[0, 0]
        boxes = [(-500., -100., split_x, 100.), (split_x, -100., 500., 100.)]
        for box in boxes:
            tunnel = SimpleNamespace(parts=lambda cells, area: [(fid, sp, p[:, :2], p[:, 2], lon)
                                                                for fid, sp, p, lon in source])
            for chunks in (roads._deck_chunks(source, box), roads._tunnel_chunks(tunnel, [], box)):
                # Negative y distinguishes the ramp's inner edge from the main median edge.
                orange = [c for c in chunks if c['m'] == 'line_yellow' and c['n'][0][1] < 0.]
                for c in orange:
                    self.assertGreaterEqual(rampmerges.project(plan['source'], np.array(c['n']))[0].min(),
                                            plan['color_cut']-.002)
                self.assertTrue(all(c['fixed'] for c in chunks))

    def test_entries_exits_sides_and_reversed_osm_order(self):
        for entry in (False, True):
            for side in (-1, 1):
                a = rampmerges.plans(rows(entry, side=side))
                b = rampmerges.plans(rows(entry, True, side=side))
                self.assertEqual(len(a), 1)
                self.assertEqual(len(b), 1)
                p = a[0]
                self.assertEqual(p['entry'], entry)
                np.testing.assert_allclose(p['outer'], b[0]['outer'])
                self.assertEqual(p['color'], 'line_yellow' if side > 0 else 'line_white')
                self.assertAlmostEqual(p['span'][0], 0.)
                self.assertTrue(np.all(np.diff(p['span']) > 0))
                self.assertAlmostEqual(p['span'][-1], p['spec'].width - 2 * roads.edge_inset(p['spec']))

    def test_separators_use_notes_dimensions(self):
        for state in ('', 'MI', 'WI', 'CA', 'MN', 'KY'):
            plans = rampmerges.plans(rows(state=state))
            marks = roadmarkings.paint(rampmerges.chunks(plans, BOX, fixed=True))
            dashed = [c for c in marks if c['p'] == 6]
            profile = roadmarkings.profile(state)
            if profile.ramp is None:
                self.assertFalse(dashed)
                continue
            length, gap, width = profile.ramp
            self.assertGreaterEqual(len(dashed), 2)
            self.assertAlmostEqual(roadmarkings.arc(np.array(dashed[0]['n']))[-1], length, places=3)
            self.assertAlmostEqual(np.linalg.norm(np.array(dashed[1]['n'][0]) - dashed[0]['n'][-1]), gap, places=3)
            self.assertTrue(all(c['w'] == width and c['fixed'] for c in dashed))
            self.assertTrue(all(all(n[2] == 10. for n in c['n']) for c in marks))

    def test_taper_replaces_edges_but_preserves_through_lane_dividers(self):
        source = rows()
        plans = rampmerges.plans(source)
        for fid, sp, line, lon in source:
            ex = roads.extras(sp, line, lon)
            clipped = rampmerges.trim(fid, ex, plans)
            if fid == 'main':
                before = [p for lk, _, p in ex if lk.get('kind') == 'lane']
                after = [p for lk, _, p in clipped if lk.get('kind') == 'lane']
                np.testing.assert_allclose(before, after)
                self.assertEqual(len(clipped), len(ex)+1)
            else:
                for lk, _, p in clipped:
                    if not lk['m'].startswith('line_'):
                        continue
                    self.assertGreaterEqual(rampmerges.project(plans[0]['source'], p)[0].min(), plans[0]['cut']-1e-6)

    def test_tile_clip_keeps_dash_phase(self):
        plans = rampmerges.plans(rows())
        whole = roadmarkings.paint(rampmerges.chunks(plans, BOX))
        split = roadmarkings.paint(rampmerges.chunks(plans, (-500., -100., 21., 100.)) +
                                   rampmerges.chunks(plans, (21., -100., 500., 100.)))
        total = lambda chunks: sum(roadmarkings.arc(np.array(c['n']))[-1] for c in chunks if c['p'] == 6)
        self.assertAlmostEqual(total(whole), total(split), places=3)
        starts = [c['n'][0][0] for c in whole if c['p'] == 6]
        for c in split:
            if c['p'] == 6 and abs(c['n'][0][0]-21.) > .001:
                self.assertTrue(any(abs(c['n'][0][0]-s) < .001 for s in starts))

    def test_unconnected_opposing_and_elevated_roads_do_not_merge(self):
        for change in ('offset', 'opposing', 'height'):
            source = rows()
            fid, sp, line, lon = source[0]
            if change == 'offset':
                line[:, 1] += 4.
            if change == 'height':
                line[:, 2] += 5.
            if change == 'opposing':
                sp = sp._replace(dir=-1)
            source[0] = fid, sp, line, lon
            self.assertFalse(rampmerges.plans(source))

    def test_ground_context_bridge_and_multiple_lanes(self):
        from types import SimpleNamespace
        for entry in (False, True):
            frame, feats = fixture(entry)
            a = rampmerges.ground(frame, [feats])
            self.assertEqual(len(a), 1)
            b = rampmerges.ground(frame, [feats, feats])
            np.testing.assert_allclose(a[0]['guide'], b[0]['guide'])
            source = rows(entry, count=2)
            tunnel = SimpleNamespace(parts=lambda cells, box: [(fid, sp, p[:, :2], p[:, 2], lon)
                                                               for fid, sp, p, lon in source])
            for chunks in (roads._deck_chunks(source, BOX), roads._tunnel_chunks(tunnel, [], BOX)):
                merge = [c for c in chunks if 'ramp_merge' in c]
                self.assertTrue(merge)
                self.assertTrue(all(c['fixed'] for c in merge))

    def test_taper_meets_surviving_ramp_edges_on_both_sides(self):
        for entry in (False, True):
            for side in (-1, 1):
                source = rows(entry, side=side)
                plans = rampmerges.plans(source)
                fid, sp, line, lon = source[1]
                pieces = rampmerges.trim(fid, roads.extras(sp, line, lon), plans)
                ends = np.array([p[0] for _, _, p in pieces])
                for key in ('guide', 'outer'):
                    self.assertLess(np.linalg.norm(ends-plans[0][key][-1], axis=1).min(), 1e-6)
                self.assertTrue(rampmerges.related('main', 'ramp', plans))
                self.assertTrue(rampmerges.related('ramp', 'main', plans))

    def test_ground_tile_emits_merge_paint(self):
        from test_roads import flat
        frame, feats = fixture(False)
        p = rampmerges.ground(frame, [feats])[0]
        mid = p['guide'][len(p['guide'])//2]
        tx, ty = int(mid[0]//roads.TILE), int(mid[1]//roads.TILE)
        chunks = roads.build_tile(frame, tx, ty, [feats], flat, terrain_paint=False)
        merge = [c for c in chunks if c.get('ramp_merge') == 'exit']
        self.assertTrue(any(c['p'] == 6 for c in merge))
        self.assertTrue(any(c['p'] == 2 for c in merge))

    def test_native_added_and_dropped_lanes_connect_at_full_width(self):
        import mapgeom
        for entry in (False, True):
            for reverse in (False, True):
                frame,f=fixture(entry,reverse)
                f.attrs['lane_count']=np.array([3,3,4 if entry else 2,1],np.int32)
                before=roads.lane_shifts(f)
                p=rampmerges.ground(frame,[f])[0]
                self.assertTrue(p['lane_continuation'])
                self.assertGreater(p['span'][0],3.9)
                self.assertEqual(before,roads.lane_shifts(f))
                i=2 if entry else 1
                sp=roads.road_specs(f)[i]
                ring=roads.ground_parts(f,i)[0]
                e,n=mapgeom.enu_xy(f,frame,ring)
                xyz=np.c_[e,n,np.zeros(len(e))]
                la,lo,_=frame.enu_to_geodetic(e,n,0.)
                sh=roads.shift_at(before[i],lo,la)
                edge=next(line for lk,w,line in roads.extras(sp,xyz,float(lo.mean()),shift=sh)
                          if lk.get('kind')=='edge' and lk['side']==-1)
                np.testing.assert_allclose(p['outer'][0],edge[0 if entry else -1],atol=1e-6)
                self.assertEqual(roads.road_specs(f)[i].lanes,4 if entry else 3)

    def test_layout_cache_refreshes_when_osm_lanes_arrive(self):
        import roadlanes
        frame,f=fixture(False)
        original=rampmerges.ground(frame,[f])
        self.assertIs(original,rampmerges.ground(frame,[f]))
        f.attrs['lane_count']=np.array([3,3,3,2],np.int32)
        roadlanes.invalidate(f)
        updated=rampmerges.ground(frame,[f])
        self.assertIsNot(original,updated)
        self.assertEqual(updated[0]['spec'].lanes,2)
        self.assertGreater(updated[0]['span'][-1],original[0]['span'][-1])

    def test_short_connected_ramp_does_not_erase_mainline_paint(self):
        from test_roads import flat
        f=features([[(-100.,100.),(500.,100.)],[(200.,100.),(207.,96.)]],['motorway']*2,ids=['main','ramp'])
        f.rules['oneway']=rules([(0,1.),(1,1.)],'float');f.rules['subclass']=rules([(1,'link')])
        frame=relocate(f,42.,-85.)
        self.assertFalse(rampmerges.ground(frame,[f]))
        chunks=[c for tx in range(-1,3) for c in roads.build_tile(frame,tx,0,[f],flat,terrain_paint=False)]
        yellow=[np.array(c['n']) for c in chunks if c['m']=='line_yellow']
        for x in np.arange(195.,212.,.25):
            self.assertTrue(any(q[:,0].min()<=x<=q[:,0].max() and q[:,1].min()>101. for q in yellow))
        # The original intersection blocker also erased complete through dashes.
        white=[np.array(c['n']) for c in chunks if c['m']=='line_white']
        self.assertTrue(any(195.<q[:,0].min()<212. and q[:,1].min()>100. for q in white))

    @patch("franceroads.ON", True)
    @patch.object(rampmerges, "EXTEND", 0.)
    @patch("franceroads.french_feature", lambda feats, i: True)
    def test_french_ramp_does_not_clip_first_through_dash_beyond_joint(self):
        from test_roads import flat
        import franceroads
        f = interchange(entrance=True)
        f.attrs['lane_count'] = np.array([4, 4, 4, 1], np.int32)
        frame = relocate(f, 45., 3.)
        chunks = [ch for tx in range(2) for ch in roads.build_tile(frame, tx, 0, [f], flat,
                                                                   country='FR', terrain_paint=False)]
        dashes = [np.asarray(c['n']) for c in chunks if c['m'] == franceroads.PAINT_MATERIAL
                  and abs(c['w'] - .15) < .001 and c['n'] and 299.9 <= c['n'][0][0] < 304.]
        self.assertEqual(len({round(np.mean(p[:, 1])) for p in dashes}), 3)
        self.assertTrue(all(abs(roads._length(p) - 3.) < .01 for p in dashes))

    def test_shifted_deck_merges_stay_on_actual_asphalt(self):
        for side in (-1,1):
            for entry in (False,True):
                source=rows(entry,side=side)
                def geometry(fid,sp,pts):
                    return roads.offset_polyline(pts,np.full(len(pts),-2.)),sp.width
                plans=rampmerges.plans(source,geometry=geometry,pavement=geometry)
                self.assertTrue(plans)
                for p in plans:
                    points=roads.densify(p['outer'],.1)
                    self.assertTrue(rampmerges._supported(points,source,geometry,.15).all())
                chunks=roads._deck_chunks(source,BOX,shift_of=lambda fid,pts:np.full(len(pts),-2.))
                self.assertTrue(any(c.get('ramp_merge') for c in chunks))
                self.assertTrue(all(c['fixed'] for c in chunks))

    @patch("franceroads.ON", True)
    def test_french_ramps_share_the_highway_paint_on_ground_and_decks(self):
        import franceroads

        for entry in (False, True):
            source = [(fid, sp._replace(france=True, state=""), p, 3.02) for fid, sp, p, _ in rows(entry)]
            plans = rampmerges.plans(source)
            self.assertEqual(len(plans), 1)
            common = rampmerges.chunks(plans, BOX)
            dashes = [c for c in common if "dash" in c]
            self.assertTrue(dashes)
            for dash in dashes:
                self.assertEqual(dash["dash"], franceroads.T2)
                self.assertEqual(dash["w"], round(5 * franceroads.unit(source[0][1]), 2))
            deck = [c for c in roads._deck_chunks(source, BOX) if c.get("ramp_merge")]
            self.assertTrue(deck)
            self.assertTrue(all(c["fixed"] and c["m"] == franceroads.PAINT_MATERIAL for c in deck))
            self.assertTrue(all(set(c["paint_fids"]) == {"main", "ramp"} for c in deck))
            fid, sp, path, lon = source[1]
            self.assertFalse(rampmerges.plans([source[0], (fid, sp, path + [0., 0., 5.], lon)]))

    @patch("franceroads.ON", True)
    def test_french_parallel_auxiliary_lane_paints_to_its_end(self):
        # Like the southbound entry at the Aire du Viaduc: the separately
        # mapped lane ends at a bridge while still sharing the main pavement.
        a, b = [(fid, sp._replace(france=True, state=""), p, 3.02) for fid, sp, p, _ in rows(True)]
        fid, sp, _, lon = b
        line = np.array([[0., 0., 10.], [-80., -5.8, 10.], [-200., -5.8, 10.]])
        source = [a, (fid, sp, line, lon)]
        got = rampmerges.plans(source)
        self.assertEqual(len(got), 1)
        self.assertAlmostEqual(got[0]["cut"], roadmarkings.arc(line)[-1])
        self.assertTrue(any("dash" in c for c in rampmerges.chunks(got, BOX)))
        self.assertTrue(rampmerges._supported(got[0]["outer"], source).all())

    @patch("franceroads.ON", True)
    def test_constrained_source_join_uses_actual_auxiliary_lane(self):
        # One through stream gains or sheds a lane where the pavement is
        # almost the same width. Its inner edge stays on the median side.
        for entry in (False, True):
            for reverse in (False, True):
                a, b = rows(entry, reverse)
                main = a[1]._replace(france=True, state="", lanes=4, width=15.1)
                extra = main._replace(lanes=5, width=15.9)
                sign = -1 if entry else 1
                line = np.array([[0., 0., 10.], [sign * 220., 0., 10.]])
                source = [('main', main, line[::sign], 1.),
                          ('wide', extra, (-line * [1., 1., -1.])[::-sign], 1.),
                          ('ramp', b[1]._replace(france=True, state="", width=8.3),
                           np.array([[0., 0., 10.], [sign * 180., -16., 10.]])[::-1 if reverse else 1], 1.)]
                for order in (source, source[::-1]):
                    p, = rampmerges.plans(order)
                    self.assertTrue(p.get('lane_continuation'))
                    self.assertAlmostEqual(p['outer'][0, 1], -7.7)
                    self.assertAlmostEqual(p['guide'][0, 1], -7.7 + 15.4/5)
                    self.assertTrue(rampmerges._supported(p['outer'], source).all())
                    self.assertTrue(rampmerges._supported(p['guide'], source).all())
                    lanes = [({'m':'line_bne_fr_white', 'kind':'lane'}, .15,
                              np.array([[0., y, 10.], [sign * 160., y, 10.]])) for y in (3.65, 0., -3.65)]
                    moved = rampmerges.trim('main', lanes, [p])
                    np.testing.assert_allclose([line[0, 1] for look, w, line in moved],
                                               [7.7 - n*15.4/5 for n in (1, 2, 3)], atol=.01)
                    np.testing.assert_allclose([line[-1, 1] for look, w, line in moved],
                                               [3.65, 0., -3.65])
                    ends, = rampmerges.plans([source[0], source[2]])
                    self.assertFalse(ends.get('lane_continuation'))

    @patch("franceroads.ON", True)
    def test_directed_same_count_width_change_extends_compatible_paint(self):
        main, ramp = rows()
        spec = main[1]._replace(france=True, state="", lanes=4, width=15.2)
        first = ("one", spec, np.array([[0., 0., 10.], [30., 0., 10.]]), 1.)
        second = ("two", spec._replace(width=15.6, dir=-1),
                  np.array([[260., 0., 10.], [30., 0., 10.]]), 1.)
        source = [first, second, ("link", ramp[1]._replace(france=True, state="", width=8.3),
                                  np.array([[0., 0., 10.], [200., -28., 10.]]), 1.)]
        p, = rampmerges.plans(source)
        self.assertEqual(p["mains"], {"one", "two"})
        self.assertFalse(rampmerges.plans([first, ("two", spec, second[2], 1.), source[2]]))
        self.assertFalse(rampmerges.plans([first, ("two", second[1], second[2]+[0.,0.,5.], 1.), source[2]]))

    def test_known_foreign_highways_keep_native_merges(self):
        source=[(fid,sp._replace(state=''),p,-100.) for fid,sp,p,lon in rows()]
        self.assertFalse(rampmerges.plans(source))

    def test_source_join_respects_travel_direction_and_reversed_geometry(self):
        _,sp,p,lon=rows()[0]
        a=('a',sp,np.array([[-100.,0.,10.],[0.,0.,10.]]),lon)
        for reverse in (False,True):
            for opposing in (False,True):
                line=np.array([[0.,0.,10.],[100.,0.,10.]])
                direction=(-1 if reverse else 1)*(-1 if opposing else 1)
                b=('b',sp._replace(dir=direction),line[::-1] if reverse else line,lon)
                joins=rampmerges.through_joins([a,b],roads._going_on([a,b]))
                self.assertEqual(('a','b') in joins,not opposing)


if __name__ == '__main__':
    unittest.main()
