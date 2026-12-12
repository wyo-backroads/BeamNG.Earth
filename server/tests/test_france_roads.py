"""French scenery: real boundary gates, directional paint, models and tile export."""
import os
os.environ.setdefault("BNE_REGIONAL_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "regional"))  # (PR #505's data: the tests' slice)
import json
import math
import os
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "server"), str(ROOT / "tools"), str(Path(__file__).parent)]
import franceroads as fr
import europewalks
import mod_textures_dds
import furniture
import geodesy
import mapgeom
import markings
import poleprofiles
import regionaltraffic
import roadmesh
import roads
import build_french_traffic as assets
from test_roads import features, rules


def spec(width=6., cls="secondary", **kw):
    return roads.Spec(width, "paved", False, cls, france=True, **kw)


def french_features(lines, classes, **kw):
    f = features(lines, classes, **kw)
    frame = geodesy.EnuFrame(49.02127, 7.80967)
    xy = np.concatenate([np.asarray(line)[:, :2] for line in lines])
    la, lo, _ = frame.enu_to_geodetic(xy[:, 0], xy[:, 1], 0.)
    f.lonlat[:] = np.c_[lo, la]
    return f


class FrenchTest(unittest.TestCase):
    def setUp(self):
        on = patch.object(fr, "ON", True)
        on.start()
        self.addCleanup(on.stop)


class WidthTest(FrenchTest):
    def test_rural_defaults_reach_real_spec_and_ai_lanes(self):
        f = french_features([[(0, 0), (200, 0)]] * 3, ["secondary", "tertiary", "unclassified"])
        ss = roads.road_specs(f)
        self.assertEqual([s.width for s in ss], [6., 5., 4.5])
        self.assertTrue(all(s.france for s in ss))
        self.assertTrue(all(roads.lane_layout(s)[1] == 2 for s in ss))
        self.assertTrue(fr.narrow(ss[1]))

    def test_width_and_lanes_from_map_win(self):
        f = french_features([[(0, 0), (200, 0)]] * 3, ["tertiary"] * 3, widths=[(0, 7.2)])
        f.attrs["osm_lanes"] = np.array([None, 3, 2], object)
        ss = roads.road_specs(f)
        self.assertAlmostEqual(ss[0].width, 7.2, places=4)
        self.assertEqual(ss[1].width, 9.)
        self.assertEqual(roads.lane_layout(ss[1])[1], 3)
        self.assertEqual(ss[2].width, 5.)
        self.assertEqual(roads.lane_layout(ss[2])[1], 2)

    def test_measured_width_is_not_replaced_by_fallback(self):
        f = french_features([[(0, 0), (200, 0)]], ["tertiary"])
        got = roads.road_specs(f, widths=lambda fid, ll: (4.2, 1.5))[0]
        self.assertEqual(got.width, 4.2)
        self.assertEqual(got.walk, 1.5)
        self.assertTrue(got.france)

    def test_real_border_and_ambiguous_crossing_keep_upstream(self):
        f = features([[(0, 0), (200, 0)]], ["tertiary"])
        f.lonlat[:] = [[7.79547, 49.06593], [7.80, 49.067]]  # Germany
        self.assertFalse(roads.road_specs(f)[0].france)
        f = french_features([[(0, 0), (200, 0)]], ["tertiary"])
        f.lonlat[-1] = [7.79547, 49.06593]
        self.assertFalse(roads.road_specs(f)[0].france)

    def test_batched_gate_checks_vertices_and_foreign_midpoint(self):
        f = french_features([[(0, 0), (200, 0)]], ["tertiary"])
        with patch("countrybounds.bundled") as bounds:
            codes = bounds.return_value.codes_at
            codes.return_value = ["FR", "FR", "DE"]
            self.assertFalse(fr.french_feature(f, 0))
            codes.assert_called_once()
            expected = np.vstack([f.lonlat, f.lonlat.mean(axis=0)])[:, ::-1]
            np.testing.assert_array_equal(codes.call_args.args[0], expected)

    def test_off_and_on_have_distinct_in_memory_spec_caches(self):
        f = french_features([[(0, 0), (200, 0)]], ["tertiary"])
        on = roads.road_specs(f)[0]
        with patch.object(fr, "ON", False):
            off = roads.road_specs(f)[0]
        self.assertEqual(on.width, 5.)
        self.assertFalse(off.france)
        self.assertNotEqual(on.width, off.width)

    def test_ring_and_divided_roads_not_narrowed(self):
        f = french_features([[(0, 0), (50, 30), (0, 0)]], ["secondary"])
        f.attrs["osm_junction"] = np.array(["roundabout"])
        got = roads.road_specs(f)[0]
        self.assertEqual(got.width, roads.ring_width(None))

    @staticmethod
    def split_ring(*, open_ring=False, opposed=True, widths=(), levels=()):
        angle = np.radians(np.arange(0, 361, 10))
        circle = (16. * np.c_[np.cos(angle), np.sin(angle)]).tolist()
        circle[-1] = circle[0]
        incoming = [(-45., 0.), (-32., -4.), circle[20]]
        # Reversed source geometry with a negative mapped direction.
        outgoing = [(-45., 0.), (-32., 4.), circle[16]]
        arcs = [circle[:10], circle[9:17], circle[16:21], circle[20:29], circle[28:]]
        if open_ring:
            arcs = arcs[:-1]
        lines = [incoming, outgoing, *arcs]
        feats = french_features(lines, ["secondary"] * len(lines), widths=widths, levels=levels)
        feats.rules["oneway"] = rules([(0, 1), (1, -1 if opposed else 1)], "float")
        return feats

    def test_paired_oneway_approaches_use_one_width_in_specs_and_ai(self):
        f = self.split_ring()
        urban = lambda lat, lon: np.ones(np.shape(lat), bool)
        with patch('europewalks.enabled', return_value=True), \
                patch('europewalks._locality', return_value=('Town', 'town')):
            first, second, *_ = roads.road_specs(f, urban)
            measured = roads.road_specs(f, urban, lambda fid, ll: (7., 1.5))[:2]
        self.assertEqual((first.dir, second.dir), (1, -1))
        for s in (first, second, *measured):
            self.assertEqual(s.width, 4.)
            self.assertEqual(roads.lane_layout(s), (4., 1))
            self.assertFalse(s.parking)

    def test_connector_cap_keeps_existing_narrow_village_width(self):
        f = self.split_ring()
        urban = lambda lat, lon: np.ones(np.shape(lat), bool)
        with patch('europewalks.enabled', return_value=True), \
                patch('europewalks.country_for', return_value='FR'), \
                patch('europewalks._locality', return_value=('Village', 'village')):
            variants = roads.road_specs(f, urban)[:2]
        self.assertEqual([spec.width for spec in variants], [3.1, 3.1])

    def test_preserve_authoritative_or_unverified_roundabout_approaches(self):
        f = self.split_ring()
        f.attrs["osm_lanes"] = np.array([2, *([None] * (len(f)-1))], object)
        clipped = self.split_ring()
        clipped.clipped = np.array([True, *([False] * (len(clipped)-1))])
        urban = lambda lat, lon: np.ones(np.shape(lat), bool)
        candidates = (f, clipped, self.split_ring(open_ring=True), self.split_ring(opposed=False),
                      self.split_ring(widths=[(0, 5.3)]), self.split_ring(levels=[(0, 1)]))
        with patch('europewalks.enabled', return_value=True):
            for roads_in in candidates:
                decision = roads.road_specs(roads_in, urban)
                self.assertTrue(all(s is None or s.parking for s in decision[:2]))

    def test_excess_inferred_pavement_leaves_room_on_a_divided_motorway(self):
        road = [[(0, 0), (200, 4), (400, 5)], [(400, 19), (200, 18), (0, 14)]]
        f = french_features(road, ["motorway"] * 2)
        main = spec(14.10, "motorway", oneway=True, lanes=4, median=14.70, dir=1)
        wide = spec(13.66, "motorway", oneway=True, lanes=3, median=14.26, dir=1)
        a, b = fr.adjust_specs(f, [main, wide])
        self.assertEqual((a.width, a.lanes), (main.width, main.lanes))
        self.assertEqual((b.width, b.lanes), (11.7, 3))
        self.assertGreaterEqual(roads.lane_layout(b)[0] / b.lanes, 3.35)

        layer_with_width = french_features(road, ["motorway"] * 2, widths=[(1, 13.66)])
        self.assertEqual(fr.adjust_specs(layer_with_width, [main, wide])[1].width, 13.66)
        f.attrs["osm_width"] = np.array([None, "13.66"], dtype=object)
        self.assertEqual(fr.adjust_specs(f, [main, wide])[1].width, 13.66)

    def test_inferred_median_width_does_not_change_an_unpaired_or_curving_road(self):
        straight = [(0, 0), (200, 0), (400, 0)]
        bent = [(0, 15), (210, 15), (220, 105)]
        f = french_features([straight, bent], ["motorway"] * 2)
        wide = spec(13.66, "motorway", oneway=True, lanes=3, median=14.26, dir=1)
        a, b = fr.adjust_specs(f, [wide._replace(median=None), wide])
        self.assertEqual((a.width, b.width), (wide.width, wide.width))


class PaintTest(FrenchTest):
    line = np.array([[0., 0., 0.], [300., 0., 3.]])

    def test_mre_shape_dimensions_spacing_and_no_edge_or_centre(self):
        out = roads.extras(spec(4.8, "tertiary"), self.line, 7.8, country="FR")
        paint = [(lk, q) for lk, w, q in out if lk.get("kind")]
        self.assertEqual({lk["kind"] for lk, q in paint}, {"mre"})
        self.assertEqual(len(paint), 40)
        # Each half is 10 cm wide, with 25 cm longitudinal sides and 8 cm step.
        a, b = paint[0][1], paint[1][1]
        self.assertAlmostEqual(np.ptp(a[:, 1]), .1)
        self.assertAlmostEqual(np.linalg.norm(a[3, :2] - a[0, :2]), .25)
        self.assertAlmostEqual(b[0, 0] - a[1, 0], .08)
        self.assertAlmostEqual(paint[2][1][:, 0].mean() - a[:, 0].mean(), 15.)
        self.assertTrue(all(lk["polygon"] for lk, q in paint))

    def test_mre_threshold_urban_oneway_and_unpainted_exclusions(self):
        for sp in (spec(5.2), spec(4.8, oneway=True), spec(4.8)._replace(urban=True)):
            self.assertFalse(fr.narrow(sp))
        guided = fr.paint(spec(4.8), self.line, {"lane_markings": "no"})
        self.assertTrue(guided)
        self.assertEqual({lk["kind"] for lk, _, _ in guided}, {"mre"})
        self.assertEqual(fr.paint(spec(6.), self.line, {"lane_markings": "no"}), [])

    def test_no_invented_edges_on_small_departmental_roads(self):
        out = fr.paint(spec(6.), self.line)
        self.assertEqual({lk["kind"] for lk, _, _ in out}, {"centre"})
        self.assertTrue(all(abs(w - .10) < 1e-6 for _, w, _ in out))

    def test_compact_two_way_town_street_keeps_markings_and_driving_lanes_in_agreement(self):
        compact = spec(5.6, "residential", parking=False)._replace(urban=True)
        self.assertEqual(roads.lane_layout(compact), (5.6, 2))
        self.assertEqual({look["kind"] for look, _, _ in fr.paint(compact, self.line)}, {"centre"})
        self.assertEqual(fr.paint(compact, self.line, {"lane_markings": "no"}), [])
        for excluded in (compact._replace(width=5.4), compact._replace(lanes=1),
                         compact._replace(cls="service"), compact._replace(cls="living_street"),
                         compact._replace(width=7.4, street=europewalks.Street(None, None, 1., False))):
            with self.subTest(excluded=excluded):
                self.assertEqual(roads.lane_layout(excluded)[1], 1)
                self.assertEqual(fr.paint(excluded, self.line), [])
        self.assertEqual(roads.lane_layout(compact._replace(france=False))[1], 1)

    def test_single_through_lane_gets_edge_guidance_where_there_is_room(self):
        through = spec(4.25, "secondary", oneway=True, dir=1, kmh=50)
        paint = fr.paint(through, self.line)
        self.assertEqual({look["kind"] for look, _, _ in paint}, {"edge"})
        self.assertEqual({look["side"] for look, _, _ in paint}, {-1, 1})
        self.assertAlmostEqual(fr.stations(paint[0][2])[-1], 3.)
        self.assertEqual(fr.paint(through, self.line, {"lane_markings": "no"}), [])
        for excluded in (through._replace(width=3.5), through._replace(kmh=30), through._replace(link=True),
                         through._replace(urban=True), through._replace(kind="gravel"), through._replace(cls="service")):
            with self.subTest(excluded=excluded):
                self.assertEqual(fr.paint(excluded, self.line), [])

    def test_sparse_narrow_rural_residential_route_gets_guidance_blocks(self):
        through = spec(5., "residential", gap=160.)
        self.assertEqual({look["kind"] for look, _, _ in fr.paint(through, self.line)}, {"mre"})
        self.assertEqual(fr.paint(through._replace(kmh=20), self.line), [])
        self.assertEqual(fr.paint(through._replace(gap=50.), self.line), [])

    def test_primary_edge_t2_and_motorway_t4(self):
        for sp, dash in ((spec(7., "primary"), 3.), (spec(10., "motorway", oneway=True, dir=1), 39.)):
            out = fr.paint(sp, np.array([[0., 0, 0], [200., 0, 0]]))
            edges = [(lk, w, p) for lk, w, p in out if lk["kind"] == "edge"]
            self.assertTrue(edges)
            self.assertEqual({lk["side"] for lk, w, p in edges}, {-1, 1})
            outer = next(p for lk, w, p in edges if lk["side"] == -1)
            self.assertAlmostEqual(outer[-1, 0] - outer[0, 0], dash)

    def test_unassociated_local_markings_keep_their_regular_geometry(self):
        pts = np.array([[0., 0., 0.], [80., 0., 1.], [160., 0., 2.]])
        road = spec(8., "primary")
        regular = fr.paint(road, pts)
        with_taper = fr.paint(road, pts, ws=np.full(len(pts), road.width + 2.),
                              phase=4., lane_growth=(-1, 1, np.ones(len(pts))),
                              edge_axis=pts + [0., .5, 0.])
        self.assertEqual(len(regular), len(with_taper))
        for (lk0, w0, p0), (lk1, w1, p1) in zip(regular, with_taper):
            self.assertEqual((lk0, w0), (lk1, w1))
            np.testing.assert_array_equal(p0, p1)

    def test_motorway_uses_traffic_width_and_not_unmapped_shoulders_as_lanes(self):
        for direction in (1, -1):
            sp = spec(14., "motorway", oneway=True, dir=direction)
            paint = fr.paint(sp, self.line)
            median, = [p for lk, w, p in paint if lk.get("side") == direction]
            self.assertAlmostEqual(fr.stations(median)[-1], 300.)
            lanes = [p for lk, w, p in paint if lk["kind"] == "lane"]
            self.assertEqual({p[0, 1] for p in lanes}, {0.})
            no_shoulder = sp._replace(width=8., lanes=2)
            solid = fr.paint(no_shoulder, self.line)
            self.assertEqual(len([p for lk, _, p in solid if lk["kind"] == "edge"]), 2)
        sp = spec(18., "motorway", oneway=True, dir=1, lanes=3)
        lanes = [(w, p) for lk, w, p in fr.paint(sp, self.line) if lk["kind"] == "lane"]
        import signroads
        drive = sp.width - 2 * fr.edge_inset(sp)
        self.assertAlmostEqual(signroads.spec(sp).drive_width, drive)
        np.testing.assert_allclose([abs(p[0, 1]) for w, p in lanes], drive / 6)
        self.assertTrue(all(abs(w - .15) < 1e-8 for w, _ in lanes))

    def test_mainline_follows_actual_taper_and_uses_lane_section_phase(self):
        pts = np.array([[0., 0., 0.], [80., 0., 1.], [160., 0., 2.]])
        sp = spec(14., "motorway", oneway=True, dir=1, lanes=2, median=15.)
        paint = roads.extras(sp, pts, 1., country="FR", ws=[14., 14., 12.], phase=4.)
        median, = [p for lk, _, p in paint if lk.get("kind") == "edge" and lk.get("side") == 1]
        np.testing.assert_allclose(median[:, 1], [4., 4., 3.])
        lane = next(p for lk, _, p in paint if lk.get("kind") == "lane")
        self.assertAlmostEqual(lane[0, 0], 9.)

    def test_opposite_shoulders_do_not_erase_median_and_lane_drop_joins(self):
        # Like Lintillac, one direction stays two lanes. The other loses
        # a lane at nearly constant pavement width on a separate mapping.
        frame = geodesy.EnuFrame(49.02127, 7.80967)
        sections = [[(235., 110.6), (10., 110.6)], [(10., 100.), (120., 100.)],
                    [(120., 100.), (235., 100.)]]
        f = french_features(sections, ["motorway"]*3, widths=[(0, 14.), (1, 10.), (2, 10.)])
        f.attrs["osm_lanes"] = np.array([2, 2, 1])
        f.rules["oneway"] = rules([(i, 1) for i in range(3)], "float")
        out = roads.build_tile(frame, 0, 0, [f], lambda lat, lon: np.full(np.shape(lat), 10.), country="FR")
        lines = [np.asarray(c["n"]) for c in out if c["m"] == fr.PAINT_MATERIAL and c["w"] > .2]
        inner = [p for p in lines if p[0, 0] < p[-1, 0] and np.min(p[:, 1]) > 100.]
        self.assertEqual(len(inner), 2)
        self.assertAlmostEqual(inner[0][0, 1], 104., delta=.02)
        self.assertAlmostEqual(inner[1][-1, 1], 102., delta=.02)
        np.testing.assert_allclose(inner[0][-1], inner[1][0], atol=.01)
        self.assertTrue(all(np.max(abs(np.diff(p[:, 1]))) < .7 for p in inner))

    def test_standalone_motorway_deck_uses_local_paint_only_across_tile_cut(self):
        sp = roads.Spec(14., "paved", False, "motorway", True, dir=1, lanes=2)
        deck = [("span", sp, np.array([[0., 0., 10.], [110., 0., 16.]]), 1.)]
        def build(box):
            return roads._deck_chunks(deck, box, paint_spec_of=lambda fid, s: s._replace(france=True))
        box = (-1., -20., 111., 20.)
        baseline = roads._deck_chunks(deck, box)
        marked = build(box)
        self.assertEqual([c for c in baseline if c.get("deck")], [c for c in marked if c.get("deck")])
        self.assertTrue(all(c["m"] == fr.PAINT_MATERIAL and c["fixed"] for c in marked if not c.get("deck")))
        for bounds, x in (((-1., -20., 40., 20.), (39., 40.)), ((40., -20., 111., 20.), (40., 42.))):
            lanes = [np.asarray(c["n"]) for c in build(bounds) if c["m"] == fr.PAINT_MATERIAL and c["w"] == .15]
            seam, = [p for p in lanes if np.any(p[:, 0] == 40.)]
            np.testing.assert_allclose(seam[[0, -1], 0], x)
            np.testing.assert_allclose(seam[:, 1], 0.)
            np.testing.assert_allclose(seam[:, 2], 10. + 6. * seam[:, 0]/110., atol=.001)

    def test_motorway_link_marks_a_solid_inner_edge_and_a_tprime3_shoulder(self):
        for cls in ("motorway", "trunk"):
            for direction in (1, -1):
                ramp = spec(8.3, cls, oneway=True, dir=direction, link=True, lanes=1)
                paint = fr.paint(ramp, self.line)
                self.assertTrue(all(look["kind"] == "edge" for look, _, _ in paint))
                inner = [line for look, _, line in paint if look["side"] == direction]
                outer = [line for look, _, line in paint if look["side"] == -direction]
                self.assertEqual(len(inner), 1)
                self.assertAlmostEqual(fr.stations(inner[0])[-1], 300.)
                self.assertEqual(len(outer), 12)
                self.assertAlmostEqual(fr.stations(outer[0])[-1], 20.)
                self.assertAlmostEqual(outer[1][0, 0] - outer[0][-1, 0], 6.)

    def test_ramp_markings_follow_pavement_width_shift_and_dash_origin(self):
        ramp = spec(12., "motorway", oneway=True, dir=1, link=True, lanes=2)
        pts = np.array([[0., 0., 0.], [50., 0., 1.], [100., 0., 2.]])
        widths = np.array([14., 12., 11.])
        paint = roads.extras(ramp, pts, 3., country="FR", ws=widths,
                             shift=np.ones(len(pts)), phase=8.)
        inner = next(line for look, _, line in paint if look.get("kind") == "edge" and look["side"] == 1)
        expected = widths / 2. - fr.edge_inset(ramp)
        np.testing.assert_allclose(inner[:, 1], expected)
        outer = next(line for look, _, line in paint if look.get("kind") == "edge" and look["side"] == -1)
        self.assertAlmostEqual(fr.stations(outer)[-1], 12.)
        first_lane = next(line for look, _, line in paint if look.get("kind") == "lane")
        self.assertAlmostEqual(first_lane[0, 0], 5.)
        np.testing.assert_allclose(first_lane[:, 1], 1.)

    def test_only_paint_an_auxiliary_separator_where_the_lane_fits(self):
        ramp = spec(13.1, "motorway", oneway=True, dir=1, link=True, lanes=2)
        pts = np.array([[0., 0., 0.], [25., 0., .5], [50., 0., 1.]])
        drive, _ = roads.lane_layout(ramp)
        paint = fr.paint(ramp, pts, lane_growth=(-1, 1, np.array([drive, 0., 0.])))
        aux = [(width, line) for look, width, line in paint if look["kind"] == "lane"]
        self.assertTrue(aux)
        self.assertGreaterEqual(aux[0][1][0, 0], 12.5)
        self.assertTrue(all(abs(width - .375) < 1e-8 for width, _ in aux))
        self.assertTrue(any(abs(fr.stations(line)[-1] - 3.) < 1e-8 for _, line in aux))

    def test_mixed_line_is_solid_nearest_forbidden_direction(self):
        for tag, sign in (("forward", -1), ("backward", 1)):
            out = fr.paint(spec(), self.line, {"overtaking:" + tag: "no"})
            solid = [p for lk, w, p in out if lk["kind"] == "centre" and len(p) == 2 and np.ptp(p[:, 0]) > 299]
            self.assertEqual(len(solid), 1)
            self.assertEqual(np.sign(solid[0][:, 1].mean()), sign)
            self.assertGreater(len(out), 10)

    def test_mapped_no_overtaking_is_one_continuous_white_line(self):
        out = fr.paint(spec(), self.line, {"overtaking": "no"})
        self.assertEqual(len(out), 1)
        np.testing.assert_array_equal(out[0][2], self.line)

    def test_osm_directional_value_and_divider_are_honoured(self):
        a = fr.paint(spec(), self.line, {"overtaking": "forward"})
        b = fr.paint(spec(), self.line, {"overtaking:backward": "no"})
        self.assertEqual(len(a), len(b))
        for (_, wa, pa), (_, wb, pb) in zip(a, b):
            self.assertEqual(wa, wb)
            np.testing.assert_array_equal(pa, pb)
        solid = fr.paint(spec(), self.line, {"divider": "solid_line"})
        self.assertEqual(len(solid), 1)

    def test_no_guessed_mre_on_farm_service_roads(self):
        self.assertEqual(fr.paint(spec(3.5, "service"), self.line), [])

    def test_bend_fallback_and_recall_arrows_and_mapped_override(self):
        p = np.array([[0., 0, 0], [300., 0, 0], [300., 300, 0], [600., 300, 0]])
        self.assertEqual(len(fr.bends(p)), 2)
        out = fr.paint(spec(), p)
        self.assertTrue(any(lk["kind"] == "recall" for lk, _, _ in out))
        mapped = fr.paint(spec(), p, {"overtaking": "yes"})
        self.assertFalse(any(lk["kind"] == "recall" for lk, _, _ in mapped))

    def test_paint_phases_and_polygons_translate_with_the_world(self):
        sp = spec(4.8)
        shift = np.array([12340., -8000., 0.])
        a, b = fr.paint(sp, self.line), fr.paint(sp, self.line + shift)
        self.assertEqual(len(a), len(b))
        for (la, wa, pa), (lb, wb, pb) in zip(a, b):
            self.assertEqual((la, wa), (lb, wb))
            np.testing.assert_allclose(pa + shift, pb, atol=1e-8)

    def test_real_tile_build_and_native_mesh_keep_mre(self):
        frame = geodesy.EnuFrame(49.02127, 7.80967)
        f = french_features([[(-300, 100), (600, 100)]], ["tertiary"])
        elev = lambda lat, lon: np.zeros(np.shape(lat))
        chunks = roads.build_tile(frame, 0, 0, [f], elev, country="FR")
        poly = [c for c in chunks if c.get("poly") and c["m"] == fr.PAINT_MATERIAL]
        self.assertTrue(poly)
        self.assertTrue(all(max(p[0] for p in c["poly"]) <= 258.01 for c in poly))
        # Exercise the actual native road-marking mesh builder, not just helpers.
        mesh = roadmesh.build(frame, chunks, elev, (0., 0., 0.))
        self.assertTrue(len(mesh[0]))
        self.assertTrue(np.isfinite(np.asarray(mesh[0])).all())


class TrafficTest(FrenchTest):
    def test_giveway_plaque_is_omitted_near_signals_in_france(self):
        row = ["giveway", 10., 5., 0., 90., 1., 3., 0., 1.]
        out = regionaltraffic.localize([row], lambda *p: "FR")
        self.assertEqual(out[0], ["fr_giveway_m9c", *row[1:6], 2.45, *row[7:]])
        self.assertEqual(row[0], "giveway")
        self.assertEqual(regionaltraffic.localize([row], lambda *p: "DE"), [row])
        for group, height in furniture.SIGNAL_HEIGHTS.items():
            signal = [group, 12., 5., 0., 0., 1., height, 0.]
            self.assertEqual(regionaltraffic.localize([row, signal], lambda *p: "FR"),
                             [["fr_giveway", *row[1:6], 2.45, *row[7:]], signal])

    def junction(self, reverse=False):
        p = np.array([[0., -200, 0], [0., 0, 0]])
        if reverse:
            p = p[::-1]
        return [("one", spec(4., oneway=True, dir=-1 if reverse else 1), p, 7.8),
                ("cross", spec(), np.array([[-100., 0, 0], [0., 0, 0]]), 7.8),
                ("cross2", spec(), np.array([[0., 0, 0], [100., 0, 0]]), 7.8)]

    def test_noentry_placement_is_withdrawn_everywhere(self):
        box = (-300, -300, 300, 300)
        for code in ("FR", "DE", "US"):
            for reverse in (False, True):
                self.assertEqual(regionaltraffic.place(self.junction(reverse), box, lambda *p: code), [])

    def test_degree_two_oneway_continuation_does_not_get_noentry(self):
        rr = self.junction()[:1]
        rr += [("continue", spec(4., oneway=True, dir=1), np.array([[0., 0, 0], [0., 100, 0]]), 7.8)]
        self.assertEqual(regionaltraffic.place(rr, (-300, -300, 300, 300), lambda *p: "FR"), [])

    def test_dangerous_and_successive_bends_have_correct_hand(self):
        box = (-1000, -1000, 1000, 1000)
        for pts, want in (([[0, 0, 0], [300, 0, 0], [300, 300, 0]], {"fr_a1a", "fr_a1b"}),
                          ([[0, 0, 0], [300, 0, 0], [300, 200, 0], [600, 200, 0]], {"fr_a1d"}),
                          ([[0, 0, 0], [300, 0, 0], [300, -200, 0], [600, -200, 0]], {"fr_a1c"})):
            rr = [("curve", spec(), np.asarray(pts, float), 7.8)]
            rows = regionaltraffic.place(rr, box, lambda *p: "FR")
            self.assertEqual({r[0] for r in rows}, want)
            self.assertTrue(all(r[6] == assets.HEIGHTS[r[0]] == 2.23 for r in rows))
            self.assertEqual(regionaltraffic.place(rr, box, lambda *p: "DE"), [])

    def test_bend_warning_grounds_its_taller_post_on_the_visible_shoulder(self):
        line = np.array([[0., 0., 20.], [300., 0., 20.], [300., 300., 20.]])

        def ground(x, y):
            # Only the first roadside slot is below the main verge.
            return np.where((x < 200.) & (y > -4.05) & (y < -3.75), 19., 20.18)

        rows = regionaltraffic.place([("curve", spec(), line, 7.8)], (-100, -100, 400, 400),
                                     lambda *p: "FR", ground=ground)
        forward, = [r for r in rows if r[1] < 200.]
        self.assertAlmostEqual(forward[2], -4.50)
        self.assertAlmostEqual(forward[3], 20.18)
        self.assertEqual(forward[6], 2.23)

    def test_sign_tile_ownership_is_unique_and_order_independent(self):
        rr = self.junction()
        country = lambda *p: "FR"
        whole = regionaltraffic.place(rr, (-300, -300, 300, 300), country)
        parts = regionaltraffic.place(rr, (-300, -300, 0, 300), country)
        parts += regionaltraffic.place(rr, (0, -300, 300, 300), country)
        self.assertEqual(sorted(whole), sorted(parts))
        self.assertEqual(sorted(whole), sorted(regionaltraffic.place(rr[::-1], (-300, -300, 300, 300), country)))

    def test_no_inferred_rural_poles_but_explicit_lighting_remains(self):
        rr = [("country-road", spec(), np.array([[0., 100, 0], [500., 100, 0]]), 7.8)]
        rows = furniture.place(rr, [], (0, 0, 512, 256), pole_profile=poleprofiles.FR_KIT)
        self.assertFalse(any("pole" in r[0] for r in rows))
        lit = furniture.place(rr, [], (0, 0, 512, 256), lighting={"country-road": "yes"})
        self.assertTrue(any(r[0] == "streetlight" for r in lit))

    def test_urban_utility_poles_are_preserved_with_france_mode_on(self):
        rr = [("town-road", spec()._replace(urban=True),
               np.array([[0., 100, 0], [500., 100, 0]]), 7.8)]
        args = (rr, [], (0, 0, 512, 256))
        with patch.object(fr, "ON", False):
            before = furniture.place(*args, pole_profile=poleprofiles.FR_KIT)
        after = furniture.place(*args, pole_profile=poleprofiles.FR_KIT)
        self.assertTrue(any(r[0] in {"fr_wood_pole", "pole_concrete_recessed"} for r in after))
        self.assertEqual(after, before)

    def test_off_has_no_new_signs_or_models(self):
        with patch.object(fr, "ON", False):
            self.assertEqual(regionaltraffic.place(self.junction(), (-300, -300, 300, 300), lambda *p: "FR"), [])


class AssetTest(unittest.TestCase):
    def assert_collada_equal(self, expected, actual):
        """Strict XML/indices/materials and numeric arrays within 1e-12.

        Scalar text is not a portable representation of floating point zero:
        Windows produced -1.1565e-16 where Linux produced -2.313e-16 for a normal.
        Keep this allowance below the exporter's meaningful coordinate precision;
        topology, UVs, normals and positions are still compared, not discarded.
        """
        a, b = ET.fromstring(expected), ET.fromstring(actual)
        tag = "{http://www.collada.org/2005/11/COLLADASchema}float_array"
        aa, bb = list(a.iter(tag)), list(b.iter(tag))
        self.assertEqual(len(aa), len(bb))
        for x, y in zip(aa, bb):
            self.assertEqual(x.attrib, y.attrib)
            av, bv = np.fromstring(x.text or "", sep=" "), np.fromstring(y.text or "", sep=" ")
            self.assertEqual(len(av), int(x.attrib["count"]))
            self.assertEqual(len(bv), int(y.attrib["count"]))
            self.assertTrue(np.isfinite(av).all() and np.isfinite(bv).all())
            np.testing.assert_allclose(av, bv, rtol=0., atol=1e-12, err_msg=x.attrib.get("id"))
            x.text = y.text = ""
        self.assertEqual(ET.tostring(a), ET.tostring(b))

    def test_portable_comparison_accepts_roundoff_and_rejects_asset_changes(self):
        original = ('<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema">'
                    '<geometry id="sign"><float_array id="normal" count="3">'
                    '-2.313e-16 -1 0</float_array><triangles material="white">'
                    '<p>0 1 2</p></triangles></geometry></COLLADA>')
        self.assert_collada_equal(original, original.replace('-2.313e-16', '-1.1565e-16'))
        for changed in (original.replace('-2.313e-16', '0.001'),
                        original.replace('-1 0</float_array>', '-0.99 0</float_array>'),
                        original.replace('0 1 2</p>', '0 2 1</p>'),
                        original.replace('material="white"', 'material="red"'),
                        original.replace('count="3"', 'count="4"')):
            with self.subTest(changed=changed), self.assertRaises(AssertionError):
                self.assert_collada_equal(original, changed)

    def test_models_front_faces_uv_height_materials_and_lods(self):
        materials = json.loads((assets.OUT / "main.materials.json").read_text())
        materials.update(json.loads((assets.OUT.parent / 'regional_signs/main.materials.json').read_text()))
        ns = {"c": "http://www.collada.org/2005/11/COLLADASchema"}
        for kind in assets.MODELS:
            mesh = assets.model(kind)
            p = np.asarray(mesh.p)
            self.assertTrue(np.isfinite(p).all())
            self.assertAlmostEqual(p[:, 2].max(), assets.HEIGHTS[kind], places=3)
            self.assertTrue(set(mesh.tri) <= set(materials))
            if kind in assets.YIELDS:
                face_tri = [tri for material in mesh.tri if material != 'bne_sign_metal' for tri in mesh.tri[material]]
            else:
                face_tri = mesh.tri["bne_frt_" + kind]
            self.assertTrue(all(np.cross(p[b] - p[a], p[c] - p[a])[1] < 0 for a, b, c in face_tri))
            used = {i for tri in face_tri for i in tri}
            if kind.startswith("fr_a1"):
                self.assertAlmostEqual(np.ptp(p[list(used), 0]), .90)
                self.assertAlmostEqual(p[list(used), 2].min(), 1.45, places=2)
            self.assertTrue(all(-1e-12 <= mesh.uv[i][0] <= 1 + 1e-12 and
                                -1e-12 <= mesh.uv[i][1] <= 1 + 1e-12 for i in used))
            xml = ET.parse(assets.OUT / ("bne_" + kind + ".dae"))
            self.assertEqual(len(xml.findall(".//c:geometry", ns)), 4)
            for material in set(mesh.tri):
                stage = materials[material]["Stages"][0]
                for field in ('baseColorMap', 'opacityMap'):
                    if stage.get(field):
                        self.assertTrue(mod_textures_dds.is_shipped(assets.ROOT / 'mod/beamng_earth' / stage[field].lstrip('/')))

    def test_mirrored_symbols_and_text_accent_are_shipped(self):
        from PIL import Image, ImageOps
        for a, b in (("fr_a1a", "fr_a1b"), ("fr_a1c", "fr_a1d")):
            np.testing.assert_array_equal(np.asarray(assets.texture(a)), np.asarray(ImageOps.mirror(assets.texture(b))))
        panel = mod_textures_dds.open_texture(assets.OUT / "m9c.color.dds")      # (a DDS made at install from its source)
        self.assertEqual(panel.size, (512, 512))
        self.assertGreater(np.count_nonzero(np.asarray(panel)[60:200, :, 0] < 100), 1000)

    def test_m9c_text_uses_fixed_glyphs_without_a_system_font_renderer(self):
        from PIL import ImageFont
        self.assertEqual(assets.M9C_ROWS, (("CÉDEZ LE", .28), ("PASSAGE", .70)))
        glyphs, _ = assets.font_atlas()
        self.assertGreater(glyphs['É']['bounds'][3], glyphs['E']['bounds'][3])
        expected = np.asarray(assets.texture("m9c"))
        with patch.object(ImageFont, "truetype", side_effect=OSError("font renderer unavailable")):
            actual = np.asarray(assets.texture("m9c"))
        np.testing.assert_array_equal(expected, actual)

    def test_generator_reproduces_shipped_assets_ignoring_newlines(self):
        with tempfile.TemporaryDirectory() as tmp:
            assets.build(Path(tmp))
            generated = sorted(Path(tmp).iterdir())
            self.assertEqual(len(generated), len(assets.MODELS) + len(assets.KINDS) + 2)
            for got in generated:
                # (the tool draws PNGs; the mod ships them as DDS, tools/mod_textures_dds.py)
                src = assets.OUT / mod_textures_dds.shipped(got.name)
                with self.subTest(asset=got.name):
                    self.assertTrue(mod_textures_dds.is_shipped(src))
                    if src.suffix == ".dae":
                        self.assert_collada_equal(src.read_text(encoding="utf-8"), got.read_text(encoding="utf-8"))
                    elif src.suffix == ".json":
                        self.assertEqual(json.loads(src.read_text(encoding="utf-8")),
                                         mod_textures_dds.shipped(json.loads(got.read_text(encoding="utf-8"))))
                    elif src.suffix == ".dds":
                        self.assertGreater(mod_textures_dds.texture_psnr(got, src), 45.0, got.name)
                    else:
                        self.fail("Unexpected generated asset: " + got.name)


class RetainedTest(FrenchTest):
    def test_replaced_interchange_paint_invalidates_stale_french_content_and_skin(self):
        import blockworker as bw
        import geotiles
        import revisit

        def cache_pair(lat, lon, country):
            tile = geotiles.geobox(*geotiles.tile_of(lat, lon))
            content = bw._geo_content_key(tile.key, 15, False, False, False, False, 0.,
                                          None, country, md=(), rules=())
            return content, bw._skin_key(content, lat, lon, 15, True, 0., None)

        france = (44.096, 3.018, None)  # The region of a road matters even without a tile country.
        foreign = (52.52, 13.405, "DE")
        with patch.object(revisit, "code_key", return_value="same-code"), patch.object(bw, "_ground_rules", return_value=()):
            with patch.object(bw, "_fr_road_paint_key", return_value=()):
                legacy_france, legacy_foreign = map(lambda site: cache_pair(*site), (france, foreign))
            for old, new in zip(legacy_france, cache_pair(*france)):
                self.assertNotEqual(old, new)
            self.assertEqual(legacy_foreign, cache_pair(*foreign))
            with patch.object(fr, "ON", False):
                self.assertFalse(bw._fr_road_paint_key(geodesy.EnuFrame(*france[:2]), (-10, -10, 10, 10), "FR"))

    def test_prebuild_reuse_and_skin_rebase_keep_small_paint_polygons(self):
        # Reuse the production worker fixture, with a rural tertiary rather than
        # the earlier kit's urban residential test road.
        from test_regional_geotiles import RegionalGeoTest
        import blockworker as bw
        import cdae
        RegionalGeoTest.setUp(self)
        bw._s.md.feats.attrs["class"] = np.array(["tertiary"])
        bw._s.surface.urban = lambda lat, lon: np.zeros(np.shape(lat), bool)
        pre = self.root / "pre"
        pre.mkdir()
        key = bw.prebuild_geo(self.gx, self.gy, 15, str(pre), True, False, False,
                             False, 0., None, "FR", pole_profile=self.profile)
        self.assertIsNotNone(key)
        out = self.root / "live"
        with patch.object(bw, "_tile_parts", side_effect=AssertionError("must reuse prebuilt content")):
            RegionalGeoTest.content(self, out, self.profile)
        names = bw.geo_names(self.tile.key)
        source = (out / names["inputs"]).read_bytes()
        inputs = pickle.loads(source)
        paint = [c for c in inputs["chunks"] if c.get("poly") and c["m"] == fr.PAINT_MATERIAL]
        self.assertTrue(paint)
        self.assertTrue(all(len(c["poly"]) <= 6 for c in paint))
        with patch.object(bw, "_geo_inputs", {}):
            for aid, lon in ((1, 7.816), (2, 8.02)):
                bw._geo_skin(aid, 49.026, lon, 15, self.gx, self.gy, str(out), "/test", True, 0., 1 / 32,
                             lambda: self.fail("disk inputs should suffice"))
                data = json.loads((out / bw.geo_names(self.tile.key, aid)["json"]).read_text())
                mesh = cdae.read(out / Path(data["road"]["shape"]).name)
                self.assertIn(fr.PAINT_MATERIAL, {m["name"] for m in mesh["materials"]})
        self.assertEqual(source, (out / names["inputs"]).read_bytes())

    def test_startup_flag_separates_persistent_cache_keys(self):
        code = "import sys;sys.path.insert(0,'server');import revisit;print(revisit.code_key())"
        keys = []
        for value in ("off", "on"):
            env = dict(os.environ, BNE_FR_ROADS=value)
            keys.append(subprocess.check_output([sys.executable, "-c", code], cwd=ROOT, env=env, text=True).strip())
        self.assertNotEqual(*keys)


def osm_example(way_id):
    """Real OSM geometry/tags; converted to the same joined feature schema."""
    import railtags
    data = json.loads((Path(__file__).parent / "fixtures/france_road_examples.json").read_text(encoding="utf-8"))
    row = data["ways"][str(way_id)]
    ll = np.asarray(row["lonlat"], float)
    tags = row["tags"]
    f = features([np.zeros((len(ll), 2))], [tags["highway"]], surfaces=[(0, tags.get("surface", "asphalt"))])
    f.lonlat[:] = ll
    f.attrs["src_record"] = np.array(["w" + str(way_id) + "@0"])
    if "lanes" in tags:
        f.attrs["osm_lanes"] = np.array([int(tags["lanes"])])
    for key in railtags.LANE_COLUMNS:
        if key in tags:
            f.attrs[railtags.lane_attr(key)] = np.array([tags[key]])
    return f, tags


class RenderingRegressionTest(FrenchTest):
    def test_compact_local_street_paint_survives_production_tile_build(self):
        frame = geodesy.EnuFrame(49.02127, 7.80967)
        lines = [[(-40, 80), (310, 80)], [(-40, 170), (310, 170)]]
        f = french_features(lines, ["unclassified", "unclassified"], widths=[(0, 5.8), (1, 5.8)])
        f.attrs["osm_lane_markings"] = np.array(["", "no"])
        town = lambda la, lo: np.ones(np.shape(la), bool)
        chunks = roads.build_tile(frame, 0, 0, [f], lambda la, lo: np.zeros(np.shape(la)),
                                  urban_fn=town, country="FR")
        paint = [c for c in chunks if c["m"] == fr.PAINT_MATERIAL and c["n"]]
        self.assertGreater(len(paint), 20)
        self.assertTrue(all(abs(n[1] - 80.) < .05 for c in paint for n in c["n"]))

    def test_d503_real_lane_markings_no_still_gets_guidance_blocks(self):
        for way in (24651289, 24651290, 754913915, 754913916):
            f, raw = osm_example(way)
            self.assertEqual(raw["lane_markings"], "no")
            sp = roads.road_specs(f)[0]
            frame = geodesy.EnuFrame(*f.lonlat[0, ::-1])
            e, n, _ = frame.geodetic_to_enu(f.lonlat[:, 1], f.lonlat[:, 0], 0.)
            out = fr.paint(sp, np.c_[e, n, np.zeros(len(e))], roads.lane_tags(f, 0))
            self.assertTrue(out)
            self.assertEqual({lk["kind"] for lk, _, _ in out}, {"mre"})

    def test_boulevard_real_three_lane_tags_keep_two_short_dash_rows(self):
        f, raw = osm_example(101290249)
        sp = roads.road_specs(f, urban_fn=lambda la, lo: np.ones(np.shape(la), bool))[0]
        self.assertTrue(sp.urban)
        self.assertEqual(sp.lanes, 3)
        pts = np.array([[0., 100, 0], [150., 100, 0]])
        out = fr.paint(sp, pts, roads.lane_tags(f, 0))
        self.assertEqual({lk["kind"] for lk, _, _ in out}, {"centre", "lane"})
        for lk, width, run in out:
            self.assertLessEqual(fr.stations(run)[-1], 1.50001)
            kept = roads.cut_outside(run, [(np.array([[0., 250.], [150., 250.]]), 4.)], min_piece=.02)
            self.assertEqual(len(kept), 1)

    def test_short_urban_dashes_survive_the_complete_multi_road_tile(self):
        frame = geodesy.EnuFrame(49.02127, 7.80967)
        f = french_features([[(-200, 100), (600, 100)], [(-200, 210), (600, 210)]], ["primary", "primary"])
        chunks = roads.build_tile(frame, 0, 0, [f], lambda la, lo: np.zeros(np.shape(la)),
                                  urban_fn=lambda la, lo: np.ones(np.shape(la), bool), country="FR")
        short = [c for c in chunks if c["m"] == fr.PAINT_MATERIAL and len(c["n"]) >= 2
                 and .5 < fr.stations(np.asarray(c["n"]))[-1] < 1.6]
        self.assertGreater(len(short), 50)

    def test_straight_map_splits_do_not_make_holes_in_a_continuous_line(self):
        frame = geodesy.EnuFrame(49.02127, 7.80967)
        f = french_features([[(-200, 100), (128, 100)], [(128, 100), (600, 100)]], ["secondary"] * 2)
        f.attrs["osm_overtaking"] = np.array(["no", "no"])
        chunks = roads.build_tile(frame, 0, 0, [f], lambda la, lo: np.zeros(np.shape(la)), country="FR")
        intervals = sorted((min(q[0] for q in c["n"]), max(q[0] for q in c["n"]))
                           for c in chunks if c["m"] == fr.PAINT_MATERIAL and c["n"])
        self.assertTrue(intervals)
        self.assertTrue(any(a <= 128.001 and b >= 127.999 for a, b in intervals))
        for (_, end), (start, _) in zip(intervals, intervals[1:]):
            self.assertLessEqual(start - end, .005)

    def test_continuations_do_not_remove_crossing_road_blockers(self):
        sp = spec()
        rr = [("a", sp, np.array([[-100., 0, 0], [0., 0, 0]]), 7.8),
              ("b", sp, np.array([[0., 0, 0], [100., 0, 0]]), 7.8),
              ("cross", sp, np.array([[0., 0, 0], [0., 100, 0]]), 7.8)]
        self.assertEqual(fr.continuations(rr), {("a", "b"), ("b", "a")})

    def test_d27_reference_is_mixed_and_handles_reversed_feature_geometry(self):
        f, raw = osm_example(15954261)
        self.assertEqual(raw["old_ref"], "D 27")
        sp = roads.road_specs(f)[0]
        tags = roads.lane_tags(f, 0)
        self.assertEqual(tags["overtaking:forward"], "no")
        frame = geodesy.EnuFrame(*f.lonlat[0, ::-1])
        x, y, _ = frame.geodetic_to_enu(f.lonlat[:, 1], f.lonlat[:, 0], 0.)
        pts = np.c_[x, y, np.zeros(len(x))]
        out = fr.paint(sp, pts, tags)
        self.assertFalse(any(lk["kind"] == "edge" for lk, _, _ in out))
        solid = max(out, key=lambda r: fr.stations(r[2])[-1])[2]
        self.assertGreater(fr.stations(solid)[-1], 3000)
        f.lonlat[:] = f.lonlat[::-1].copy()
        reverse_tags = roads.lane_tags(f, 0)
        self.assertEqual(reverse_tags["overtaking:backward"], "no")
        reverse = fr.paint(sp, pts[::-1], reverse_tags)
        reverse_solid = max(reverse, key=lambda r: fr.stations(r[2])[-1])[2]
        np.testing.assert_allclose(solid[::-1], reverse_solid, atol=1e-8)
        f.attrs["osm_overtaking"] = np.array(["yes"])
        self.assertEqual(roads.lane_tags(f, 0)["overtaking"], "yes")

    @staticmethod
    def heights_at(points, tris, xy):
        a, b, c = points[tris[:, 0]], points[tris[:, 1]], points[tris[:, 2]]
        v, w = b[:, :2] - a[:, :2], c[:, :2] - a[:, :2]
        det = v[:, 0] * w[:, 1] - v[:, 1] * w[:, 0]
        heights = []
        for q in xy:
            d = q - a[:, :2]
            s = (d[:, 0] * w[:, 1] - d[:, 1] * w[:, 0]) / det
            t = (v[:, 0] * d[:, 1] - v[:, 1] * d[:, 0]) / det
            inside = (s >= -1e-8) & (t >= -1e-8) & (s + t <= 1 + 1e-8)
            z = a[:, 2] + s * (b[:, 2] - a[:, 2]) + t * (c[:, 2] - a[:, 2])
            heights.append(np.max(z[inside]) if inside.any() else np.nan)
        return np.array(heights)

    def test_paint_is_above_actual_asphalt_triangles_on_quantized_crossfall(self):
        frame = geodesy.EnuFrame(49.01471, 7.79754)
        def elev(la, lo):
            _, north, _ = frame.geodetic_to_enu(la, lo, 0.)
            return np.maximum(north, 0) * .0105
        chunks = [{"m": material, "w": width, "p": 2, "tl": 1., "n": [[0., 0, 0], [40., 0, 0]]}
                  for material, width in (("road_asphalt_2lane", 8.), (fr.PAINT_MATERIAL, .1))]
        p, t, _, mats, tm = roadmesh.build(frame, chunks, elev, (0., 0., 0.), lift=.025, follow=True, q=1 / 32)
        xy = np.c_[np.linspace(.2, 39.8, 100), np.zeros(100)]
        base = self.heights_at(p, t[tm == mats.index("road_asphalt_2lane")], xy)
        paint = self.heights_at(p, t[tm == mats.index(fr.PAINT_MATERIAL)], xy)
        self.assertTrue(np.isfinite(base).all() and np.isfinite(paint).all())
        # (over the asphalt everywhere, by millimetres: the user, 2026-11-11, "i want to make them virtualy the same
        # height of the road": roadmesh.LIFT mark 2 mm)
        self.assertGreater(float(np.min(paint - base)), .001)

    def test_geometric_paint_is_opaque_and_registered_for_road_tiles(self):
        materials = json.loads((assets.OUT / "main.materials.json").read_text())
        paint = materials[fr.PAINT_MATERIAL]
        self.assertFalse(paint["translucent"])
        self.assertNotIn("opacityMap", paint["Stages"][0])
        lua = (ROOT / "mod/beamng_earth/lua/ge/extensions/beamngEarth/roads.lua").read_text()
        self.assertIn("/fr_traffic/main.materials.json", lua)


if __name__ == "__main__":
    unittest.main()
