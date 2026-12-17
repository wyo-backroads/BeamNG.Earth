"""A merged mainline can extend beyond its primary OSM way's map cell."""
import tempfile
from threading import RLock
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from test_lanesections import FRAME, enu, highway, merged
from test_roadlayercache import layer
import frmotorwaylanes
import franceroads
import lanesections
import mapdata
import osmtags
import railtags
import roadlayercache
import roads


def missing(reverse=False, *, link=False):
    f = highway([[(0., 0.), (350., 0.), (500., 0.)]], direction=-1 if reverse else 1, link=link)
    osmtags.join(f, {})
    rows = np.empty(1, object)
    rows[0] = [(0., .7, "1", {}), (.7, 1., "2", {"lanes": "5", "turn:lanes": "none|none|none|none|slight_right"})]
    f.attrs[railtags.LANE_PARTS] = rows
    return f


@patch.object(franceroads, "ON", True)
class FrenchWayCounts(unittest.TestCase):
    def test_out_of_cell_primary_count_reaches_native_sections_and_paint(self):
        for reverse in (False, True):
            f = missing(reverse)
            self.assertIs(lanesections.split(f), f)
            with patch.object(franceroads, "french_feature", return_value=True), \
                    patch.object(frmotorwaylanes, "_counts", return_value={"motorway": {"1": 4}}):
                md = SimpleNamespace(_lock=RLock(), osm_tags_build=lambda: "base")
                got = mapdata.MapData._lane_sections(md, None, "roads", "demand", FRAME, f)
                self.assertEqual(len(got), 2)
                specs = roads.road_specs(got)
                self.assertEqual([sp.lanes for sp in specs], [4, 5])
                for i, sp in enumerate(specs):
                    ll, line = enu(got, i)
                    self.assertEqual(sp.dir, -1 if reverse else 1)
                    strokes = roads.extras(sp, line, ll[:, 0].mean(), country="FR")
                    stripe = [p for look, w, p in strokes if look.get("kind") == "lane"]
                    self.assertEqual(len({round(np.mean(p[:, 1]), 1) for p in stripe}), sp.lanes-1)

    def test_index_never_overrides_local_or_unrelated_sources(self):
        with patch.object(franceroads, "french_feature", return_value=True), \
                patch.object(frmotorwaylanes, "_counts", return_value={"motorway": {"1": 4}}):
            f = merged()
            frmotorwaylanes.supplement(f)
            self.assertEqual(f.attrs["lane_count"][0], 3)
            different = missing()
            different.attrs["src_record"][0] = "w2@1"
            tagged = missing()
            tagged.attrs["osm_lane_total"] = np.array(["3"])
            for f in (missing(link=True), different, tagged):
                frmotorwaylanes.supplement(f)
                self.assertTrue(np.isnan(f.attrs["lane_count"][0]))
            with patch.object(franceroads, "french_feature", return_value=False):
                f = missing()
                frmotorwaylanes.supplement(f)
                self.assertTrue(np.isnan(f.attrs["lane_count"][0]))

    def test_primary_index_invalidates_decoded_lane_sections(self):
        md = SimpleNamespace(_dec_stamp=lambda *args: "same", osm_tags_build=lambda: "base")
        with tempfile.TemporaryDirectory() as folder, patch.object(mapdata, "MIRROR_MB", 32), \
                patch.object(roadlayercache, "ON", True), patch.object(lanesections, "ON", True):
            def key():
                return mapdata.MapData._dec_key(md, "0", "roads", {})[0]
            before = key()
            self.assertIn(frmotorwaylanes.identity(), before)
            path = folder + "/5.dec"  # The decoded-roads mirror accepts numbered .dec folders.
            self.assertGreater(roadlayercache.store(path, before, layer(), []), 0)
            self.assertIsNotNone(roadlayercache.load(path, before, lambda cell: None))
            with patch.object(frmotorwaylanes, "_digest", return_value="other"):
                self.assertIsNone(roadlayercache.load(path, key(), lambda cell: None))
            with patch.object(franceroads, "ON", False):
                self.assertIsNone(roadlayercache.load(path, key(), lambda cell: None))
