"""World setting, shared structures, weak evidence, warm decodes and a recovering tag source."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import experimental
import franceroads
import geodesy
import mapcells
import mapdata
import netfetch
import rails
import railtags
import railvisibility
import railways
import roadlayercache
import roads
import srvrestart
from test_roads import features

KEY = mapcells.cell_of(46., 3.)
FRAME = geodesy.EnuFrame(*KEY.center())
SWITCH = "showAbandonedRailways"
ENV = "BNE_SHOW_ABANDONED_RAILWAYS"


def layer(y, road=True, flags=()):
    lines = [[(-220., north), (230., north)] for north in y]
    n = len(lines)
    cls, sub = ["standard_gauge"] * n, ["rail"] * n
    if road:
        cls.append("secondary")
        sub.append("road")
        lines.append([(50., -50.), (50., 240.)])
    f = features(lines, cls, subtypes=sub, flags=flags)
    lat, lon, _ = FRAME.enu_to_geodetic(*np.asarray(lines).reshape(-1, 2).T, 0.)
    f.lonlat = np.c_[lon, lat]
    return f.localize(FRAME)


def ground(xy):
    return np.zeros(len(xy))


class WorldPreference(unittest.TestCase):
    def test_file_supervisor_worker_and_revisit(self):
        proc = """import json, railvisibility, revisit
print(json.dumps([railvisibility.hidden(), revisit.switches_key(), revisit.plans_switches_key()]))"""
        base = {k: v for k, v in os.environ.items() if k != ENV}
        base.update(BNE_FR_ROADS="on", PYTHONPATH=str(Path(mapdata.__file__).parent))
        keys = []
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, *experimental.SETTINGS_FILE)
            path.parent.mkdir()
            for d, visible in [(None, False), ({"version": 4, SWITCH: True}, True), ({"version": 5, SWITCH: False}, False)]:
                if d is not None:
                    path.write_text(json.dumps(d))
                config = experimental.read_settings(folder)
                env = dict(base)
                experimental.apply(env, folder)
                srvrestart.supervisor_env(env, config, base)
                started, fixed = srvrestart.start_view(folder, environ=env, square=1)
                self.assertEqual(started[SWITCH], visible)
                self.assertNotIn(SWITCH, fixed)
                child = subprocess.check_output([sys.executable, "-c", proc], env=env)
                hidden, final, plans = json.loads(child)
                self.assertEqual(hidden, not visible)
                keys.append((final, plans))
        self.assertEqual(keys[0], keys[2])
        self.assertNotEqual(keys[0][0], keys[1][0])
        self.assertNotEqual(keys[0][1], keys[1][1])


class Visibility(unittest.TestCase):
    def setUp(self):
        for mod, name, value in [(franceroads, "ON", True), (railvisibility, "SHOW", False)]:
            p = patch.object(mod, name, value)
            p.start()
            self.addCleanup(p.stop)

    def test_positive_evidence_only(self):
        f = layer(range(13), flags=[(0, "is_abandoned"), (1, "is_abandoned", 0., .85),
                                    (1, "is_abandoned", 0., .7), (2, "is_abandoned", .6, 1.),
                                    (2, "is_abandoned", 0., .6), (3, "is_abandoned"), (4, "is_abandoned"),
                                    (5, "is_abandoned"), (6, "is_disused"), (7, "is_abandoned"),
                                    (8, "is_under_construction"), (9, "is_abandoned"),
                                    (12, "was_is_abandoned"), (13, "is_abandoned")])
        f.attrs["osm_railway"] = np.array(["", "", "", "rail", "disused", "preserved", "abandoned", "abandoned",
                                           "abandoned", "unknown", "abandoned", "abandoned", "", "abandoned"])
        f.attrs["osm_usage"] = np.array(["tourism" if i == 7 else "" for i in range(len(f))])
        f.attrs["osm_railway:preserved"] = np.array(["yes" if i == 10 else "" for i in range(len(f))])
        self.assertIn("railway:preserved", railtags.rail_columns())
        out = railvisibility.filter_layer(f, FRAME)
        self.assertEqual(set(f.ids) - set(out.ids), {"id000", "id002", "id011"})
        self.assertEqual(out.attrs["subtype"][-1], "road")
        self.assertIs(railvisibility.filter_layer(out, FRAME), out)
        with patch.object(railvisibility, "SHOW", True):
            self.assertIs(railvisibility.filter_layer(f, FRAME), f)
        with patch.object(franceroads, "ON", False):
            self.assertIs(railvisibility.filter_layer(f, FRAME), f)
        f.lonlat[0] = (12., 55.)
        self.assertIn("id000", railvisibility.filter_layer(f, FRAME).ids)
        f.lonlat[:] = (12., 55.)
        self.assertIs(railvisibility.filter_layer(f, FRAME), f)

    def test_active_shared_crossing_and_converted_path(self):
        f = layer([100., 105., 160.], flags=[(0, "is_abandoned"), (2, "is_abandoned")])
        f.attrs["osm_highway"] = np.array(["", "", "cycleway", ""])
        f.attrs["class"][3] = "cycleway"
        f.attrs["osm_railway"] = np.array(["", "rail", "abandoned", ""])
        f._rail_nodes = [(*FRAME.enu_to_geodetic(50., y, 0.)[:2][::-1], {"railway": "level_crossing"})
                         for y in (100., 160.)]
        out = railvisibility.filter_layer(f, FRAME)
        self.assertEqual(out._rail_nodes, f._rail_nodes[:1])
        self.assertEqual(list(out.ids), ["id001", "id003"])
        self.assertEqual(out.attrs["class"][1], "cycleway")
        out.attrs["class"][1] = "secondary"
        self.assertTrue(railways.crossing_props(FRAME, 0, 0, [out], ground, country="FR"))
        mesh = railways.tile_mesh(FRAME, 0, 0, [out], ground)
        self.assertIsNotNone(railways.collision_mesh(mesh))
        # Duplicating the same source cell on a seam adds neither a second track nor a second set of props.
        self.assertEqual(len(railways.tile_mesh(FRAME, 0, 0, [out, out], ground)[1]), len(mesh[1]))
        self.assertEqual(railways.crossing_props(FRAME, 0, 0, [out, out], ground, country="FR"),
                         railways.crossing_props(FRAME, 0, 0, [out], ground, country="FR"))

    def test_independent_bridge_survives_with_solid_rails(self):
        f = layer([90., 96.], road=False, flags=[(0, "is_abandoned"), (0, "is_bridge"), (1, "is_bridge")])
        keep = railvisibility.filter_layer(f, FRAME)
        self.assertEqual(list(keep.ids), ["id001"])
        self.assertEqual(keep.rules["flags"].for_feature(0), [("is_bridge", 0., 1.)])
        with patch.object(railways, "RAIL_COLLIDE", True):
            for tx in (0, -1):
                out = railways.tile_mesh(FRAME, tx, 0, [keep], ground)
                collider = railways.collision_mesh(out)
                self.assertIsNotNone(collider)
                self.assertLess(len(collider[1]),
                                len(railways.collision_mesh(railways.tile_mesh(FRAME, tx, 0, [f], ground))[1]))

    def test_no_orphaned_rail_assets_or_grade(self):
        f = layer([72., 120.], flags=[(0, "is_abandoned"), (1, "is_abandoned")])
        f.attrs["class"][1] = "tram"
        out = railvisibility.filter_layer(f, FRAME)
        self.assertEqual(out.attrs["subtype"].tolist(), ["road"])
        for tx in (-1, 0):
            self.assertIsNotNone(railways.tile_mesh(FRAME, tx, 0, [f], ground))
            furniture = []
            self.assertIsNone(railways.tile_mesh(FRAME, tx, 0, [out], ground, furniture=furniture))
            self.assertFalse(furniture)
            self.assertFalse(rails.tile_chunks(FRAME, tx, 0, [out]))
            self.assertFalse(railways.crossing_props(FRAME, tx, 0, [out], ground, country="FR"))
            self.assertFalse(railways.grade_plans(FRAME, [out], roads.tile_bbox(tx, 0), lambda lat, lon: np.zeros_like(lat)))

    def maps(self, folder, source):
        data = mapdata.MapData(folder, fetcher=netfetch.Fetcher(offline=True))
        self.addCleanup(data.close)
        self.addCleanup(lambda: data.pool.shutdown(wait=True))
        data.rail_tags = data.lane_tags = data.drive_tags = None
        data.layer_arrays = lambda *a: (source, True)
        data._dec_stamp = lambda *a: "fixture"
        data.osm_tags_build = lambda *a, **kw: "fixture"

        def joined(key, f, *args):
            f._osm_built = "fixture"
            return f, True, False

        data._osm_join = joined
        return data

    def test_cache_after_restart_travel_and_fallback(self):
        source = dict(layer([65.], flags=[(0, "is_abandoned")]).to_arrays(""), provenance="{}")
        keys = []
        with tempfile.TemporaryDirectory() as folder:
            for show in (False, False, True, False):
                with patch.object(railvisibility, "SHOW", show):
                    data = self.maps(folder, source)
                    keys.append(data._dec_key(KEY, "roads", source)[0])
                    with patch.object(data, "_osm_join", wraps=data._osm_join) as join:
                        first = data.cell(KEY, ("roads",)).layers["roads"]
                        self.assertEqual(len(first), 1 + int(show))
                        self.assertTrue(roadlayercache.flush(5))
                        self.assertIs(data.cell(KEY, ("roads",)).layers["roads"], first)
                        self.assertEqual(join.call_count, int(len(keys) != 2))
                        far = mapcells.cell_of(47., 2.)
                        self.assertIsNot(data.cell(far, ("roads",)).layers["roads"], first)
                        self.assertIs(data.cell(KEY, ("roads",)).layers["roads"], first)
                        self.assertTrue(roadlayercache.flush(5))
            self.assertEqual(keys[0], keys[-1])
            self.assertNotEqual(keys[0], keys[2])
            fallback = self.maps(folder, mapdata.StandIn(source))
            self.assertEqual(len(fallback.cell(KEY, ("roads",)).layers["roads"]), 1)

    def test_rail_join_recovery_can_restore_last_hidden_row(self):
        source = dict(layer([90.], False, [(0, "is_abandoned")]).to_arrays(""), provenance="{}")

        class Tags:
            built = None

            def version(self):
                return self.built

            known = version

            def join(self, f, key):
                f.attrs["osm_railway"] = np.array(["rail"])

        with tempfile.TemporaryDirectory() as folder:
            data = self.maps(folder, source)
            data.rail_tags = Tags()
            before = data.cell(KEY, ("roads",)).layers["roads"]
            self.assertEqual(len(before), 0)
            self.assertTrue(roadlayercache.flush(5))
            data.rail_tags.built = "weekly"
            self.assertEqual(len(data.cell(KEY, ("roads",)).layers["roads"]), 1)
            self.assertEqual(len(before), 0)


if __name__ == "__main__":
    unittest.main()
