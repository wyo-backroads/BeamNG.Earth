"""The offline cathedral data build replays deterministically and rejects partial refreshes."""

import gzip
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


_spec = importlib.util.spec_from_file_location(
    "build_fr_cathedral_measurements", Path(__file__).resolve().parents[2] / "tools/build_fr_cathedral_measurements.py")
_builder = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_builder)


def candidate(id="w100", lon=2.):
    return {
        "id": id, "name": "Cathédrale d’Essai", "center": [48., lon], "style": "gothic",
        "wikidata": "Q100", "height_m": 70,
        "polygons": [[[[lon - .001, 47.999], [lon + .001, 47.999],
                       [lon + .001, 48.001], [lon - .001, 48.001]]]],
        "source_urls": ["https://www.openstreetmap.org/way/100"],
    }


def survey(polygons):
    lon = polygons[0][0][0][0] + .001
    return {"roof_m": 34, "towers": [{"lat": 48., "lon": lon, "peak_m": 68, "half_width_m": 4}]}


class FrenchCathedralMeasurementsBuildTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.temp = Path(temp.name)
        self.bundle = self.temp / "measurements.json.gz"
        self.review = self.temp / "review.json"
        self.cache = self.temp / "cache"

    def build(self, candidates, authorities, measure=survey, vintage="fixture"):
        return _builder.build(candidates, authorities, self.bundle, self.review, self.cache,
                              vintage, measure, minimum_sites=1)

    def test_tower_evidence_and_authoritative_height_survive_offline_replay(self):
        record = candidate()
        documented = {"id": "w99", "wikidata": "Q100", "center": record["center"],
                      "height_m": 85, "eave_m": 29.5, "layout": "twin_spire",
                      "source_urls": ["https://example.org/cathedral/survey"]}
        other = dict(candidate("w101", lon=3.), height_m=None, wikidata="Q101")
        report = self.build([other, record], [documented])
        first = self.bundle.read_bytes()
        main, secondary = json.loads(gzip.decompress(first))["records"]
        self.assertEqual(main["osm_ids"], ["w100", "w99"])
        self.assertEqual(main["height_m"], 85)
        self.assertEqual(main["height_source"], "documented")
        self.assertEqual(main["eave_m"], 29.5)
        self.assertEqual(main["towers"][0]["peak_m"], 68)
        self.assertIsNone(secondary["height_m"])
        self.assertIsNone(secondary["height_source"])
        self.assertEqual(secondary["towers"][0]["peak_m"], 68)
        self.assertEqual(report["unmatched_documentation"], [])
        self.assertIn("survey_tip_below_reported_height", report["review"][0]["issues"])
        self.build([record, other], [documented], measure=None)
        self.assertEqual(self.bundle.read_bytes(), first)

    def test_transient_survey_failure_leaves_existing_bundle_in_place(self):
        self.build([candidate()], [])
        original = self.bundle.read_bytes()

        def failed_request(_polygons):
            raise OSError("temporary raster outage")

        with self.assertRaisesRegex(_builder.IncompleteRefresh, "existing bundle retained"):
            self.build([candidate()], [], measure=failed_request, vintage="second-fixture")
        self.assertEqual(self.bundle.read_bytes(), original)
        self.assertIn("temporary raster outage", self.review.read_text())

    def test_hole_exclusion_and_documented_coordinate_conflict(self):
        record = candidate()
        record["polygons"][0].append([[1.9999, 47.9999], [2.0001, 47.9999],
                                       [2.0001, 48.0001], [1.9999, 48.0001]])
        documented = {"id": record["id"], "center": [49., 2.], "height_m": 85}
        result, _, issues = _builder.build_record(record, [documented], survey(record["polygons"]))
        self.assertIn("documented_coordinates_conflict", issues)
        self.assertIn("no_supported_survey_towers", issues)
        self.assertEqual(result["towers"], [])
        self.assertEqual(result["height_source"], "osm")
        self.assertEqual(result["height_m"], 70)

    def test_two_supported_towers_distinguish_tagged_body_height_from_tip(self):
        record = dict(candidate(), height_m=42)
        observations = survey(record["polygons"])
        observations["towers"].append({"lat": 48.00025, "lon": 2., "peak_m": 64, "half_width_m": 4})
        result, _, issues = _builder.build_record(record, [], observations)
        self.assertTrue(result["body_only"])
        self.assertIsNone(result["height_m"])
        self.assertEqual(len(result["towers"]), 2)
        self.assertIn("mapped_height_likely_body_only", issues)
        documented = {"id": record["id"], "height_m": 85}
        result, _, _ = _builder.build_record(record, [documented], observations)
        self.assertFalse(result["body_only"])
        self.assertEqual(result["height_m"], 85)
        self.assertEqual(result["height_source"], "documented")
