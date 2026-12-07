import gzip
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import buildings
import frcathedraldata
import frlandmarkbuildings
import geodesy
import mapgeom


FRAME = geodesy.EnuFrame(48.2, 3.1)


def rectangle(length=37., width=13.):
    return np.array([[-length, -width], [length, -width], [length, width], [-length, width]])


def tower(x, y, peak):
    lat, lon, _ = FRAME.enu_to_geodetic(x, y, 0.)
    return {"lat": float(lat), "lon": float(lon), "half_width_m": 3., "peak_m": peak}


class CathedralBundleTest(unittest.TestCase):
    def test_the_bundle_and_release_review_cover_the_same_refresh(self):
        review_path = Path(__file__).resolve().parents[2] / "tools/fr_cathedral_review.json"
        report = json.loads(review_path.read_text(encoding="utf-8"))
        with gzip.open(frcathedraldata.PATH, "rt", encoding="utf-8") as stream:
            records = json.load(stream)["records"]
        self.assertGreaterEqual(len(records), 100)
        self.assertEqual(len(records), report["candidates"])
        self.assertEqual(sum(bool(row["towers"]) for row in records), report["positions"])
        self.assertEqual(sum(row["height_source"] == "documented" for row in records),
                         report["documented_heights"])
        self.assertFalse(report["failed_surveys"])
        self.assertFalse(report["blocking_issues"])


class CathedralDataTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(buildings.francehouses, "ON", True))
        self.enterContext(patch("house_regions.profile", return_value="paris_basin"))
        self.workspace = self.enterContext(tempfile.TemporaryDirectory())
        self.path = Path(self.workspace) / "cathedrals.json.gz"
        self.enterContext(patch.object(frcathedraldata, "PATH", self.path))
        self.addCleanup(frcathedraldata._indices.cache_clear)

    def dataset(self, **changes):
        row = {
            "id": "w910000001", "osm_ids": ["w910000001", "r910000002"],
            "name": "Cathédrale Saint-Exemple", "center": [FRAME.lat0, FRAME.lon0],
            "style": "gothic", "height_m": 78., "height_source": "documented",
            "roof_m": 34., "eave_m": 21., "layout": "twin_spire",
            "wikidata": "Q910000001", "heritage_ref": "PA91000000",
            "towers": [tower(-29, 6, 72.), tower(-29, -6, 71.)], **changes,
        }
        self.path.write_bytes(gzip.compress(json.dumps({"version": 1, "records": [row]}).encode()))
        frcathedraldata._indices.cache_clear()
        return row

    def test_real_outline_path_consumes_the_data_and_preserves_documented_tip(self):
        self.dataset()
        ring = rectangle()
        lat, lon, _ = FRAME.enu_to_geodetic(*np.vstack((ring, ring[0])).T, 0.)
        layer = mapgeom.build("buildings", np.array(["test"]),
                              [(mapgeom.POLYGON, [[np.column_stack((lon, lat))]])])
        layer.attrs.update({"class": np.array(["church"]), "src_record": np.array(["r910000002@4"]),
                            "height": np.array([15.]), "height_src": np.array(["ign_bdtopo_eave"])})
        items = buildings.tile_buildings(FRAME, -55., -25., 55., 25., [layer],
                                         lambda lat, lon: np.zeros_like(lat), structures=({}, []))
        (spec, low, high), = items
        self.assertEqual(spec.fr_landmark, ("gothic_twin_spire", 78.))
        self.assertAlmostEqual(spec.height, 21.)
        self.assertEqual(len(spec.fr_landmark_towers), 2)
        near, = buildings.build_parts(items, with_lod=True)
        for mesh in (near, near[6], buildings.collision_mesh(items)):
            vertices = mesh[0]
            self.assertAlmostEqual(vertices[:, 2].max() - buildings.base_z(spec, low, high), 78., places=3)
            tips = vertices[vertices[:, 2] > vertices[:, 2].max() - .04]
            self.assertGreater(np.ptp(tips[:, 1]), 10.)

    def test_shared_heritage_reference_does_not_promote_the_cloister(self):
        self.dataset()
        attrs = {"_src_way": "w910000111", "ref:mhs": "PA91000000", "wikidata": "Q910000001",
                 "class": "church", "name": "Église du Cloître"}
        where = dict(lat=FRAME.lat0, lon=FRAME.lon0)
        church = buildings.plan(rectangle(), attrs, **where)
        self.assertEqual(frlandmarkbuildings.DESIGNS[church.fr_landmark[0]].family, "church")
        distant = frcathedraldata.match({"_src_way": "w910000001"}, FRAME.lat0 + 1, FRAME.lon0)
        self.assertIsNone(distant)

    def test_survey_is_a_lower_bound_and_can_identify_a_body_only_tag(self):
        self.dataset(height_m=None, height_source=None, body_only=True, layout=None,
                     towers=[tower(-29, 6, 75.), tower(-29, -6, 72.)])
        where = dict(lat=FRAME.lat0, lon=FRAME.lon0)
        attrs = {"_src_way": "w910000001", "class": "cathedral", "height": 22.}
        first = buildings.plan(rectangle(), attrs, **where)
        self.assertGreaterEqual(first.fr_landmark[1], 75.)
        corrected = buildings.plan(rectangle(), {**attrs, "height": 80.}, **where)
        self.assertEqual(corrected.fr_landmark[1], 80.)

    def test_a_survey_locates_the_mapped_spire_before_adjusting_its_roof(self):
        self.dataset(height_m=112.7, layout="crossing_spire", towers=[tower(0, 0, 95.)])
        survey = frcathedraldata.match({"_src_way": "w910000001"})
        attrs = {"roof_shape": "pyramidal", "roof_height": 28.}
        parts = [(rectangle(3, 3), (36., 63.), attrs), (rectangle(), (28., 0.), {})]
        result = frlandmarkbuildings.apply_documented_spire(parts, survey, FRAME)
        self.assertAlmostEqual(sum(result[0][1]), 112.7)
        self.assertEqual(result[0][1][1], 63.)
        self.assertAlmostEqual(result[0][2]["roof_height"], 41.7)
        self.assertIs(result[1], parts[1])
        parts[0] = (rectangle(3, 3), (36., 63.), dict(attrs, roof_height=36.))
        result = frlandmarkbuildings.apply_documented_spire(parts, survey, FRAME)
        self.assertAlmostEqual(63. + 2.5 + result[0][2]["roof_height"], 112.7)
        parts[0] = (rectangle(3, 3) + [15, 0], (36., 63.), attrs)
        self.assertIs(frlandmarkbuildings.apply_documented_spire(parts, survey, FRAME), parts)
