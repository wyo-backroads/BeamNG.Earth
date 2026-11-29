"""Swiss building extraction with separate footprint and roof layers."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch


TOOLS = Path(__file__).resolve().parents[2] / "tools"
sys.path.insert(0, str(TOOLS))


def rectangle(x, z, width=10.0):
    """A horizontal surface in plan view, supplied as two triangles."""
    front_left = (x, 0.0, z)
    front_right = (x + width, 0.0, z)
    rear_left = (x, 10.0, z)
    rear_right = (x + width, 10.0, z)
    return [(front_left, front_right, rear_right), (front_left, rear_right, rear_left)]


class SwissRoofTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import lxml  # noqa: F401
            import pyproj  # noqa: F401
        except ImportError:
            raise unittest.SkipTest("the builder needs lxml and pyproj")
        import build_lod2_roofs
        import lod2_ogr

        cls.builder = build_lod2_roofs
        cls.ogr = lod2_ogr

    def swiss_rows(self, floors, roofs):
        layers = {"Floor": floors, "Roof": roofs}

        def features(layer, fields):
            for attrs, rings in layers[layer]:
                yield {field: value for field, value in attrs.items() if field in fields}, rings

        with patch.object(self.ogr, "Dataset") as dataset, patch.object(self.ogr, "rings", side_effect=list):
            dataset.return_value.__enter__.return_value.features.side_effect = features
            return list(self.builder.swiss_rows("test.gdb"))

    def test_legacy_roofs_follow_overlap_even_when_uuids_are_swapped(self):
        self.require_shapely()
        floors = [({"UUID": "first"}, rectangle(0.0, 400.0)),
                  ({"UUID": "second"}, rectangle(1000.0, 780.0))]
        roofs = [({"UUID": "second"}, rectangle(0.0, 407.0)),
                 ({"UUID": "first"}, rectangle(1000.0, 789.0))]

        rows = self.swiss_rows(floors, roofs)

        self.assertEqual([row["height"] for row in rows], [7.0, 9.0])
        self.assertEqual([row["zt"] for row in rows], [407.0, 789.0])
        self.assertEqual([row["part"] for row in rows], [0, 0])

    def test_explicit_building_unit_still_groups_parts(self):
        floors = [({"GEBAEUDEEINHEIT": "building"}, rectangle(0.0, 400.0)),
                  ({"GEBAEUDEEINHEIT": "building"}, rectangle(10.0, 400.0))]
        roofs = [({"GEBAEUDEEINHEIT": "building"}, rectangle(0.0, 407.0)),
                 ({"GEBAEUDEEINHEIT": "building"}, rectangle(10.0, 409.0))]

        rows = self.swiss_rows(floors, roofs)

        self.assertEqual([row["height"] for row in rows], [7.0, 9.0])
        self.assertEqual([row["part"] for row in rows], [1, 1])

    def test_unmatched_floor_uses_its_reported_height(self):
        self.require_shapely()
        floors = [({"UUID": "same", "GESAMTHOEHE": "8.5"}, rectangle(0.0, 400.0)),
                  ({}, rectangle(30.0, 400.0))]
        roofs = [({"UUID": "same"}, rectangle(9.0, 790.0)),
                 ({}, rectangle(40.0, 408.0))]

        rows = self.swiss_rows(floors, roofs)

        self.assertEqual([row["height"] for row in rows], [8.5, ""])
        self.assertEqual([row["zt"] for row in rows], ["", ""])

    def require_shapely(self):
        try:
            from shapely import STRtree, make_valid, union_all  # noqa: F401
        except ImportError:
            self.skipTest("legacy roof matching needs Shapely 2")
