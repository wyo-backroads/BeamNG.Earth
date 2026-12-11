import json
from types import SimpleNamespace
import unittest

import farmmask


class FarmMaskTest(unittest.TestCase):
    def test_corine_import_without_source_still_uses_coarse_treatment(self):
        rows = [
            {"landuse": "farmland", "CLC:id": "FR-212806", "CLC:code": "211", "CLC:year": "2006"},
            {"landuse": "farmland", "source": "Union européenne - SOeS, CORINE Land Cover, 2006."},
            {"landuse": "farmland", "crop": "oats", "source": "survey"},
        ]
        feats = SimpleNamespace(attrs={"tags": [json.dumps(row) for row in rows]})
        self.assertEqual([farmmask.coarse(feats, i) for i in range(len(rows))], [True, True, False])


    def test_explicit_lavender_overrides_general_farm_labels(self):
        feats = SimpleNamespace(attrs={
            "tags": [{"crop": "lavandin"}, {"produce": "lavender", "trees": "no"},
                     {"crop": "lavender"}, {"crop": "lavender", "trees": "apple"}],
            "subtype": ["plant_nursery", "meadow", "vineyard", ""],
        })
        self.assertEqual([farmmask.lavender(feats, i) for i in range(4)], [True, True, False, False])


if __name__ == "__main__":
    unittest.main()
