"""Keep the fault catalog consistent with injected-fault ground truth."""

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "fault-injector"))

from ground_truth import EXPECTED_SYMPTOMS  # noqa: E402

CATALOG_PATH = ROOT / "evaluation" / "fault_catalog.json"


class TestFaultCatalog(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))

    def test_schema_version(self):
        self.assertEqual(self.catalog["schema_version"], "1.0")

    def test_all_fault_types_are_documented(self):
        self.assertEqual(
            set(self.catalog["fault_types"]),
            {fault.value for fault in EXPECTED_SYMPTOMS},
        )

    def test_expected_symptoms_match_ground_truth(self):
        for fault_type, expected in EXPECTED_SYMPTOMS.items():
            with self.subTest(fault_type=fault_type.value):
                actual = self.catalog["fault_types"][
                    fault_type.value
                ]["expected_symptoms"]
                self.assertEqual(actual, expected)

    def test_every_entry_has_remediation_guidance(self):
        for fault_type, entry in self.catalog["fault_types"].items():
            with self.subTest(fault_type=fault_type):
                self.assertTrue(entry["injected_behavior"].strip())
                self.assertTrue(entry["root_cause_hypothesis"].strip())
                self.assertTrue(entry["correct_fix"].strip())


if __name__ == "__main__":
    unittest.main()
