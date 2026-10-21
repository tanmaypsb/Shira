import json
import tempfile
import unittest
from pathlib import Path

from detection_recorder import record_detection


class DetectionRecorderTests(unittest.TestCase):
    def test_records_observation_as_jsonl(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "events.jsonl"

            record = record_detection(
                detector="log",
                service="orders",
                status="anomaly",
                fault_id="test-fault-123",
                evidence={"pattern": "http_5xx", "http_status": 500},
                output_path=output,
            )

            saved = json.loads(output.read_text().strip())
            self.assertEqual(saved, record)
            self.assertEqual(saved["detector"], "log")
            self.assertEqual(saved["fault_id"], "test-fault-123")
            self.assertTrue(saved["observed_at"])

    def test_rejects_invalid_status(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "events.jsonl"

            with self.assertRaises(ValueError):
                record_detection(
                    detector="metric",
                    service="orders",
                    status="detected",
                    evidence={},
                    output_path=output,
                )

            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
