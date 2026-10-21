import unittest

from evaluate_benchmark import observed_symptoms


class EvaluateBenchmarkTests(unittest.TestCase):
    def test_latency_symptom_reads_threshold_from_evidence(self):
        event = {
            "evidence": {
                "threshold_seconds": 0.3,
                "result": {
                    "average_latency_seconds": 0.3393518,
                },
            }
        }

        self.assertEqual(
            observed_symptoms(event),
            ["increased_request_duration"],
        )

    def test_http_500_symptom_is_recorded(self):
        event = {
            "evidence": {
                "patterns": ["http_5xx"],
            }
        }

        self.assertEqual(
            observed_symptoms(event),
            ["increased_request_errors"],
        )

    def test_latency_below_threshold_is_not_an_anomaly_symptom(self):
        event = {
            "evidence": {
                "threshold_seconds": 0.3,
                "result": {
                    "average_latency_seconds": 0.007,
                },
            }
        }

        self.assertEqual(observed_symptoms(event), [])


if __name__ == "__main__":
    unittest.main()
