import unittest
from unittest.mock import patch

from metric_detector import detect_latency


def prometheus_result(value):
    return [{"metric": {}, "value": [0, str(value)]}]


class MetricThresholdTests(unittest.TestCase):
    @patch("metric_detector.query_prometheus")
    def test_below_threshold_is_normal(self, query):
        query.side_effect = [
            prometheus_result(10),
            prometheus_result(2.99),
        ]

        result = detect_latency("orders", "2m", 0.3, 3)

        self.assertEqual(result["status"], "normal")
        self.assertAlmostEqual(result["average_latency_seconds"], 0.299)

    @patch("metric_detector.query_prometheus")
    def test_exact_threshold_is_normal(self, query):
        query.side_effect = [
            prometheus_result(10),
            prometheus_result(3.0),
        ]

        result = detect_latency("orders", "2m", 0.3, 3)

        self.assertEqual(result["status"], "normal")
        self.assertAlmostEqual(result["average_latency_seconds"], 0.3)

    @patch("metric_detector.query_prometheus")
    def test_above_threshold_is_anomaly(self, query):
        query.side_effect = [
            prometheus_result(10),
            prometheus_result(3.01),
        ]

        result = detect_latency("orders", "2m", 0.3, 3)

        self.assertEqual(result["status"], "anomaly")
        self.assertAlmostEqual(result["average_latency_seconds"], 0.301)

    @patch("metric_detector.query_prometheus")
    def test_insufficient_request_count(self, query):
        query.side_effect = [
            prometheus_result(2),
            prometheus_result(1),
        ]

        result = detect_latency("orders", "2m", 0.3, 3)

        self.assertEqual(result["status"], "insufficient_data")


if __name__ == "__main__":
    unittest.main()
