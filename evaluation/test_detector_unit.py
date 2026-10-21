"""Offline unit tests for Shira's metric and log detectors."""

import unittest
from unittest.mock import patch

from log_detector import detect_log_anomalies
from metric_detector import detect_latency


class TestLogDetector(unittest.TestCase):
    @patch("log_detector.query_loki", return_value=[])
    def test_empty_window_is_insufficient_data(self, _mock_query):
        result = detect_log_anomalies("orders", "5m")
        self.assertEqual(result["status"], "insufficient_data")
        self.assertEqual(result["entries_scanned"], 0)

    @patch(
        "log_detector.query_loki",
        return_value=[
            {
                "timestamp_ns": "100",
                "timestamp": 0.0000001,
                "service": "orders",
                "message": 'INFO: "GET /orders HTTP/1.1" 200 OK',
            }
        ],
    )
    def test_normal_log_window_is_normal(self, _mock_query):
        result = detect_log_anomalies("orders", "5m")
        self.assertEqual(result["status"], "normal")
        self.assertEqual(result["match_count"], 0)

    @patch(
        "log_detector.query_loki",
        return_value=[
            {
                "timestamp_ns": "200",
                "timestamp": 0.0000002,
                "service": "orders",
                "message": 'INFO: "GET /orders HTTP/1.1" 500 Internal Server Error',
            }
        ],
    )
    def test_http_500_log_is_anomaly(self, _mock_query):
        result = detect_log_anomalies("orders", "5m")
        self.assertEqual(result["status"], "anomaly")
        self.assertEqual(result["match_count"], 1)
        self.assertIn("http_5xx", result["matches"][0]["patterns"])

    @patch(
        "log_detector.query_loki",
        return_value=[
            {
                "timestamp_ns": "300",
                "timestamp": 0.0000003,
                "service": "orders",
                "message": "ERROR: upstream request timed out",
            }
        ],
    )
    def test_timeout_log_is_anomaly(self, _mock_query):
        result = detect_log_anomalies("orders", "5m")
        self.assertEqual(result["status"], "anomaly")
        self.assertIn("timeout", result["matches"][0]["patterns"])


class TestMetricDetector(unittest.TestCase):
    @patch("metric_detector.query_prometheus")
    def test_no_matching_metrics_is_insufficient_data(self, mock_query):
        mock_query.return_value = []
        result = detect_latency("orders", "2m", 0.3, 3)
        self.assertEqual(result["status"], "insufficient_data")
        self.assertIsNone(result["average_latency_seconds"])
        self.assertEqual(mock_query.call_count, 2)

    @patch("metric_detector.query_prometheus")
    def test_too_few_requests_is_insufficient_data(self, mock_query):
        mock_query.side_effect = [
            [{"value": [0, "2"]}],
            [{"value": [0, "0.8"]}],
        ]
        result = detect_latency("orders", "2m", 0.3, 3)
        self.assertEqual(result["status"], "insufficient_data")
        self.assertEqual(result["request_count"], 2.0)
        self.assertAlmostEqual(result["average_latency_seconds"], 0.4)

    @patch("metric_detector.query_prometheus")
    def test_latency_above_threshold_is_anomaly(self, mock_query):
        mock_query.side_effect = [
            [{"value": [0, "10"]}],
            [{"value": [0, "4"]}],
        ]
        result = detect_latency("orders", "2m", 0.3, 3)
        self.assertEqual(result["status"], "anomaly")
        self.assertAlmostEqual(result["average_latency_seconds"], 0.4)

    @patch("metric_detector.query_prometheus")
    def test_latency_below_threshold_is_normal(self, mock_query):
        mock_query.side_effect = [
            [{"value": [0, "10"]}],
            [{"value": [0, "0.5"]}],
        ]
        result = detect_latency("orders", "2m", 0.3, 3)
        self.assertEqual(result["status"], "normal")
        self.assertAlmostEqual(result["average_latency_seconds"], 0.05)


if __name__ == "__main__":
    unittest.main(verbosity=2)
