import unittest

from window_evaluator import calculate_metrics


class WindowEvaluatorTests(unittest.TestCase):
    def test_confusion_counts_and_rates(self):
        rows = [
            {"detector": "log", "truth": "fault_present", "prediction": "anomaly"},
            {"detector": "log", "truth": "fault_present", "prediction": "normal"},
            {"detector": "log", "truth": "normal", "prediction": "anomaly"},
            {"detector": "log", "truth": "normal", "prediction": "normal"},
        ]

        result = calculate_metrics(rows)["log"]

        self.assertEqual(result["TP"], 1)
        self.assertEqual(result["FN"], 1)
        self.assertEqual(result["FP"], 1)
        self.assertEqual(result["TN"], 1)
        self.assertEqual(result["precision"], 0.5)
        self.assertEqual(result["recall"], 0.5)
        self.assertEqual(result["false_positive_rate"], 0.5)

    def test_insufficient_data_is_excluded(self):
        rows = [
            {"detector": "metric", "truth": "fault_present", "prediction": "anomaly"},
            {"detector": "metric", "truth": "normal", "prediction": "insufficient_data"},
        ]

        result = calculate_metrics(rows)["metric"]

        self.assertEqual(result["evaluated_windows"], 1)
        self.assertEqual(result["excluded_insufficient_data"], 1)
        self.assertEqual(result["precision"], 1.0)
        self.assertIsNone(result["false_positive_rate"])

    def test_detectors_are_reported_separately(self):
        rows = [
            {"detector": "metric", "truth": "normal", "prediction": "normal"},
            {"detector": "log", "truth": "fault_present", "prediction": "anomaly"},
        ]

        result = calculate_metrics(rows)
        self.assertEqual(result["metric"]["TN"], 1)
        self.assertEqual(result["log"]["TP"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
