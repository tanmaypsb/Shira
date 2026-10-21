import unittest


def weighted_average_latency(normal_count, normal_latency, fault_count, fault_latency):
    """Average latency across normal and fault-affected requests."""
    total_count = normal_count + fault_count
    if total_count <= 0:
        raise ValueError("At least one request is required")

    total_duration = (
        normal_count * normal_latency
        + fault_count * fault_latency
    )
    return total_duration / total_count


class MetricWindowTests(unittest.TestCase):
    def test_normal_traffic_can_dilute_fault_latency(self):
        average = weighted_average_latency(
            normal_count=70,
            normal_latency=0.005,
            fault_count=30,
            fault_latency=0.5,
        )
        self.assertAlmostEqual(average, 0.1535)
        self.assertLess(average, 0.3)

    def test_fault_heavy_window_crosses_threshold(self):
        average = weighted_average_latency(
            normal_count=10,
            normal_latency=0.005,
            fault_count=30,
            fault_latency=0.5,
        )
        self.assertGreater(average, 0.3)

    def test_all_normal_window_stays_below_threshold(self):
        average = weighted_average_latency(
            normal_count=100,
            normal_latency=0.005,
            fault_count=0,
            fault_latency=0.5,
        )
        self.assertLess(average, 0.3)

    def test_empty_window_is_rejected(self):
        with self.assertRaises(ValueError):
            weighted_average_latency(0, 0.005, 0, 0.5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
