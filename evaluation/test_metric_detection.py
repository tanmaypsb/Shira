import json
import time
import urllib.error
import urllib.request

from metric_detector import detect_latency
from detection_recorder import record_detection


INJECTOR_URL = "http://localhost:8090"
ORDERS_URL = "http://localhost:8001"
THRESHOLD_SECONDS = 0.3
WINDOW = "2m"
MIN_REQUESTS = 3


def request_json(url, method="GET", body=None):
    data = None
    headers = {}

    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"

    req = urllib.request.Request(
        url,
        data=data,
        headers=headers,
        method=method,
    )

    with urllib.request.urlopen(req, timeout=10) as response:
        return json.load(response)


def send_orders_traffic(count=5):
    for _ in range(count):
        with urllib.request.urlopen(
            f"{ORDERS_URL}/orders",
            timeout=10,
        ) as response:
            if response.status != 200:
                raise RuntimeError(
                    f"Orders returned HTTP {response.status}"
                )


def evaluate():
    return detect_latency(
        service="orders",
        window=WINDOW,
        threshold_seconds=THRESHOLD_SECONDS,
        min_requests=MIN_REQUESTS,
    )


def wait_for_prometheus():
    # Allow Prometheus time to scrape the latest request metrics.
    time.sleep(25)


def main():
    active = request_json(f"{INJECTOR_URL}/faults")["active_faults"]
    if active:
        raise RuntimeError(
            "Refusing to run: active faults already exist. "
            "Deactivate them and retry."
        )

    fault_id = None

    try:
        print("[1/3] Establishing normal baseline...")
        send_orders_traffic()
        wait_for_prometheus()
        baseline = evaluate()
        print(json.dumps(baseline, indent=2))

        if baseline["status"] != "normal":
            raise AssertionError(
                f"Expected normal baseline, got {baseline['status']}"
            )
        print("PASS: normal baseline")

        print("[2/3] Injecting 500 ms latency...")
        activation = request_json(
            f"{INJECTOR_URL}/faults",
            method="POST",
            body={
                "fault_type": "latency",
                "target_service": "orders",
                "delay_ms": 500,
                "failure_probability": 1.0,
            },
        )
        fault_id = activation["fault"]["fault_id"]

        send_orders_traffic(count=15)
        wait_for_prometheus()
        anomaly = evaluate()
        print(json.dumps(anomaly, indent=2))

        if anomaly["status"] != "anomaly":
            raise AssertionError(
                f"Expected anomaly, got {anomaly['status']}"
            )
        print("PASS: injected latency detected")

        event = record_detection(
            detector="metric",
            service="orders",
            status="anomaly",
            fault_id=fault_id,
            evidence={
                "window": WINDOW,
                "threshold_seconds": THRESHOLD_SECONDS,
                "result": anomaly,
            },
        )
        print(f"Recorded metric detection at: {event['observed_at']}")

    finally:
        if fault_id is not None:
            request_json(
                f"{INJECTOR_URL}/faults/{fault_id}",
                method="DELETE",
            )
            fault_id = None
            print("Fault deactivated.")

    print("[3/3] Checking recovery...")
    time.sleep(125)
    send_orders_traffic(count=5)
    wait_for_prometheus()
    recovery = evaluate()
    print(json.dumps(recovery, indent=2))

    if recovery["status"] != "normal":
        raise AssertionError(
            f"Expected recovery to normal, got {recovery['status']}"
        )

    print("PASS: recovery")

    event = record_detection(
        detector="metric",
        service="orders",
        status="normal",
        evidence={
            "window": WINDOW,
            "threshold_seconds": THRESHOLD_SECONDS,
            "result": recovery,
            "phase": "recovery",
        },
    )
    print(f"Recorded recovery observation at: {event['observed_at']}")
    print("ALL DETECTION TESTS PASSED")


if __name__ == "__main__":
    main()
