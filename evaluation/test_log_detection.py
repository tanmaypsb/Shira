import json
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from log_detector import detect_log_anomalies, query_loki
from detection_recorder import record_detection

FAULT_API = "http://localhost:8090"
ORDERS_URL = "http://localhost:8001"
SERVICE = "orders"
WINDOW = "5m"
POLL_INTERVAL = 3
DETECTION_TIMEOUT = 45


def request_json(url, method="GET", payload=None):
    data = None
    headers = {}

    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"

    request = Request(url, data=data, headers=headers, method=method)

    try:
        with urlopen(request, timeout=10) as response:
            body = response.read().decode("utf-8")
            return response.status, json.loads(body) if body else {}
    except HTTPError as exc:
        body = exc.read().decode("utf-8")
        try:
            parsed = json.loads(body) if body else {}
        except json.JSONDecodeError:
            parsed = {"body": body}
        return exc.code, parsed


def wait_for_detector_match(baseline_latest_ns):
    deadline = time.monotonic() + DETECTION_TIMEOUT
    last_result = None

    while time.monotonic() < deadline:
        last_result = detect_log_anomalies(
            service=SERVICE,
            window=WINDOW,
            limit=500,
        )

        for match in last_result.get("matches", []):
            if (
                "http_5xx" in match.get("patterns", [])
                and int(match.get("timestamp_ns", 0)) > baseline_latest_ns
            ):
                return last_result, match

        time.sleep(POLL_INTERVAL)

    raise AssertionError(
        "The detector did not find a new HTTP 5xx log within "
        f"{DETECTION_TIMEOUT}s. Last result: {last_result}"
    )


def main():
    fault_id = None
    passed = False

    try:
        print("[1/5] Checking fault-injector API...")
        status, health = request_json(f"{FAULT_API}/health")
        assert status == 200, f"Unexpected health status: {status}"
        assert health.get("status") == "healthy", health
        print("      Fault-injector is healthy.")

        print("[2/5] Recording the existing Loki log timestamp...")
        baseline = detect_log_anomalies(
            service=SERVICE,
            window=WINDOW,
            limit=500,
        )

        baseline_entries = query_loki(
            service=SERVICE,
            window=WINDOW,
            limit=500,
        )
        baseline_latest_ns = max(
            (int(entry["timestamp_ns"]) for entry in baseline_entries),
            default=0,
        )
        print(f"      Latest baseline timestamp: {baseline_latest_ns}")

        print("[3/5] Injecting HTTP 500 into Orders...")
        status, activation = request_json(
            f"{FAULT_API}/faults",
            method="POST",
            payload={
                "fault_type": "http_500",
                "target_service": SERVICE,
                "failure_probability": 1.0,
            },
        )
        # HTTP 201 Created is the expected successful activation response.
        # Capture the fault ID before any later assertion so cleanup can run.
        fault = activation.get("fault", {})
        fault_id = fault.get("fault_id")

        assert status == 201, f"Activation failed (HTTP {status}): {activation}"
        assert fault_id, f"Response did not contain fault.fault_id: {activation}"
        print(f"      Active fault ID: {fault_id}")

        print("      Sending a request expected to return HTTP 500...")
        try:
            with urlopen(f"{ORDERS_URL}/orders", timeout=10) as response:
                response_status = response.status
        except HTTPError as exc:
            response_status = exc.code

        assert response_status == 500, (
            f"Expected HTTP 500, got {response_status}"
        )
        print("      Orders returned HTTP 500 as expected.")

        print("[4/5] Waiting for Loki and the detector...")
        result, match = wait_for_detector_match(baseline_latest_ns)

        assert result.get("status") == "anomaly", result
        print("      PASS: detector identified a new HTTP 5xx log.")
        print(f"      Matched log: {match.get('message', '')}")

        event = record_detection(
            detector="log",
            service=SERVICE,
            status="anomaly",
            fault_id=fault_id,
            evidence={
                "pattern": "http_5xx",
                "patterns": match.get("patterns", []),
                "log_timestamp_ns": match.get("timestamp_ns"),
                "message": match.get("message", ""),
                "entries_scanned": result.get("entries_scanned"),
                "match_count": result.get("match_count"),
            },
        )
        print(f"      Detection event recorded at: {event['observed_at']}")
        passed = True

    except (AssertionError, RuntimeError, URLError, TimeoutError, ValueError) as exc:
        print(f"\nFAIL: {exc}")

    finally:
        print("\n[5/5] Cleaning up...")
        if fault_id:
            try:
                status, result = request_json(
                    f"{FAULT_API}/faults/{fault_id}",
                    method="DELETE",
                )
                if status == 200:
                    print("      Injected fault deactivated.")
                else:
                    passed = False
                    print(f"      CLEANUP WARNING: HTTP {status}: {result}")
            except (URLError, TimeoutError, ValueError) as exc:
                passed = False
                print(f"      CLEANUP FAILED: {exc}")
        else:
            print("      No fault ID was acquired; nothing to deactivate.")

    if passed:
        print("\nLOG DETECTION INTEGRATION TEST PASSED")
        return 0

    print("\nLOG DETECTION INTEGRATION TEST FAILED")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
