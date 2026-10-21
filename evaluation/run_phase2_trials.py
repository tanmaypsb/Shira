"""Controlled live evaluation of Shira's metric and log detectors."""

import json
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from log_detector import detect_log_anomalies
from metric_detector import detect_latency

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "window_observations.jsonl"
API = "http://localhost:8090"
ORDERS = "http://localhost:8001"
REPETITIONS = 3


def request_json(url, method="GET", body=None):
    data = json.dumps(body).encode() if body is not None else None
    headers = {"Content-Type": "application/json"} if data else {}
    request = urllib.request.Request(
        url, data=data, headers=headers, method=method
    )
    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            raw = response.read().decode()
            return response.status, json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode()
        return exc.code, json.loads(raw) if raw else {}


def ensure_no_active_faults():
    status, result = request_json(f"{API}/faults")
    if status != 200:
        raise RuntimeError(f"Cannot inspect active faults: {result}")
    active = result.get("active_faults", [])
    if active:
        raise RuntimeError(
            f"Refusing to run while faults are active: {active}"
        )


def send_orders(count):
    for _ in range(count):
        status, _ = request_json(f"{ORDERS}/orders")
        if status != 200:
            raise RuntimeError(f"Expected HTTP 200, got {status}")


def record(detector, truth, result, trial, phase):
    entry = {
        "observed_at": datetime.now(timezone.utc).isoformat(),
        "detector": detector,
        "service": "orders",
        "truth": truth,
        "prediction": result["status"],
        "trial": trial,
        "phase": phase,
        "evidence": result,
    }
    with OUTPUT.open("a", encoding="utf-8") as file:
        file.write(json.dumps(entry, sort_keys=True) + "\n")
    print(json.dumps(entry, indent=2))
    return entry


def metric_observation(truth, trial, phase):
    result = detect_latency(
        service="orders",
        window="2m",
        threshold_seconds=0.3,
        min_requests=3,
    )
    record("metric", truth, result, trial, phase)
    expected = "normal" if truth == "normal" else "anomaly"
    if result["status"] != expected:
        print(
            f"WARNING: Metric trial {trial} ({phase}) "
            f"expected {expected}, got {result['status']}"
        )


def log_observation(truth, trial, phase):
    result = detect_log_anomalies(
        service="orders",
        window="5m",
        limit=500,
    )
    record("log", truth, result, trial, phase)
    expected = "normal" if truth == "normal" else "anomaly"
    if result["status"] != expected:
        print(
            f"WARNING: Log trial {trial} ({phase}) "
            f"expected {expected}, got {result['status']}"
        )


def inject_and_test(fault_type, detector, trial, delay_ms=500):
    ensure_no_active_faults()
    status, activation = request_json(
        f"{API}/faults",
        method="POST",
        body={
            "fault_type": fault_type,
            "target_service": "orders",
            "delay_ms": delay_ms,
            "failure_probability": 1.0,
        },
    )
    if status != 201:
        raise RuntimeError(f"Fault activation failed: {status} {activation}")

    fault_id = activation["fault"]["fault_id"]
    print(f"Activated {fault_type}: {fault_id}")

    try:
        if fault_type == "latency":
            # Generate enough fault-affected requests to dominate the window.
            send_orders(60)
            time.sleep(25)  # Allow Prometheus to scrape.
            metric_observation("fault_present", trial, "latency_fault")
        else:
            status, _ = request_json(f"{ORDERS}/orders")
            if status != 500:
                raise RuntimeError(f"Expected HTTP 500, got {status}")
            time.sleep(5)  # Allow Loki to ingest the error log.
            log_observation("fault_present", trial, "http_500_fault")
    finally:
        status, result = request_json(
            f"{API}/faults/{fault_id}", method="DELETE"
        )
        if status != 200:
            raise RuntimeError(
                f"Could not deactivate fault {fault_id}: {result}"
            )
        print(f"Deactivated fault: {fault_id}")


def main():
    ensure_no_active_faults()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    print("\n=== METRIC: normal trials ===")
    for trial in range(1, REPETITIONS + 1):
        send_orders(8)
        time.sleep(25)
        metric_observation("normal", trial, "normal_baseline")

    print("\n=== METRIC: injected latency trials ===")
    for trial in range(1, REPETITIONS + 1):
        # Let requests from the previous trial leave the 2-minute window.
        print("Waiting 125 seconds for a clean metric window...")
        time.sleep(125)
        inject_and_test("latency", "metric", trial)

    print("\n=== METRIC: recovery check ===")
    time.sleep(125)  # Let the two-minute metric window recover.
    send_orders(8)
    time.sleep(25)
    metric_observation("normal", "recovery", "post_fault_recovery")

    print("\n=== LOG: normal trials ===")
    # Ensure older injected 5xx logs have left Loki's five-minute window.
    time.sleep(300)
    for trial in range(1, REPETITIONS + 1):
        send_orders(3)
        time.sleep(2)
        log_observation("normal", trial, "normal_baseline")
        if trial < REPETITIONS:
            time.sleep(300)

    print("\n=== LOG: injected HTTP 500 trials ===")
    for trial in range(1, REPETITIONS + 1):
        inject_and_test("http_500", "log", trial)

    print("\n=== COMPLETE ===")
    print(f"Observations appended to: {OUTPUT}")
    print("Run: fault-injector/.venv/bin/python evaluation/window_evaluator.py")


if __name__ == "__main__":
    main()
