import json
import time
from pathlib import Path

from run_phase2_trials import (
    ensure_no_active_faults,
    send_orders,
)

OUTPUT = Path("evaluation/metric_trial_observations.jsonl")
API = "http://localhost:8090"
ORDERS = "http://localhost:8001"
REPETITIONS = 3


def record(truth, result, trial, phase):
    entry = {
        "observed_at": __import__("datetime").datetime.now(
            __import__("datetime").timezone.utc
        ).isoformat(),
        "detector": "metric",
        "service": "orders",
        "truth": truth,
        "prediction": result["status"],
        "trial": trial,
        "phase": phase,
        "evidence": result,
    }
    with OUTPUT.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
    print(json.dumps(entry, indent=2))


def main():
    ensure_no_active_faults()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    print("=== METRIC: focused normal baseline ===")
    for trial in range(1, REPETITIONS + 1):
        send_orders(8)
        time.sleep(25)
        from metric_detector import detect_latency
        result = detect_latency("orders", "2m", 0.3, 3)
        record("normal", result, trial, "focused_normal_baseline")

    print("\n=== METRIC: focused latency trials ===")
    for trial in range(1, REPETITIONS + 1):
        print("Waiting 125 seconds for earlier traffic to age out...")
        time.sleep(125)
        ensure_no_active_faults()
        import urllib.request
        import urllib.error

        body = json.dumps({
            "fault_type": "latency",
            "target_service": "orders",
            "delay_ms": 500,
            "failure_probability": 1.0,
        }).encode()
        request = urllib.request.Request(
            f"{API}/faults", data=body,
            headers={"Content-Type": "application/json"}, method="POST"
        )
        with urllib.request.urlopen(request, timeout=15) as response:
            activation = json.loads(response.read().decode())
        fault_id = activation["fault"]["fault_id"]
        print(f"Activated latency: {fault_id}")
        try:
            send_orders(60)
            time.sleep(25)
            from metric_detector import detect_latency
            result = detect_latency("orders", "2m", 0.3, 3)
            record("fault_present", result, trial, "focused_latency_fault")
        finally:
            request = urllib.request.Request(
                f"{API}/faults/{fault_id}", method="DELETE"
            )
            with urllib.request.urlopen(request, timeout=15) as response:
                response.read()
            print(f"Deactivated fault: {fault_id}")

    print("\n=== COMPLETE ===")
    print(
        "Note: the shared runner writes observations to "
        "evaluation/window_observations.jsonl."
    )
    print("Compare the new trials by their phase labels and timestamps.")


if __name__ == "__main__":
    main()
