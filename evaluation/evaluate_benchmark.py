"""Evaluate benchmark experiments using recorded detector evidence."""

import json
import shutil
import tempfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BENCHMARK_PATH = ROOT / "evaluation" / "benchmark.jsonl"
EVENTS_PATH = ROOT / "evaluation" / "detection_events.jsonl"
VALID_STATUSES = {"anomaly", "normal", "insufficient_data"}


def load_jsonl(path):
    records = []
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {path}, line {line_number}: {exc}"
                ) from exc
    return records


def write_jsonl_atomic(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        delete=False,
    ) as file:
        temp_path = Path(file.name)
        for record in records:
            file.write(json.dumps(record, sort_keys=True) + "\n")

    temp_path.replace(path)


def observed_symptoms(event):
    evidence = event.get("evidence", {})
    symptoms = set()

    for pattern in evidence.get("patterns", []):
        if pattern == "http_5xx":
            symptoms.add("increased_request_errors")
        elif pattern == "timeout":
            symptoms.add("dependency_timeout")
        elif pattern == "database_connection_failure":
            symptoms.add("database_connection_failure")

    result = evidence.get("result", {})
    average = result.get("average_latency_seconds")
    threshold = evidence.get(
        "threshold_seconds",
        result.get("threshold_seconds"),
    )

    if (
        isinstance(average, (int, float))
        and isinstance(threshold, (int, float))
        and average > threshold
    ):
        symptoms.add("increased_request_duration")

    return sorted(symptoms)


def main():
    if not BENCHMARK_PATH.exists():
        raise FileNotFoundError(BENCHMARK_PATH)
    if not EVENTS_PATH.exists():
        raise FileNotFoundError(EVENTS_PATH)

    experiments = load_jsonl(BENCHMARK_PATH)
    events = load_jsonl(EVENTS_PATH)

    by_fault_id = {}
    for experiment in experiments:
        fault_id = experiment["fault_id"]
        if fault_id in by_fault_id:
            raise ValueError(f"Duplicate benchmark fault ID: {fault_id}")
        by_fault_id[fault_id] = experiment

    candidates = {}
    unmatched = 0
    rejected = 0

    for event in events:
        if event.get("status") not in VALID_STATUSES:
            raise ValueError(f"Invalid event status: {event.get('status')}")

        fault_id = event.get("fault_id")
        if not fault_id:
            unmatched += 1
            continue

        experiment = by_fault_id.get(fault_id)
        if experiment is None:
            unmatched += 1
            continue

        if event.get("service") != experiment["target_service"]:
            rejected += 1
            continue

        if event.get("status") != "anomaly":
            continue

        observed_at = datetime.fromisoformat(event["observed_at"])
        start = datetime.fromisoformat(experiment["start_time"])
        end = datetime.fromisoformat(experiment["end_time"])

        if not start <= observed_at <= end:
            rejected += 1
            continue

        candidates.setdefault(fault_id, []).append((observed_at, event))

    updated = 0

    for fault_id, experiment in by_fault_id.items():
        matches = candidates.get(fault_id, [])
        if not matches:
            # Do not claim a miss without a completed evaluation protocol.
            continue

        # Use the earliest valid detector observation for this experiment.
        observed_at, event = min(matches, key=lambda item: item[0])
        start = datetime.fromisoformat(experiment["start_time"])
        detection = experiment["detection"]

        detection.update({
            "status": "detected",
            "detected_at": observed_at.isoformat(),
            "detector": event["detector"],
            "time_to_detect_seconds": round(
                (observed_at - start).total_seconds(), 6
            ),
        })
        experiment["observed_symptoms"] = observed_symptoms(event)
        updated += 1

    # Preserve the current benchmark before writing evaluated results.
    backup_path = BENCHMARK_PATH.with_suffix(".jsonl.bak")
    if not backup_path.exists():
        shutil.copy2(BENCHMARK_PATH, backup_path)

    write_jsonl_atomic(BENCHMARK_PATH, experiments)

    print(f"Benchmark experiments: {len(experiments)}")
    print(f"Detection events read: {len(events)}")
    print(f"Experiments marked detected: {updated}")
    print(f"Unmatched events: {unmatched}")
    print(f"Rejected evidence events: {rejected}")
    print(f"Unevaluated experiments: {len(experiments) - updated}")
    print(f"Backup: {backup_path}")


if __name__ == "__main__":
    main()
