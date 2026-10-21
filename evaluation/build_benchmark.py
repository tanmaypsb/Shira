
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5


ROOT = Path(__file__).resolve().parent.parent
GROUND_TRUTH_PATH = ROOT / "fault-injector" / "data" / "ground_truth.jsonl"
OUTPUT_PATH = ROOT / "evaluation" / "benchmark.jsonl"

EXPECTED_FAULT_TYPES = {
    "latency",
    "http_500",
    "dependency_timeout",
    "service_unavailable",
    "slow_database",
    "database_connection_failure",
    "rate_limit",
    "intermittent_failure",
}


def load_ground_truth(path: Path) -> list[dict]:
    records = []

    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on line {line_number}: {exc}"
                ) from exc

            records.append(record)

    return records


def build_experiments(
    records: list[dict],
    existing_ids: dict[str, str] | None = None,
) -> list[dict]:
    grouped = defaultdict(dict)
    existing_ids = existing_ids or {}

    for record in records:
        fault_id = record.get("fault_id")
        status = record.get("status")

        if not fault_id or status not in {"active", "completed"}:
            raise ValueError(f"Invalid ground-truth record: {record}")

        if status in grouped[fault_id]:
            raise ValueError(
                f"Duplicate {status!r} snapshot for fault {fault_id}"
            )

        grouped[fault_id][status] = record

    experiments = []

    for fault_id, snapshots in sorted(grouped.items()):
        if set(snapshots) != {"active", "completed"}:
            raise ValueError(
                f"Fault {fault_id} does not have one active and "
                "one completed snapshot"
            )

        active = snapshots["active"]
        completed = snapshots["completed"]

        if active.get("fault_type") != completed.get("fault_type"):
            raise ValueError(f"Fault type changed for {fault_id}")

        if active.get("target_service") != completed.get("target_service"):
            raise ValueError(f"Target service changed for {fault_id}")

        if active.get("expected_symptoms") != completed.get("expected_symptoms"):
            raise ValueError(f"Expected symptoms changed for {fault_id}")

        if active.get("activated_at") != completed.get("activated_at"):
            raise ValueError(f"Activation timestamp changed for {fault_id}")

        if completed.get("fault_type") not in EXPECTED_FAULT_TYPES:
            raise ValueError(
                f"Unsupported fault type for {fault_id}: "
                f"{completed.get('fault_type')}"
            )

        start_time = datetime.fromisoformat(completed["activated_at"])
        end_time = datetime.fromisoformat(completed["deactivated_at"])

        if end_time < start_time:
            raise ValueError(f"Negative experiment duration for {fault_id}")

        experiments.append(
            {
                "schema_version": "1.0",
                "experiment_id": existing_ids.get(
                    fault_id,
                    str(uuid5(NAMESPACE_URL, f"shira-experiment:{fault_id}")),
                ),
                "fault_id": fault_id,
                "fault_type": completed["fault_type"],
                "target_service": completed["target_service"],
                "start_time": completed["activated_at"],
                "end_time": completed["deactivated_at"],
                "expected_symptoms": completed["expected_symptoms"],
                "observed_symptoms": [],
                "detection": {
                    "status": "not_evaluated",
                    "detected_at": None,
                    "detector": "not_run",
                    "time_to_detect_seconds": None,
                },
            }
        )

    return experiments


def main() -> None:
    records = load_ground_truth(GROUND_TRUTH_PATH)
    existing_records = {}
    if OUTPUT_PATH.exists():
        for record in load_ground_truth(OUTPUT_PATH):
            fault_id = record.get("fault_id")
            if fault_id:
                existing_records[fault_id] = record

    existing_ids = {
        fault_id: record["experiment_id"]
        for fault_id, record in existing_records.items()
        if record.get("experiment_id")
    }

    experiments = build_experiments(records, existing_ids)

    # Preserve prior evaluation results when rebuilding known experiments.
    for experiment in experiments:
        previous = existing_records.get(experiment["fault_id"])
        if previous:
            experiment["observed_symptoms"] = previous.get(
                "observed_symptoms", []
            )
            experiment["detection"] = previous.get(
                "detection", experiment["detection"]
            )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        for experiment in experiments:
            file.write(json.dumps(experiment) + "\n")

    print(f"Ground-truth snapshots: {len(records)}")
    print(f"Completed experiments: {len(experiments)}")
    print(f"Benchmark output: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
