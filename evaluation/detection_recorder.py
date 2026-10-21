"""Append-only recorder for Shira detector observations."""

import json
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_PATH = Path(__file__).resolve().parent / "detection_events.jsonl"

VALID_DETECTORS = {"metric", "log"}
VALID_STATUSES = {"anomaly", "normal", "insufficient_data"}


def record_detection(
    detector,
    service,
    status,
    evidence,
    fault_id=None,
    output_path=DEFAULT_PATH,
):
    """Append one timestamped detector observation and return the record."""
    if detector not in VALID_DETECTORS:
        raise ValueError(f"Unsupported detector: {detector}")
    if status not in VALID_STATUSES:
        raise ValueError(f"Unsupported detection status: {status}")
    if not isinstance(service, str) or not service.strip():
        raise ValueError("service must be a non-empty string")
    if not isinstance(evidence, dict):
        raise ValueError("evidence must be a dictionary")
    if fault_id is not None and not isinstance(fault_id, str):
        raise ValueError("fault_id must be a string or None")

    record = {
        "observed_at": datetime.now(timezone.utc).isoformat(),
        "detector": detector,
        "service": service,
        "status": status,
        "fault_id": fault_id,
        "evidence": evidence,
    }

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, sort_keys=True) + "\n")

    return record
