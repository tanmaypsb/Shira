
"""Ground-truth records for Shira fault-injection experiments."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from faults import FaultConfig, FaultType


EXPECTED_SYMPTOMS: dict[FaultType, list[str]] = {
    FaultType.LATENCY: [
        "increased_request_duration",
    ],
    FaultType.HTTP_500: [
        "increased_http_500_count",
        "increased_request_errors",
    ],
    FaultType.DEPENDENCY_TIMEOUT: [
        "dependency_timeout",
        "increased_request_errors",
    ],
    FaultType.SERVICE_UNAVAILABLE: [
        "increased_http_503_count",
        "service_unavailable",
    ],
    FaultType.SLOW_DATABASE: [
        "increased_request_duration",
    ],
    FaultType.DATABASE_CONNECTION_FAILURE: [
        "database_operation_errors",
        "increased_request_errors",
    ],
    FaultType.RATE_LIMIT: [
        "increased_http_429_count",
    ],
    FaultType.INTERMITTENT_FAILURE: [
        "intermittent_request_errors",
    ],
}


@dataclass
class GroundTruthRecord:
    """Expected cause and lifecycle of one injected fault."""

    fault_id: str
    fault_type: str
    target_service: str
    target_component: str | None
    configuration: dict[str, Any]
    expected_symptoms: list[str]
    activated_at: str
    deactivated_at: str | None = None
    status: str = "active"
    notes: str | None = None


class GroundTruthRecorder:
    """Record experiment truth in a local JSON Lines file."""

    def __init__(
        self,
        output_path: str | Path | None = None,
    ) -> None:
        if output_path is None:
            output_path = (
                Path(__file__).resolve().parent
                / "data"
                / "ground_truth.jsonl"
            )

        self.output_path = Path(output_path)
        self._records: dict[str, GroundTruthRecord] = {}

    def start(
        self,
        fault_id: str,
        config: FaultConfig,
    ) -> GroundTruthRecord:
        """Record the start of a fault experiment."""

        if fault_id in self._records:
            raise ValueError(
                f"Ground-truth record already exists: {fault_id}"
            )

        record = GroundTruthRecord(
            fault_id=fault_id,
            fault_type=config.fault_type.value,
            target_service=config.target_service,
            target_component=config.target_component,
            configuration={
                "delay_ms": config.delay_ms,
                "timeout_ms": config.timeout_ms,
                "failure_probability": config.failure_probability,
                "status_code": config.status_code,
                "retry_after_seconds": config.retry_after_seconds,
                "enabled": config.enabled,
                "metadata": dict(config.metadata),
            },
            expected_symptoms=EXPECTED_SYMPTOMS[
                config.fault_type
            ].copy(),
            activated_at=datetime.now(timezone.utc).isoformat(),
        )

        self._records[fault_id] = record
        self._write(record)

        return record

    def stop(
        self,
        fault_id: str,
        notes: str | None = None,
    ) -> GroundTruthRecord:
        """Mark a fault experiment as stopped."""

        try:
            record = self._records[fault_id]
        except KeyError as exc:
            raise KeyError(
                f"No ground-truth record found: {fault_id}"
            ) from exc

        if record.status != "active":
            raise ValueError(
                f"Record {fault_id} is already stopped"
            )

        record.deactivated_at = datetime.now(
            timezone.utc
        ).isoformat()
        record.status = "completed"
        record.notes = notes

        self._write(record)

        return record

    def get(self, fault_id: str) -> GroundTruthRecord:
        """Retrieve a record tracked during this process."""

        try:
            return self._records[fault_id]
        except KeyError as exc:
            raise KeyError(
                f"No ground-truth record found: {fault_id}"
            ) from exc

    def _write(self, record: GroundTruthRecord) -> None:
        """Append a snapshot to the JSON Lines file."""

        self.output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with self.output_path.open(
            "a",
            encoding="utf-8",
        ) as file:
            file.write(
                json.dumps(asdict(record), sort_keys=True) + "\n"
            )
