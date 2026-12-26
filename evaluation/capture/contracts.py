"""B2 capture records. Direct observations retain their actual backend identities."""

from datetime import UTC, datetime, timedelta
from hashlib import sha256
from typing import Annotated, Literal
from uuid import uuid4

from pydantic import Field, model_validator

from agent.baseline.contracts import (
    BoundaryError, Digest, EvidenceId, Incident, IncidentId, Record, Status, Window,
)

Scenario = Literal["healthy", "http_500", "latency"]
Outcome = Literal["observed", "empty", "unavailable", "rejected", "failed"]
Service = Literal["gateway", "orders"]
Resource = Literal["gateway", "orders", "postgres", "tempo", "capture", "lab"]
ResourceId = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
TraceId = Annotated[str, Field(pattern=r"^[a-f0-9]{32}$")]
Backend = Literal["direct_health", "direct_metrics", "docker_access_log", "tempo_lookup"]
REQUESTS = 10
RESPONSE_BYTES = 1024 * 1024
CAPTURE_BYTES = 10 * RESPONSE_BYTES
MAX_RECORDS = 100
READINESS_SECONDS = 90
WINDOW_SECONDS = 60
EVIDENCE_SECONDS = 30
RECOVERY_SECONDS = 30


class CaptureError(RuntimeError):
    """Only fixed reason codes cross the evaluator boundary."""

    def __init__(self, reason: str, outcome: Outcome = "failed"):
        super().__init__(reason)
        self.outcome = outcome


class Manifest(Record):
    incident_id: IncidentId
    engine_id: str
    project: str
    resources: dict[Resource, ResourceId] = Field(default_factory=dict)
    images: dict[str, ResourceId] = Field(default_factory=dict)
    state: Literal["preparing", "capturing", "recovering", "quarantined", "complete"]
    creation_started: bool = False
    recovered: bool = False
    cleaned: bool = False
    export_sha256: Digest | None = None

    @model_validator(mode="after")
    def check_identity(self):
        if self.project != "b2" + self.incident_id or len(set(self.resources.values())) != len(self.resources):
            raise ValueError("Invalid capture ownership")
        if self.state == "complete" and not (self.creation_started and self.cleaned and self.recovered and self.export_sha256):
            raise ValueError("Incomplete capture")
        return self


class Truth(Record):
    incident_id: IncidentId
    scenario: Scenario
    fault_id: IncidentId
    delay_ms: Literal[500] = 500


class RequestSample(Window):
    trace_id: TraceId
    status: Status
    duration_ms: float = Field(ge=0, le=60000)
    # The client duration is monotonic. UTC can be stepped by the WSL clock sync.
    # Runtime.request checks the duration against the enclosing monotonic interval.


class CaptureRecord(Window):
    """A bounded capture projection, independent of the MCP fact contracts."""

    evidence_id: EvidenceId
    backend: Backend
    service: Service
    provenance: Digest
    statuses: tuple[Status, ...] = Field(max_length=MAX_RECORDS)
    durations_ms: tuple[Annotated[float, Field(ge=0, le=60000)], ...] = Field(max_length=MAX_RECORDS)
    count: int = Field(ge=1, le=MAX_RECORDS)

    @model_validator(mode="after")
    def check_measurements(self):
        if self.backend == "direct_health":
            valid = self.count == 1 and self.statuses == (200,) and not self.durations_ms
        elif self.backend == "direct_metrics":
            valid = not self.statuses and len(self.durations_ms) == 1
        elif self.backend == "docker_access_log":
            valid = len(self.statuses) == self.count and not self.durations_ms
        else:
            valid = self.count == len(self.statuses) == len(self.durations_ms) == 1
        if not valid:
            raise ValueError("Invalid capture projection")
        return self


class Handoff(Record):
    incident: Incident
    observations: tuple[CaptureRecord, ...] = Field(max_length=MAX_RECORDS)

    @model_validator(mode="after")
    def check_scope(self):
        i = self.incident
        if ((i.service, i.method, i.route, i.alert, i.observed_status) != ("gateway", "GET", "/orders", "review", None)
                or i.end - i.start > timedelta(seconds=WINDOW_SECONDS)):
            raise ValueError("Unexpected capture scope")
        ids = set()
        for r in self.observations:
            if r.evidence_id in ids or not i.start <= r.start < r.end <= i.end:
                raise ValueError("Invalid observation bounds")
            ids.add(r.evidence_id)
        for service in ("gateway", "orders"):
            for backend in ("direct_health", "direct_metrics", "docker_access_log", "tempo_lookup"):
                entries = [o for o in self.observations if o.service == service and o.backend == backend]
                required = REQUESTS if backend == "tempo_lookup" else 1
                if len(entries) != required or sum(o.count for o in entries) != (1 if backend == "direct_health" else REQUESTS):
                    raise ValueError("Incomplete source")
            logs = next(o for o in self.observations if o.service == service and o.backend == "docker_access_log")
            spans = [o for o in self.observations if o.service == service and o.backend == "tempo_lookup"]
            if logs.statuses != tuple(o.statuses[0] for o in spans):
                raise ValueError("Conflicting source statuses")
        gateway, orders = ([o for o in self.observations if o.service == name and o.backend == "tempo_lookup"]
                           for name in ("gateway", "orders"))
        if any((a.start, a.end, a.statuses, a.provenance) != (b.start, b.end, b.statuses, b.provenance)
               for a, b in zip(gateway, orders)):
            raise ValueError("Unpaired service traces")
        return self


def digest(data: bytes) -> str:
    return sha256(data).hexdigest()


def now() -> datetime:
    return datetime.now(UTC)


def new_truth(scenario: Scenario) -> Truth:
    return Truth.parse({"incident_id": uuid4().hex, "fault_id": uuid4().hex, "scenario": scenario})
