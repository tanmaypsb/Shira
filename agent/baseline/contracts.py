"""Strict, bounded local inputs and the provider-neutral diagnosis schema."""

from datetime import datetime, timedelta
from hashlib import sha256
import json
from secrets import token_hex
from typing import Annotated, Literal

from pydantic import BeforeValidator, ConfigDict, Field, ValidationError, model_validator

from ..contracts import Schema

Service = Literal["gateway", "orders", "payments", "inventory"]
Method = Literal["GET", "POST"]
Route = Literal[
    "/health", "/orders", "/orders/{order_id}", "/payments", "/payments/{payment_id}",
    "/inventory", "/inventory/{sku}", "/inventory/reservations",
]
Source = Literal["health", "metrics", "logs", "traces", "rag"]
Status = Annotated[int, Field(ge=100, le=599)]
Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$", min_length=64, max_length=64)]
IncidentId = Annotated[str, Field(pattern=r"^[0-9a-f]{12}4[0-9a-f]{3}[89ab][0-9a-f]{15}$", max_length=32)]
EvidenceId = Annotated[str, Field(pattern=r"^ev_[0-9a-f]{16}$", max_length=19)]
ChunkId = Annotated[str, Field(pattern=r"^[0-9a-f]{8}-[0-9a-f]{4}-5[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$",
                               max_length=36)]
Duration = Annotated[float, Field(ge=0, le=900_000, allow_inf_nan=False)]
Count = Annotated[int, Field(ge=0, le=1_000_000)]
Cause = Literal["database_connection_failure", "downstream_timeout", "application_exception", "database_latency"]
LogEvent = Literal["db_connect_error", "deadline_exceeded", "uncaught_exception", "slow_query"]
SpanEvent = Literal["connection_error", "timeout", "exception", "slow_operation"]
Summary = Literal["forwards_status", "validates_page_size", "reads_database", "checks_health"]
MAX_WINDOW = timedelta(minutes=15)
SLOW_MS = 300


class BoundaryError(ValueError):
    """Safe failure for callers. Never attach rejected values or Pydantic error details."""


class Record(Schema):
    model_config = ConfigDict(frozen=True, revalidate_instances="always", allow_inf_nan=False)

    def __repr__(self):
        return f"<{type(self).__name__}>"

    __str__ = __repr__

    @classmethod
    def parse(cls, data):
        """Validate untrusted input without propagating raw validation errors."""
        try:
            return cls.model_validate(data, strict=True)
        except (ValidationError, TypeError, ValueError, OverflowError, RecursionError):
            pass
        raise BoundaryError("Invalid baseline record")


class Window(Record):
    start: datetime
    end: datetime

    @model_validator(mode="after")
    def check_window(self):
        if any(t.utcoffset() != timedelta(0) for t in (self.start, self.end)):
            raise ValueError("UTC required")
        if not timedelta(0) < self.end - self.start <= MAX_WINDOW:
            raise ValueError("Invalid observation interval")
        return self


class Incident(Window):
    incident_id: IncidentId
    service: Service
    alert: Literal["http_error", "latency", "health", "review"]
    method: Method | None = None
    route: Route | None = None
    observed_status: Status | None = None

    @model_validator(mode="after")
    def check_context(self):
        if (self.route is None) != (self.method is None):
            raise ValueError("Method and route must be paired")
        if self.route:
            target = self.route.split("/")[1]
            if target != "health" and self.service not in ("gateway", target):
                raise ValueError("Route outside service")
            if self.method == "POST" and self.route not in (
                "/orders", "/payments", "/inventory/reservations",
            ):
                raise ValueError("Unsupported method")
            if self.method == "GET" and self.route == "/inventory/reservations":
                raise ValueError("Unsupported method")
        if self.alert == "health" and self.route not in (None, "/health"):
            raise ValueError("Health alert requires health route")
        if self.observed_status is not None:
            if self.route is None or (self.alert == "http_error" and self.observed_status < 400):
                raise ValueError("Inconsistent observed status")
        return self


class Health(Record):
    kind: Literal["health"] = "health"
    status: Status
    healthy: bool

    @model_validator(mode="after")
    def check_status(self):
        if self.healthy != (200 <= self.status < 300):
            raise ValueError("Inconsistent health response")
        return self


class Metric(Record):
    kind: Literal["metrics"] = "metrics"
    name: Literal["request_count", "request_rate", "http_5xx_rate", "average_request_duration"]
    # Counts and per-second rates can be fractional in Prometheus. Durations are milliseconds.
    value: Annotated[float, Field(ge=0, le=1_000_000, allow_inf_nan=False)]

    @model_validator(mode="after")
    def check_duration(self):
        if self.name == "average_request_duration" and self.value > 900_000:
            raise ValueError("Invalid duration")
        return self


class Log(Record):
    kind: Literal["logs"] = "logs"
    status: Status
    count: Annotated[int, Field(ge=1, le=1_000_000)]
    event: LogEvent | None = None
    correlation: Digest | None = None

    @model_validator(mode="after")
    def check_event(self):
        if self.event and (not self.correlation or self.count != 1):
            raise ValueError("Causal events require a single correlated request")
        return self


class Span(Record):
    kind: Literal["traces"] = "traces"
    status: Status | None
    duration_ms: Duration
    dependency: Literal["database", "orders", "payments", "inventory"] | None = None
    event: SpanEvent | None = None
    correlation: Digest | None = None

    @model_validator(mode="after")
    def check_event(self):
        if self.event and (not self.correlation or self.status is None):
            raise ValueError("Missing span correlation")
        if self.event in ("connection_error", "timeout", "slow_operation") and not self.dependency:
            raise ValueError("Missing downstream span")
        if self.event == "slow_operation" and self.duration_ms <= SLOW_MS:
            raise ValueError("Insufficient span latency")
        if self.event == "exception" and self.dependency:
            raise ValueError("Expected application span")
        return self


class Rag(Record):
    kind: Literal["rag"] = "rag"
    chunk_id: ChunkId
    content_sha256: Digest
    summary: Summary


Fact = Annotated[Health | Metric | Log | Span | Rag, Field(discriminator="kind")]


class Observation(Window):
    incident_id: IncidentId
    evidence_id: EvidenceId = Field(default_factory=lambda: "ev_" + token_hex(8))
    service: Service
    source: Source
    operation: Literal["check_service_health", "query_shira_metrics", "query_shira_logs",
                       "search_traces", "get_trace_by_id", "approved_retrieval",
                       "direct_health", "direct_metrics", "docker_access_log", "tempo_lookup"]
    status: Literal["observed", "empty", "unavailable", "rejected", "failed"]
    provenance: Digest
    facts: tuple[Fact, ...] = Field(max_length=20)
    route: Route | None = None
    method: Method | None = None

    @model_validator(mode="after")
    def check_facts(self):
        if (self.status == "observed") != bool(self.facts) or any(f.kind != self.source for f in self.facts):
            raise ValueError("Inconsistent evidence status or source")
        if (self.route is None) != (self.method is None):
            raise ValueError("Incomplete route")
        if self.source in ("health", "rag") and self.route is not None:
            raise ValueError("Service-wide evidence cannot assert a route")
        if self.source == "metrics" and self.route is not None and (
                self.operation, self.service, self.method, self.route
        ) != ("query_shira_metrics", "gateway", "GET", "/orders"):
            raise ValueError("Unsupported route metric")
        if self.source in ("health", "metrics") and len(self.facts) > 1 and self.operation != "direct_metrics":
            raise ValueError("One observation per check")
        if any(isinstance(f, Span) and f.duration_ms > (self.end - self.start).total_seconds() * 1000
               for f in self.facts):
            raise ValueError("Span exceeds observation interval")
        if any(isinstance(f, (Log, Span)) and f.event for f in self.facts) and not self.route:
            raise ValueError("Causal evidence requires a route")
        return self

    def digest(self):
        data = self.model_dump(mode="json", exclude={"content_sha256"})
        return sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    def seal(self):
        record = Observation.parse(self)
        return Evidence.parse({**record.model_dump(), "content_sha256": record.digest()})


class Evidence(Observation):
    # A sealed record must carry its original ID rather than minting a new one on input.
    evidence_id: EvidenceId
    content_sha256: Digest

    @model_validator(mode="after")
    def check_digest(self):
        if self.digest() != self.content_sha256:
            raise ValueError("Evidence integrity failure")
        return self


class Limits(Record):
    max_evidence: int = Field(default=16, ge=1, le=16)
    max_facts_per_source: int = Field(default=20, ge=1, le=20)
    max_payload_bytes: int = Field(default=12 * 1024, ge=1, le=12 * 1024)
    max_input_estimate: int = Field(default=12_000, ge=1, le=12_000)


def _immutable_array(value):
    # The provider parses JSON into Python lists before strict Pydantic validation.
    return tuple(value) if type(value) is list else value


class Diagnosis(Record):
    """Required JSON fields, including explicit nulls. Claim lists cite fixed typed assertions."""

    outcome: Literal["diagnosed", "healthy", "inconclusive"]
    service: Service
    observable: Literal["http_error", "latency", "health_failure"] | None
    http_status: Status | None
    causal_status: Literal["supported", "inconclusive", "not_applicable"]
    root_cause: Cause | None
    observation_refs: Annotated[tuple[EvidenceId, ...], BeforeValidator(_immutable_array)] = Field(max_length=8)
    cause_refs: Annotated[tuple[EvidenceId, ...], BeforeValidator(_immutable_array)] = Field(max_length=2)
    missing: Annotated[
        tuple[Literal["traffic", "health", "metrics", "logs", "traces", "corroboration"], ...],
        BeforeValidator(_immutable_array),
    ] = Field(max_length=6)
    uncertainty: Literal["insufficient", "conflicting", "unverified_cause"] | None

    @model_validator(mode="after")
    def check_claims(self):
        for items in (self.observation_refs, self.cause_refs, self.missing):
            if len(set(items)) != len(items):
                raise ValueError("Duplicate claim entry")
        if (self.observable == "http_error") != (self.http_status is not None):
            raise ValueError("Inconsistent HTTP claim")
        if self.http_status is not None and self.http_status < 400:
            raise ValueError("Expected error status")
        if self.outcome == "diagnosed":
            if not self.observable or not self.observation_refs or self.causal_status == "not_applicable":
                raise ValueError("Missing observable diagnosis")
        elif self.observable or (self.outcome == "healthy") != bool(self.observation_refs):
            raise ValueError("Inconsistent outcome")
        if self.causal_status == "supported":
            if self.outcome != "diagnosed" or not self.root_cause or len(self.cause_refs) != 2:
                raise ValueError("Missing causal support")
        elif self.root_cause or self.cause_refs:
            raise ValueError("Unsupported root cause")
        if self.outcome == "healthy" and self.causal_status != "not_applicable":
            raise ValueError("Healthy outcome cannot assert a cause")
        if self.outcome == "inconclusive" and self.causal_status != "inconclusive":
            raise ValueError("Expected inconclusive cause")
        if self.causal_status == "inconclusive":
            if not self.uncertainty or not self.missing:
                raise ValueError("Missing uncertainty")
            if self.outcome == "inconclusive" and self.uncertainty == "unverified_cause":
                raise ValueError("No observable claim to explain")
        elif self.uncertainty or self.missing:
            raise ValueError("Unexpected uncertainty")
        return self


class OperationalFailure(Record):
    category: Literal["collection", "authorization", "disclosure", "provider", "validation", "budget"]
