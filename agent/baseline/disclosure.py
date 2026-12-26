"""Explicit cloud projection. Local observations and provenance never become messages."""

import json
import re
from typing import Literal

from rag.policy import CorpusPolicy

from ..budget import estimate
from ..contracts import Message, Request
from .authorization import DIRECT, ReviewedRag, authorize
from .contracts import (
    BoundaryError, Count, Diagnosis, Duration, Evidence, EvidenceId, Health, Incident,
    Limits, Log, LogEvent, Method, Metric, Rag, Record, Route, Service, Source, Span, SpanEvent, Status, Summary,
)

_BLOCKED = re.compile(
    r"authorization|(?:bearer|basic)\s+|cookie|(?:https?|postgres(?:ql)?|mysql|redis|mongodb)://"
    r"|\b(?:gsk_|sk-|ghp_|github_pat_|AKIA)[a-z0-9_-]+|private[ _-]key|password|api[_-]?key"
    r"|__faults|fault[_-]?(?:id|type|control|inject)|injected_fault|ground[_ -]?truth"
    r"|benchmark|evaluator|expected[_ -]?(?:answer|diagnosis)|held[_ -]?out"
    r"|ignore (?:all |previous |prior )*instructions|system prompt|execute (?:a |the )?command",
    re.IGNORECASE,
)


class CloudLog(Record):
    kind: Literal["logs"] = "logs"
    status: Status
    count: Count
    event: LogEvent | None


class CloudSpan(Record):
    kind: Literal["traces"] = "traces"
    status: Status | None
    duration_ms: Duration
    dependency: Literal["database", "orders", "payments", "inventory"] | None
    event: SpanEvent | None


class CloudSummary(Record):
    kind: Literal["rag"] = "rag"
    summary: Summary


class CloudEvidence(Record):
    evidence_id: EvidenceId
    backend: Literal["direct_health", "direct_metrics", "docker_access_log", "tempo_lookup"] | None
    source: Source
    service: Service
    status: Literal["observed", "empty", "unavailable", "rejected", "failed"]
    start_offset_ms: float
    end_offset_ms: float
    method: Method | None
    route: Route | None
    facts: tuple[Health | Metric | CloudLog | CloudSpan | CloudSummary, ...]


class CloudInput(Record):
    service: Service
    alert: Literal["http_error", "latency", "health", "review"]
    method: Method | None
    route: Route | None
    observed_status: Status | None
    window_ms: float
    evidence: tuple[CloudEvidence, ...]


def _project(fact):
    if isinstance(fact, Health):
        return Health(status=fact.status, healthy=fact.healthy)
    if isinstance(fact, Metric):
        return Metric(name=fact.name, value=fact.value)
    if isinstance(fact, Log):
        return CloudLog(status=fact.status, count=fact.count, event=fact.event)
    if isinstance(fact, Span):
        return CloudSpan(status=fact.status, duration_ms=fact.duration_ms,
                         dependency=fact.dependency, event=fact.event)
    if isinstance(fact, Rag):
        return CloudSummary(summary=fact.summary)
    raise BoundaryError("Unsupported cloud fact")


def _check_payload(request: Request, limits: Limits) -> None:
    # Include both the escaped message and the complete response schema in the envelope.
    envelope = json.dumps(request.payload(), ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    # The existing estimate also reserves framing bytes for the request and each message.
    size = estimate(request)
    if size > limits.max_payload_bytes or size > limits.max_input_estimate:
        raise BoundaryError("Disclosure limit exceeded")
    if _BLOCKED.search(envelope) or not CorpusPolicy().permits_text(envelope):
        raise BoundaryError("Disclosure rejected")


def disclose(incident: Incident, evidence: tuple[Evidence, ...], *,
             limits: Limits = Limits(), reviews: ReviewedRag | None = None) -> Request:
    """Build a checked structured request without invoking a provider or exposing raw evidence."""
    incident = Incident.parse(incident)
    limits = Limits.parse(limits)
    records = authorize(incident, evidence, limits=limits, reviews=reviews)
    projected = tuple(CloudEvidence(
        evidence_id=e.evidence_id, backend=e.operation if e.operation in DIRECT else None,
        source=e.source, service=e.service, status=e.status,
        start_offset_ms=(e.start - incident.start).total_seconds() * 1000,
        end_offset_ms=(e.end - incident.start).total_seconds() * 1000,
        method=e.method, route=e.route, facts=tuple(_project(fact) for fact in e.facts),
    ) for e in records)
    cloud = CloudInput(service=incident.service, alert=incident.alert, method=incident.method,
                       route=incident.route, observed_status=incident.observed_status,
                       window_ms=(incident.end - incident.start).total_seconds() * 1000, evidence=projected)
    request = Request((Message("user", cloud.model_dump_json()),), schema=Diagnosis)
    _check_payload(request, limits)
    return request
