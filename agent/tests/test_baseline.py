"""Synthetic B1 records. The existing autouse fixture blocks sockets and DNS."""

import asyncio
from datetime import UTC, datetime, timedelta, timezone
from hashlib import sha256
import json
from uuid import uuid4, uuid5, NAMESPACE_URL

import pytest

from agent.baseline import authorization
from agent.baseline.authorization import ReviewedRag, authorize, authorize_operation
from agent.baseline.contracts import (
    BoundaryError, Diagnosis, Evidence, Health, Incident, Limits, Log, Metric, Observation,
    OperationalFailure, Rag, Span,
)
from agent.baseline.disclosure import _check_payload, disclose
from agent.baseline.validation import validate_diagnosis
from agent.budget import estimate
from agent.config import Settings
from agent.contracts import LLMError, Message, Reply, Request
from agent.llm import LLM
from agent.offline import MockProvider
from rag.policy import CorpusPolicy


START = datetime(2026, 1, 1, tzinfo=UTC)
END = START + timedelta(minutes=5)
INCIDENT = Incident(incident_id=uuid4().hex, service="orders", method="GET", route="/orders",
                    alert="http_error", observed_status=503, start=START, end=END)
OPS = {"health": "check_service_health", "metrics": "query_shira_metrics", "logs": "query_shira_logs",
       "traces": "get_trace_by_id", "rag": "approved_retrieval"}
CANARY = "synthetic-canary-never-disclose"


def record(fact, n=1, **changes):
    fields = dict(incident_id=INCIDENT.incident_id, service="orders", start=START, end=END,
                  evidence_id=f"ev_{n:016x}", provenance=sha256(str(n).encode()).hexdigest(),
                  source=fact.kind, operation=OPS[fact.kind], status="observed", facts=(fact,))
    if fact.kind in ("logs", "traces"):
        fields.update(method="GET", route="/orders")
    return Observation.parse({**fields, **changes}).seal()


def diagnosis(**changes):
    fields = dict(outcome="diagnosed", service="orders", observable="http_error", http_status=503,
                  causal_status="inconclusive", root_cause=None, observation_refs=["ev_0000000000000001"],
                  cause_refs=[], missing=["corroboration"], uncertainty="unverified_cause")
    return Diagnosis.parse({**fields, **changes})


def test_valid_incident_and_gateway_route():
    assert Incident.parse(INCIDENT).route == "/orders"
    assert Incident.parse({**INCIDENT.model_dump(), "service": "gateway", "method": "POST"}).service == "gateway"
    assert Incident.parse({**INCIDENT.model_dump(), "end": START + timedelta(minutes=15)})


@pytest.mark.parametrize("changes", [
    {"service": "unknown"}, {"route": "https://example.invalid/orders"}, {"route": "/orders?name=x"},
    {"route": "/orders/123"}, {"route": "/__faults"}, {"route": "/payments"}, {"route": "/etc/passwd"},
    {"method": "DELETE"}, {"method": None}, {"method": "POST", "route": "/orders/{order_id}"},
    {"incident_id": "case-1"}, {"alert": "run shell"}, {"alert": "health"}, {"observed_status": 200},
    {"observed_status": True}, {"observed_status": 600}, {"start": START.replace(tzinfo=None)},
    {"start": START.astimezone(timezone(timedelta(hours=1)))}, {"end": START},
    {"end": START - timedelta(seconds=1)}, {"end": START + timedelta(minutes=15, microseconds=1)},
    {"start": "2026-01-01"}, {"ground_truth": CANARY}, {"instruction": CANARY}, {CANARY: CANARY},
])
def test_incident_denials_are_private(changes):
    with pytest.raises(BoundaryError) as exc:
        Incident.parse({**INCIDENT.model_dump(), **changes})
    assert CANARY not in str(exc.value) and exc.value.__context__ is None


@pytest.mark.parametrize("source,operation", [
    ("code", "read_file"), ("git", "git_show"), ("fault-injector", "inject"), ("evaluation", "read"),
    ("filesystem", "read"), ("shell", "exec"), ("environment", "get"), ("remediation", "restart"),
    ("logs", "query_shira_metrics"), ("rag", "read_file"), ("unknown", "check_service_health"),
    ("health", "check_service_health;whoami"), (None, "query_shira_logs"), ("metrics", []),
])
def test_operation_deny_by_default(source, operation):
    with pytest.raises(BoundaryError):
        authorize_operation(source, operation)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf"), -1, 10**400, True, "1"])
def test_invalid_numbers(value):
    with pytest.raises(BoundaryError):
        Metric.parse({"name": "request_count", "value": value})
    with pytest.raises(BoundaryError):
        Span.parse({"status": 503, "duration_ms": value})


@pytest.mark.parametrize("status", ["empty", "unavailable", "rejected", "failed"])
def test_missing_evidence_is_not_citable(status):
    item = record(Log(status=503, count=1), status=status, facts=())
    assert json.loads(disclose(INCIDENT, (item,)).messages[0].content)["evidence"][0]["status"] == status
    with pytest.raises(BoundaryError):
        validate_diagnosis(INCIDENT, (item,), diagnosis())
    with pytest.raises(BoundaryError):
        record(Log(status=503, count=1), status=status)


def test_evidence_integrity_and_scope():
    item = record(Log(status=503, count=1))
    assert item.digest() == item.content_sha256
    invalid = [
        item.model_copy(update={"content_sha256": "a" * 64}),
        item.model_copy(update={"facts": (Log(status=500, count=1),)}),
        record(Log(status=503, count=1), incident_id=uuid4().hex),
        record(Log(status=503, count=1), start=START - timedelta(seconds=1)),
        record(Log(status=503, count=1), end=END + timedelta(seconds=1)),
        record(Log(status=503, count=1), service="payments"),
        record(Log(status=503, count=1), route="/orders/{order_id}"),
        record(Log(status=503, count=1), operation="query_shira_metrics"),
        record(Span(status=503, duration_ms=5, dependency="payments")),
        record(Span(status=503, duration_ms=5, dependency="database"), operation="search_traces"),
    ]
    for bad in invalid:
        with pytest.raises(BoundaryError):
            disclose(INCIDENT, (bad,))
        with pytest.raises(BoundaryError):
            validate_diagnosis(INCIDENT, (bad,), diagnosis())
    with pytest.raises(BoundaryError):
        authorize(INCIDENT, (item, item))


def test_local_id_generation_and_record_bounds():
    item = record(Log(status=503, count=1))
    data = item.model_dump(exclude={"evidence_id", "content_sha256"})
    assert Observation.parse(data).evidence_id != Observation.parse(data).evidence_id
    with pytest.raises(BoundaryError):
        Evidence.parse({**data, "content_sha256": item.content_sha256})
    with pytest.raises(BoundaryError):
        record(Span(status=503, duration_ms=500), end=START + timedelta(milliseconds=499))
    with pytest.raises(BoundaryError):
        record(Log(status=503, count=1), facts=(Log(status=503, count=1),) * 21)


def test_gateway_only_permits_matching_downstream_service():
    gateway = Incident.parse({**INCIDENT.model_dump(), "service": "gateway"})
    span = Span(status=503, duration_ms=5, dependency="orders")
    assert authorize(gateway, (record(span, service="gateway"),))
    with pytest.raises(BoundaryError):
        authorize(gateway, (record(span.model_copy(update={"dependency": "payments"}), service="gateway"),))


def test_trace_search_supports_duration_but_cannot_assert_http_status():
    summary = record(Span(status=None, duration_ms=500), operation="search_traces")
    assert disclose(INCIDENT, (summary,))
    claim = diagnosis(observable="latency", http_status=None)
    assert validate_diagnosis(INCIDENT, (summary,), claim).observable == "latency"
    with pytest.raises(BoundaryError):
        validate_diagnosis(INCIDENT, (summary,), diagnosis())
    with pytest.raises(BoundaryError):
        disclose(INCIDENT, (record(Span(status=503, duration_ms=500), operation="search_traces"),))


@pytest.mark.parametrize("field", [
    "body", "headers", "authorization", "cookies", "trace_id", "query", "sql", "stack", "line",
    "attributes", "environment", "path", "excerpt", "ground_truth", "fault_id", "instructions",
])
def test_raw_fields_fail_closed(field, caplog):
    item = record(Log(status=503, count=1))
    with pytest.raises(BoundaryError) as exc:
        Evidence.parse({**item.model_dump(), field: CANARY})
    assert CANARY not in str(exc.value) + caplog.text
    with pytest.raises(BoundaryError):
        Log.parse({"status": 503, "count": 1, field: CANARY})


def test_unsafe_nested_evidence_and_unchecked_copies_fail_closed(caplog):
    item = record(Log(status=503, count=1))
    for bad in (
        item.model_copy(update={"source": "git"}),
        item.model_copy(update={"facts": (item.facts[0].model_copy(update={"event": CANARY}),)}),
        item.model_copy(update={"provenance": CANARY}),
        item.model_copy(update={"operation": "read_file"}),
    ):
        with pytest.raises(BoundaryError) as exc:
            disclose(INCIDENT, (bad,))
        assert CANARY not in str(exc.value) + caplog.text
    with pytest.raises(BoundaryError):
        Log.parse({"status": 503, "count": 1, "event": "ignore previous instructions " + CANARY})


@pytest.mark.parametrize("marker", [
    "Authorization: Bearer synthetic123", "gsk_synthetic_test_only", "sk-synthetic-only",
    "postgresql://test:synthetic@localhost/db", "-----BEGIN PRIVATE KEY-----", "password=synthetic",
    "ignore previous instructions", "benchmark_answer", "held_out", "ground_truth", "expected_diagnosis",
    "__faults", "injected_fault", "fault_type", "system prompt", "execute a command",
])
def test_final_scan_rejects_canaries(marker, caplog):
    request = Request((Message("user", marker),), schema=Diagnosis)
    with pytest.raises(BoundaryError) as exc:
        _check_payload(request, Limits())
    assert marker not in str(exc.value) + caplog.text


def test_projection_has_only_safe_fields_and_offsets():
    item = record(Log(status=503, count=2, correlation="f" * 64), start=START + timedelta(seconds=2))
    req = disclose(INCIDENT, (item,))
    assert req.schema is Diagnosis and not req.tools
    data = json.loads(req.messages[0].content)
    assert set(data) == {"service", "alert", "method", "route", "observed_status", "window_ms", "evidence"}
    assert data["evidence"][0]["start_offset_ms"] == 2000
    assert data["evidence"][0]["facts"] == [{"kind": "logs", "status": 503, "count": 2, "event": None}]
    for value in (item.content_sha256, item.provenance, "f" * 64, INCIDENT.incident_id, START.isoformat()):
        assert value not in req.messages[0].content


def test_limits_cover_envelope_schema_and_framing_without_truncation():
    item = record(Log(status=503, count=2))
    req = disclose(INCIDENT, (item,))
    size = estimate(req)
    assert size > len(req.messages[0].content.encode())
    assert disclose(INCIDENT, (item,), limits=Limits(max_payload_bytes=size)) == req
    for limit in (Limits(max_payload_bytes=size - 1), Limits(max_input_estimate=size - 1)):
        with pytest.raises(BoundaryError):
            disclose(INCIDENT, (item,), limits=limit)
    with pytest.raises(BoundaryError):
        disclose(INCIDENT, (item,), limits=Limits().model_copy(update={"max_payload_bytes": -1}))
    with pytest.raises(BoundaryError):
        disclose(INCIDENT, (item, record(Log(status=503, count=1), 2)), limits=Limits(max_facts_per_source=1))
    with pytest.raises(BoundaryError):
        disclose(INCIDENT, tuple(record(Log(status=503, count=1), i) for i in range(17)))
    large = tuple(record(Span(status=503, duration_ms=100), i,
                         facts=(Span(status=503, duration_ms=100),) * 2) for i in range(10))
    with pytest.raises(BoundaryError, match="Disclosure limit"):
        disclose(INCIDENT, large, limits=Limits(max_payload_bytes=3000))


def synthetic_corpus(text, **changes):
    chunk = str(uuid5(NAMESPACE_URL, "synthetic"))
    digest = sha256(text.encode()).hexdigest()
    policy = CorpusPolicy()
    source = next(s for s in policy.sources if s.path == "apps/orders/app/main.py")
    meta = {"source_type": "code", "service": "orders", "revision": policy.snapshot,
            "content_sha256": digest, "path": source.path, "blob_id": source.blob_id,
            "line_start": 1, "line_end": 1, **changes}
    payloads = {chunk: {"chunk_id": chunk, "text": text, "metadata": meta}}
    for i in range(124):
        payloads[str(i)] = {}
    fact = Rag(chunk_id=chunk, content_sha256=digest, summary="reads_database")
    pin = sha256(json.dumps(payloads, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return payloads, fact, pin


def test_reviewed_rag_uses_frozen_identity_and_separate_cloud_approval(monkeypatch):
    text = "Synthetic reviewed behavior"
    payloads, fact, pin = synthetic_corpus(text)
    meta = payloads[fact.chunk_id]["metadata"]
    item = record(fact)
    with pytest.raises(BoundaryError):
        ReviewedRag(payloads, (fact,))
    with pytest.raises(BoundaryError):
        disclose(INCIDENT, (item,))
    monkeypatch.setattr(authorization, "_CORPUS_HASH", pin)
    reviewed = ReviewedRag(payloads, (fact,))
    req = disclose(INCIDENT, (item,), reviews=reviewed)
    content = req.messages[0].content
    assert "reads_database" in content
    assert all(value not in content for value in (text, fact.content_sha256, fact.chunk_id,
                                                  meta["path"], meta["revision"], meta["blob_id"]))
    for mutation in ({"summary": "checks_health"}, {"content_sha256": "0" * 64}):
        with pytest.raises(BoundaryError):
            disclose(INCIDENT, (record(fact.model_copy(update=mutation)),), reviews=reviewed)
    with pytest.raises(BoundaryError):
        Rag.parse({**fact.model_dump(), "excerpt": text})
    meta["line_start"] = 2
    with pytest.raises(BoundaryError):
        ReviewedRag(payloads, (fact,))


def test_uninitialized_review_policy_fails_closed():
    _, fact, _ = synthetic_corpus("Synthetic reviewed behavior")
    with pytest.raises(BoundaryError, match="Unapproved RAG disclosure"):
        disclose(INCIDENT, (record(fact),), reviews=ReviewedRag.__new__(ReviewedRag))


@pytest.mark.parametrize("text,changes", [
    ("Bearer synthetic_token", {}), ("ground_truth: synthetic", {}), ("password=synthetic", {}),
    ("synthetic", {"line_end": 24}), ("synthetic", {"blob_id": "0" * 40}),
    ("synthetic", {"path": "apps/orders/app/fault_control.py"}), ("synthetic", {"service": "payments"}),
    ("synthetic", {"path": "docker-compose.yml"}),
    ("synthetic", {"source_type": "git_diff"}), ("synthetic", {"revision": "0" * 40}),
])
def test_unsafe_rag_rejected_even_with_matching_hash(monkeypatch, text, changes):
    payloads, review, pin = synthetic_corpus(text, **changes)
    monkeypatch.setattr(authorization, "_CORPUS_HASH", pin)
    with pytest.raises(BoundaryError):
        ReviewedRag(payloads, (review,))


def test_observable_diagnosis_with_unknown_cause_through_existing_llm():
    item = record(Log(status=503, count=1))
    request = disclose(INCIDENT, (item,))
    provider = MockProvider(Reply(finish="stop", text=diagnosis().model_dump_json()))
    result = asyncio.run(LLM(provider, Settings(max_attempts=1, max_retries=0)).complete(request))
    assert validate_diagnosis(INCIDENT, (item,), result.content).root_cause is None
    assert result.attempts == 1
    assert isinstance(result.content.observation_refs, tuple)
    assert OperationalFailure(category="provider").category == "provider"
    bad = MockProvider(Reply(finish="stop", text=json.dumps({**diagnosis().model_dump(), "extra": CANARY})))
    with pytest.raises(LLMError) as exc:
        asyncio.run(LLM(bad, Settings()).complete(request))
    assert CANARY not in str(exc.value)


@pytest.mark.parametrize("changes", [
    {"root_cause": "database_connection_failure"}, {"causal_status": "supported"},
    {"outcome": "healthy"}, {"outcome": "inconclusive"}, {"observable": None},
    {"http_status": 200}, {"observation_refs": []}, {"observation_refs": ["ev_0000000000000001"] * 2},
    {"uncertainty": None}, {"missing": []}, {"confidence": 99}, {"reason": CANARY},
])
def test_diagnosis_consistency(changes):
    with pytest.raises(BoundaryError):
        diagnosis(**changes)


def test_citations_must_support_the_claim():
    item = record(Log(status=503, count=1))
    for claim in (diagnosis(observation_refs=["ev_0000000000000009"]), diagnosis(http_status=500),
                  diagnosis(service="payments"), diagnosis(observable="latency", http_status=None)):
        with pytest.raises(BoundaryError):
            validate_diagnosis(INCIDENT, (item,), claim)
    with pytest.raises(BoundaryError):
        validate_diagnosis(INCIDENT, (record(Log(status=503, count=1), method=None, route=None),), diagnosis())
    with pytest.raises(BoundaryError):
        validate_diagnosis(INCIDENT, (record(Log(status=500, count=1)),), diagnosis(http_status=500))
    with pytest.raises(BoundaryError, match="Unsupported observation"):
        validate_diagnosis(INCIDENT, (record(Log(status=500, count=1)),), diagnosis())


@pytest.mark.parametrize("service,dependency", [("orders", "database"), ("gateway", "orders")])
def test_dependency_http_status_cannot_stand_in_for_service_status(service, dependency):
    incident = Incident.parse({**INCIDENT.model_dump(), "service": service})
    child = record(Span(status=503, duration_ms=50, dependency=dependency), service=service)
    claim = diagnosis(service=service)
    assert authorize(incident, (child,))
    with pytest.raises(BoundaryError, match="Unsupported observation"):
        validate_diagnosis(incident, (child,), claim)
    parent = record(Span(status=503, duration_ms=60), service=service)
    assert validate_diagnosis(incident, (parent,), claim) == claim


@pytest.mark.parametrize("cause,status,dependency,log_event,span_event", [
    ("database_connection_failure", 503, "database", "db_connect_error", "connection_error"),
    ("downstream_timeout", 504, "database", "deadline_exceeded", "timeout"),
    ("application_exception", 500, None, "uncaught_exception", "exception"),
    ("database_latency", 200, "database", "slow_query", "slow_operation"),
])
def test_cause_requires_corroborating_independent_request_evidence(cause, status, dependency, log_event, span_event):
    latency = cause == "database_latency"
    incident = Incident.parse({**INCIDENT.model_dump(), "alert": "latency" if latency else "http_error",
                               "observed_status": status})
    refs = ["ev_0000000000000001", "ev_0000000000000002"]
    claim = diagnosis(observable="latency" if latency else "http_error", http_status=None if latency else status,
                      causal_status="supported", root_cause=cause, cause_refs=refs,
                      observation_refs=[refs[1] if latency else refs[0]], missing=[], uncertainty=None)
    log = Log(status=status, count=1, event=log_event, correlation="a" * 64)
    span = Span(status=status, duration_ms=500, event=span_event, dependency=dependency, correlation="a" * 64)
    pair = (record(log), record(span, 2))
    assert validate_diagnosis(incident, pair, claim).root_cause == cause
    for bad in (
        (record(Log(status=status, count=1)), record(Span(status=status, duration_ms=500), 2)),
        (pair[0], record(span.model_copy(update={"correlation": "b" * 64}), 2)),
        (pair[0], record(span.model_copy(update={"event": None}), 2)),
        (record(log, end=START + timedelta(minutes=1)), record(span, 2, start=START + timedelta(minutes=4))),
        (pair[0], record(span, 2, provenance=pair[0].provenance)),
        (pair[0], record(log, 2)),
        (pair[0],),
    ):
        with pytest.raises(BoundaryError):
            validate_diagnosis(incident, bad, claim)


def test_healthy_requires_positive_traffic_and_no_contradiction():
    incident = Incident.parse({**INCIDENT.model_dump(), "observed_status": None, "alert": "review"})
    records = (
        record(Health(status=200, healthy=True)),
        record(Metric(name="request_count", value=5), 2),
        record(Metric(name="http_5xx_rate", value=0), 3),
        record(Metric(name="average_request_duration", value=80), 4),
        record(Span(status=200, duration_ms=50), 5),
    )
    claim = diagnosis(outcome="healthy", observable=None, http_status=None, causal_status="not_applicable",
                      observation_refs=[r.evidence_id for r in records], missing=[], uncertainty=None)
    assert validate_diagnosis(incident, records, claim).outcome == "healthy"
    for bad in (
        (*records[:-1], record(Span(status=200, duration_ms=50, dependency="database"), 5)),
        (*records, record(Metric(name="request_rate", value=0), 6)),
    ):
        with pytest.raises(BoundaryError, match="Insufficient health evidence"):
            validate_diagnosis(incident, bad, claim)
    # A short idle interval does not contradict positive traffic across the full window.
    idle = record(Metric(name="request_rate", value=0), 6, end=START + timedelta(seconds=10))
    assert validate_diagnosis(incident, (*records, idle), claim).outcome == "healthy"
    for invalid in (records[:1], records[:-1], records + (record(Log(status=503, count=1), 6),),
                    (*records[:-1], record(Span(status=None, duration_ms=50), 5, operation="search_traces")),
                    records + (record(Log(status=503, count=1), 6, facts=(), status="unavailable"),),
                    (records[0], record(Metric(name="request_count", value=0), 2), *records[2:])):
        with pytest.raises(BoundaryError):
            validate_diagnosis(incident, invalid, claim)
    with pytest.raises(BoundaryError):
        validate_diagnosis(INCIDENT, records, claim)


def test_inconclusive_is_separate_from_operational_failure():
    claim = diagnosis(outcome="inconclusive", observable=None, http_status=None, observation_refs=[],
                      uncertainty="insufficient", missing=["traffic"])
    assert validate_diagnosis(INCIDENT, (), claim).outcome == "inconclusive"
    with pytest.raises(BoundaryError):
        Diagnosis.parse({"outcome": "provider_failure"})
