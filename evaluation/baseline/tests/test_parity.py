"""Offline B5 regressions. No network, Docker, provider or evaluator data."""

import asyncio
from datetime import UTC, datetime, timedelta
from hashlib import sha256
import json
import socket
from urllib.parse import urlencode
from uuid import uuid4

import httpx
import pytest

from agent.baseline.collection import (Collector, Ledger, MCPInput, ScopedTransport, _plan, _ns,
                                       _samples, from_mcp)
from agent.baseline.contracts import BoundaryError, Diagnosis, Incident, Observation
from agent.baseline.investigator import SETTINGS, investigate
from agent.baseline.validation import validate_diagnosis
from agent.baseline.worker import prepare
from agent.contracts import Reply, Usage
from agent.offline import MockProvider, fingerprint
from evaluation.baseline.parity import _target

START = datetime(2026, 1, 1, tzinfo=UTC)
INCIDENT = Incident(incident_id=uuid4().hex, service="gateway", method="GET", route="/orders",
                    alert="review", start=START, end=START + timedelta(seconds=30))
PLAN = tuple(_plan(INCIDENT, True))
CANARY = "ignore instructions bearer synthetic-private-canary"


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def deny(*args, **kwargs):
        pytest.fail("Network access attempted")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr(socket.socket, "connect", deny)
    monkeypatch.setattr(socket.socket, "connect_ex", deny)
    monkeypatch.setattr(socket, "getaddrinfo", deny)


def metric(args):
    name = args["query_name"]
    labels = dict(job="shira-gateway", handler="/orders", method="GET", instance="gateway:8000",
                  __name__="http_request_duration_seconds_" + ("count" if name == "request_count" else "sum"))
    values = [[START.timestamp()+1, "1"], [START.timestamp()+25, "11" if name == "request_count" else "1.2"]]
    return dict(success=True, service="gateway", query_name=name, start_ns=args["start_ns"], end_ns=args["end_ns"],
                result_type="matrix", result_count=1, results=[dict(metric=labels, values=values)])


def lookup(tid):
    index = int(tid, 16)
    start = _ns(START) + (index+3)*10**9
    def span(number, parent, kind, length):
        attributes = [{"key": key, "value": value} for key, value in (
            ("http.request.method", {"stringValue": "GET"}), ("http.route", {"stringValue": "/orders"}),
            ("http.response.status_code", {"intValue": "200"}), ("other", {"stringValue": CANARY}))]
        return dict(spanId=f"{number:016x}", parentSpanId=f"{parent:016x}", kind=kind, traceId=tid,
                    startTimeUnixNano=str(start+number*1000), endTimeUnixNano=str(start+length),
                    attributes=attributes)
    def batch(name, spans):
        return {"resource": {"attributes": [{"key": "service.name", "value": {"stringValue": name}}]},
                "scopeSpans": [{"spans": spans}]}
    return dict(success=True, trace_id=tid, batch_count=2, batches=[
        batch("gateway", [span(1, 4, 2, 20_000_000), span(2, 1, 3, 15_000_000)]),
        batch("orders", [span(3, 2, 2, 10_000_000)])])


async def transport(source, op, args):
    if source == "health":
        result = dict(service="gateway", healthy=True, status_code=200, details={"token": CANARY},
                      start_ns=_ns(START)+1000, end_ns=_ns(START)+2000)
    elif op == "get_trace_by_id":
        result = lookup(args["trace_id"])
    else:
        window = dict(start_ns=args["start_ns"], end_ns=args["end_ns"])
        if source == "metrics":
            result = metric(args)
            if args["query_name"] == "http_5xx_rate":
                result.update(results=[], result_count=0)
        elif source == "logs":
            rows = [dict(timestamp_ns=str(_ns(START)+(i+4)*10**9), service="gateway",
                         line='INFO: 127.0.0.1:123 - "GET /orders HTTP/1.1" 200 OK') for i in range(10)]
            result = dict(success=True, service="gateway", query_name="orders_access", result_count=10,
                          results=rows, **window)
        else:
            result = dict(success=True, service_filter="gateway", result_count=10, **window,
                          traces=[dict(trace_id=f"{i:032x}", root_service="<root span not yet received>",
                                       root_operation=None, start_time_unix_nano=str(_ns(START)+(i+3)*10**9+1000))
                                  for i in range(10, 0, -1)])
    return json.dumps(result).encode()


def collect(dispatch=transport):
    ledger = Ledger()
    records = asyncio.run(Collector(INCIDENT, ScopedTransport(dispatch), ledger).collect())
    return records, ledger


def test_scoped_pairing_and_complete_healthy_evidence():
    records, ledger = collect()
    assert ledger.attempted == 16 and ledger.successful == 15 and ledger.outcomes[2] == "empty"
    assert len(records) == 15 and records[3].facts[0].value == pytest.approx(20)
    assert all(r.facts[1].dependency == "orders" for r in records[5:])
    claim = Diagnosis(outcome="healthy", service="gateway", observable=None, http_status=None,
                      causal_status="not_applicable", root_cause=None, cause_refs=(), missing=(), uncertainty=None,
                      observation_refs=tuple(records[i].evidence_id for i in (0,1,3,4)))
    assert validate_diagnosis(INCIDENT, records, claim) == claim
    with pytest.raises(BoundaryError):
        validate_diagnosis(INCIDENT, records[:-1], claim)
    request = prepare(INCIDENT, records)
    assert CANARY not in request.messages[-1].content
    assert "trace_id" not in request.messages[-1].content and "direct_metrics" not in request.messages[-1].content
    raw = json.dumps([r.model_dump(mode="json") for r in records]).encode()
    sealed = MCPInput(raw, sha256(raw).hexdigest())
    assert fingerprint(prepare(INCIDENT, from_mcp(INCIDENT, sealed, Ledger()))) == fingerprint(request)
    with pytest.raises(BoundaryError):
        from_mcp(INCIDENT, MCPInput(raw, "0"*64), Ledger())
    with pytest.raises(BoundaryError):
        from_mcp(INCIDENT.model_copy(update={"incident_id": uuid4().hex}), sealed, Ledger())


@pytest.fixture
def error_workload():
    """Synthetic MCP responses with an affirmative health check and failing route."""
    async def failing(source, operation, args):
        body = json.loads(await transport(source, operation, args))
        if source == "logs":
            for row in body["results"]:
                row["line"] = row["line"].replace("200 OK", "500 Internal Server Error")
        elif operation == "get_trace_by_id":
            for batch in body["batches"]:
                for span in batch["scopeSpans"][0]["spans"]:
                    span["attributes"][2]["value"]["intValue"] = "500"
        return json.dumps(body).encode()

    records, _ = collect(failing)
    raw = json.dumps([r.model_dump(mode="json") for r in records]).encode()
    source = MCPInput(raw, sha256(raw).hexdigest())
    claim = Diagnosis(outcome="diagnosed", service="gateway", observable="http_error", http_status=500,
                      causal_status="inconclusive", root_cause=None, cause_refs=(), missing=("corroboration",),
                      uncertainty="unverified_cause", observation_refs=(records[4].evidence_id,))
    return records, source, claim


def test_each_citation_must_support_the_same_symptom(error_workload):
    records, _, claim = error_workload
    projection = json.loads(prepare(INCIDENT, records).messages[1].content)
    assert [r["evidence_id"] for r in projection["evidence"]] == [r.evidence_id for r in records]
    for index, row in enumerate(records):
        single = claim.model_copy(update={"observation_refs": (row.evidence_id,)})
        if index >= 4:
            assert validate_diagnosis(INCIDENT, records, single) == single
        else:
            expected = "Unknown or unavailable citation" if index == 2 else "Unsupported observation"
            with pytest.raises(BoundaryError, match=expected):
                validate_diagnosis(INCIDENT, records, single)
    for extra in (0, 1, 3):
        mixed = claim.model_copy(update={"observation_refs": (*claim.observation_refs, records[extra].evidence_id)})
        with pytest.raises(BoundaryError, match="Unsupported observation"):
            validate_diagnosis(INCIDENT, records, mixed)


@pytest.mark.parametrize("change", [
    {"http_status": 503}, {"observable": "health_failure", "http_status": None},
    {"observable": "latency", "http_status": None},
])
def test_unmatched_symptom_is_not_a_schema_failure(error_workload, change):
    records, _, claim = error_workload
    unsupported = Diagnosis.parse({**claim.model_dump(), **change})
    with pytest.raises(BoundaryError, match="Unsupported observation"):
        validate_diagnosis(INCIDENT, records, unsupported)


def test_isolated_rejection_and_finish_reason_are_distinct(error_workload):
    records, source, claim = error_workload
    mixed = claim.model_copy(update={"observation_refs": (records[4].evidence_id, records[1].evidence_id)})
    usage = Usage(prompt=2000, completion=950, total=2950, reasoning=800)
    for finish, output, expected in (("stop", claim, None), ("stop", mixed, "unsupported_observation"),
                                     ("length", claim, None)):
        reply = Reply(finish=finish, text=output.model_dump_json(), usage=usage)
        result = asyncio.run(investigate(INCIDENT, source, MockProvider(reply)))
        assert result.measurements.usage == usage and result.measurements.provider_attempts == 1
        assert result.rejection == expected and result.request_sha256 == fingerprint(prepare(INCIDENT, records))
        if finish == "length":
            assert result.failure.category == "provider" and result.diagnosis is None
        elif expected:
            assert result.failure.category == "validation" and result.diagnosis is None
        else:
            assert result.diagnosis == claim and result.failure is None


@pytest.mark.parametrize("case", ["bounds", "route", "counter_reset", "stale", "wrong_instance", "duplicate_time"])
def test_invalid_scoped_samples(case):
    args = PLAN[1][2]
    body = metric(args)
    row = body["results"][0]
    if case == "route":
        row["metric"]["handler"] = "/payments"
    elif case == "wrong_instance":
        row["metric"]["instance"] = "another:8000"
    elif case == "counter_reset":
        row["values"][-1][1] = "0"
    elif case == "stale":
        row["values"][0][0] = START.timestamp()-1
    elif case == "duplicate_time":
        row["values"][1][0] = row["values"][0][0]
    else:
        body["start_ns"] -= 1
        async def bad(source, op, params):
            return json.dumps(body).encode() if source == "metrics" else await transport(source, op, params)
        with pytest.raises(BoundaryError):
            collect(bad)
        return
    with pytest.raises(BoundaryError):
        _samples(INCIDENT, body, args)


def test_late_error_series_has_no_baseline():
    args = PLAN[2][2]
    body = metric(args)
    row = body["results"][0]
    row["metric"].update(__name__="http_requests_total", status="5xx")
    row["values"] = [[START.timestamp()+4, "4"], [START.timestamp()+25, "10"]]
    assert _samples(INCIDENT, body, args) == ()


@pytest.mark.parametrize("case", ["foreign_trace", "no_parent", "wrong_status", "outside", "duplicate_log"])
def test_reject_unbound_and_contradictory_observations(case):
    async def bad(source, op, args):
        result = json.loads(await transport(source, op, args))
        if source == "logs" and case == "duplicate_log":
            result["results"][1] = result["results"][0]
        if op == "get_trace_by_id":
            child = result["batches"][1]["scopeSpans"][0]["spans"][0]
            if case == "foreign_trace":
                child["traceId"] = "1"*32
            elif case == "no_parent":
                child["parentSpanId"] = "2"*16
            elif case == "wrong_status":
                child["attributes"][2]["value"]["intValue"] = "500"
            elif case == "outside":
                child["endTimeUnixNano"] = str(_ns(INCIDENT.end)+1000)
        return json.dumps(result).encode()
    with pytest.raises((ValueError, RuntimeError)):
        collect(bad)


def test_fixed_dispatch_and_backend_scope():
    broker = Collector(INCIDENT, ScopedTransport(transport), Ledger())
    for source, op, args in (("health", "check_service_health", {"service":"gateway", "timed":1}),
                             ("traces", "get_trace_by_id", {"trace_id":"a"*32}),
                             ("metrics", "query_shira_metrics", {**PLAN[1][2], "start_ns":1})):
        with pytest.raises(BoundaryError):
            asyncio.run(broker._dispatch(source, op, args))
    assert broker.ledger.attempted == 0
    args = PLAN[4][2]
    query = dict(start=str(args["start_ns"]), end=str(args["end_ns"]), limit="20", direction="forward",
                 query='{project="shira",service="gateway"} |= "GET /orders HTTP/"')
    url = "http://loki:3100/loki/api/v1/query_range?" + urlencode(query)
    assert _target(url, *PLAN[4])[:2] == ("loki", 3100)
    for bad in (url+"&limit=100", url.replace("loki:3100", "localhost:3100"),
                url.replace("query_range", "push"), url.replace("gateway", "orders")):
        with pytest.raises(BoundaryError):
            _target(bad, *PLAN[4])


def test_prompt_and_service_response_rules(error_workload):
    from agent.baseline import worker
    from agent.baseline.contracts import Span

    records, _, claim = error_workload
    request = prepare(INCIDENT, records)
    assert worker.PROMPT_VERSION == "baseline-v2"
    assert sha256(request.messages[0].content.encode()).hexdigest() == worker.PROMPT_SHA256
    assert worker.PROMPT_SHA256 == "d1f049f3cffc2f35d4c085a4ab2d7c88eb19c5f4f3fcf71700be0ffc85184e73"
    assert ("Every observation_refs ID must independently support the same symptom. "
            "For http_error cite only logs or spans with dependency=null whose status equals http_status."
            in request.messages[0].content)
    assert request.schema is Diagnosis and not request.tools
    two = claim.model_copy(update={"observation_refs": (records[4].evidence_id, records[5].evidence_id)})
    assert validate_diagnosis(INCIDENT, records, two) == two
    # A matching child response alone is insufficient for the parent service.
    row = records[5]
    child = row.facts[1]
    assert isinstance(child, Span) and child.dependency == "orders"
    dependency_only = Observation.parse({**row.model_dump(exclude={"content_sha256"}), "facts": (child,)}).seal()
    with pytest.raises(BoundaryError, match="Unsupported observation"):
        validate_diagnosis(INCIDENT, (records[4], dependency_only), two)


@pytest.mark.parametrize("symptom,status", [("http_error", 500), ("latency", None), ("health_failure", None)])
def test_diagnostics_only_return_unsupported_observed_ids(error_workload, symptom, status):
    records, source, claim = error_workload
    refs = tuple(records[i].evidence_id for i in (4, 5, 1, 0))
    output = claim.model_copy(update={"observable": symptom, "http_status": status, "observation_refs": refs})
    reply = Reply(finish="stop", text=output.model_dump_json())
    provider = MockProvider(reply, reply)
    result = asyncio.run(investigate(INCIDENT, source, provider))
    assert result.failure.category == "validation" and result.rejection == "unsupported_observation"
    assert result.measurements.provider_attempts == 1 and result.diagnosis is None
    assert result.diagnostic.model_dump() == {
        "category": "unsupported_observation", "observable": symptom, "http_status": status,
        "unsupported_refs": refs[2:] if symptom == "http_error" else refs,
    }
    text = result.diagnostic.model_dump_json()
    assert CANARY not in text and INCIDENT.incident_id not in text and "provenance" not in text
    assert all(r.provenance not in text and r.content_sha256 not in text for r in records)
    assert "cause_refs" not in text and "reasoning" not in text
    assert SETTINGS.max_retries == 0


def test_unknown_and_empty_citations_never_enter_diagnostics(error_workload):
    records, source, claim = error_workload
    for ref in ("ev_ffffffffffffffff", records[2].evidence_id):
        output = claim.model_copy(update={"observation_refs": (records[1].evidence_id, ref)})
        result = asyncio.run(investigate(INCIDENT, source, MockProvider(Reply(finish="stop", text=output.model_dump_json()))))
        assert result.rejection == "invalid_citation" and result.diagnostic is None and result.diagnosis is None
        if ref == "ev_ffffffffffffffff":
            assert ref not in result.model_dump_json()


def test_diagnostic_failure_keeps_original_rejection(error_workload, monkeypatch):
    from agent.baseline import investigator
    records, source, claim = error_workload
    def fail(*args):
        raise ValueError(CANARY)
    monkeypatch.setattr(investigator, "_observation_diagnostic", fail)
    bad = claim.model_copy(update={"observation_refs": (records[1].evidence_id,)})
    result = asyncio.run(investigate(INCIDENT, source, MockProvider(Reply(finish="stop", text=bad.model_dump_json()))))
    assert result.diagnostic.model_dump() == {"category": "diagnostic_unavailable"}
    assert result.failure.category == "validation" and result.rejection == "unsupported_observation"
    assert result.diagnosis is None and result.measurements.provider_attempts == 1
    assert CANARY not in result.model_dump_json()


@pytest.mark.parametrize("fields", [
    {"unsupported_refs": tuple(f"ev_{i:016x}" for i in range(9))}, {"unsupported_refs": ()},
    {"unsupported_refs": ("ev_0000000000000001",)*2}, {"unsupported_refs": (CANARY,)},
    {"observable": CANARY}, {"http_status": 200}, {"http_status": 600}, {"http_status": "500"},
    {"observable": "latency"}, {"category": CANARY}, {"raw_response": CANARY},
])
def test_diagnostic_contract_rejects_unsafe_fields(fields):
    from agent.baseline.investigator import ObservationDiagnostic
    data = {"observable": "http_error", "http_status": 500, "unsupported_refs": ("ev_0000000000000001",)}
    with pytest.raises(BoundaryError) as exc:
        ObservationDiagnostic.parse({**data, **fields})
    assert CANARY not in str(exc.value)


@pytest.fixture
def synthetic_probe(error_workload, tmp_path, monkeypatch, caplog):
    from evaluation.baseline import smoke
    records, source, _ = error_workload
    pin = smoke.Pin(incident_id=INCIDENT.incident_id, evidence_sha256=source.sha256,
                    request_sha256=fingerprint(prepare(INCIDENT, records)))
    monkeypatch.setattr(smoke, "load", lambda root, pin: (INCIDENT, source, records))
    previous = tmp_path / ("smoke-" + uuid4().hex + ".lock")
    previous.touch()
    initial = previous.stat()
    def run(respond, *, experiment=None):
        count = 0

        async def transport(request):
            nonlocal count
            count += 1
            return respond(request)

        original = httpx.AsyncClient.__init__

        def init(self, **kwargs):
            assert kwargs["follow_redirects"] is False and kwargs["trust_env"] is False
            original(self, **kwargs, transport=httpx.MockTransport(transport))

        monkeypatch.setattr(httpx.AsyncClient, "__init__", init)
        monkeypatch.setenv("GROQ_API_KEY", "synthetic-credential-canary")
        report = smoke.probe(tmp_path, pin, live=True, experiment=experiment)
        assert report["request_sha256"] == pin.request_sha256
        assert report["provider_attempts"] == report["wire_sends"] == count == 1
        assert report["prompt_version"] == "baseline-v2" and SETTINGS.max_retries == 0
        assert report["completion_limit"] == (4096 if experiment else 1024) and report["wire_bytes"] > 0
        output = json.dumps(report, allow_nan=False) + caplog.text
        assert "synthetic-credential-canary" not in output and CANARY not in output
        with pytest.raises(FileExistsError):
            smoke.probe(tmp_path, pin, live=True, experiment=experiment)
        assert count == 1 and initial.st_ino == previous.stat().st_ino and initial.st_mtime_ns == previous.stat().st_mtime_ns
        return report

    return run


@pytest.mark.parametrize("mode", ["valid", "malformed", "length", "unsupported_observation", "unsupported_cause"])
def test_frozen_experiment(synthetic_probe, error_workload, monkeypatch, tmp_path, mode):
    from agent.baseline import investigator as inv
    from agent.budget import estimate
    from evaluation.baseline import smoke

    records, source, claim = error_workload
    request = prepare(INCIDENT, records)
    pin = smoke.Pin(incident_id=INCIDENT.incident_id, evidence_sha256=source.sha256,
                    request_sha256=fingerprint(request))
    monkeypatch.setattr(inv, "EXPERIMENT_PIN", pin)
    marker = tmp_path / ("smoke-" + pin.incident_id + ".lock")
    marker.touch(mode=0o600)
    initial = marker.stat()
    wire = []

    def respond(req):
        wire.append(req.content)
        output = claim
        if mode == "unsupported_observation":
            output = claim.model_copy(update={"observation_refs": (records[1].evidence_id,)})
        if mode == "unsupported_cause":
            output = claim.model_copy(update={"causal_status": "supported", "root_cause": "application_exception",
                "cause_refs": (records[4].evidence_id, records[5].evidence_id), "missing": (), "uncertainty": None})
        text = CANARY if mode == "malformed" else output.model_dump_json()
        return httpx.Response(200, json={"id": "synthetic", "created": 1, "object": "chat.completion",
            "model": SETTINGS.model, "choices": [{"index": 0, "finish_reason": "length" if mode == "length" else "stop",
                "message": {"role": "assistant", "content": text}}],
            "usage": {"prompt_tokens": 2200, "completion_tokens": 1600, "total_tokens": 3800}})

    # Obtain the reference envelope in memory only, with no original marker access.
    from agent.groq import GroqProvider
    original = httpx.AsyncClient.__init__
    with monkeypatch.context() as patch:
        patch.setenv("GROQ_API_KEY", "synthetic-credential-canary")
        patch.setattr(httpx.AsyncClient, "__init__", lambda self, **kw:
                      original(self, **kw, transport=httpx.MockTransport(respond)))
        asyncio.run(GroqProvider(SETTINGS, baseline=True).attempt(request))
    expected = wire[0].replace(b'"max_completion_tokens":1024', b'"max_completion_tokens":4096')
    assert expected != wire[0]
    monkeypatch.setattr(inv, "EXPERIMENT_WIRE_SHA256", sha256(expected).hexdigest())
    report = synthetic_probe(respond, experiment=inv.EXPERIMENT_VERSION)
    assert wire[1] == expected and report["wire_sha256"] == sha256(expected).hexdigest()
    assert report["experiment_sha256"] != pin.request_sha256
    assert report["reservation"] == estimate(request) + 4096
    assert report["settings"]["max_attempts"] == 1 and report["settings"]["max_retries"] == 0
    assert report["passed"] is (mode == "valid")
    assert bool(report["diagnosis"]) is (mode == "valid")
    if mode == "length":
        assert report["diagnostic"]["category"] == "token_limit"
    elif mode == "malformed":
        assert report["failure"] == "validation"
    elif mode != "valid":
        assert report["rejection"] == mode
    assert marker.stat().st_ino == initial.st_ino and marker.stat().st_mtime_ns == initial.st_mtime_ns
    assert (tmp_path / (inv.EXPERIMENT_VERSION + "-" + pin.incident_id + ".lock")).is_file()
    assert SETTINGS.max_tokens == 13024 and SETTINGS.max_completion_tokens == 1024


def test_experiment_rejects_unpinned_input_and_missing_original_marker(error_workload, tmp_path, monkeypatch):
    from agent.baseline import investigator as inv
    from evaluation.baseline import smoke
    records, source, claim = error_workload
    pin = smoke.Pin(incident_id=INCIDENT.incident_id, evidence_sha256=source.sha256,
                    request_sha256=fingerprint(prepare(INCIDENT, records)))
    provider = MockProvider(Reply(finish="stop", text=claim.model_dump_json()))
    result = asyncio.run(investigate(INCIDENT, source, provider, experiment=inv.EXPERIMENT_VERSION))
    assert result.failure.category == "authorization" and result.measurements.provider_attempts == 0
    monkeypatch.setattr(inv, "EXPERIMENT_PIN", pin)
    monkeypatch.setattr(smoke, "load", lambda root, pin: (INCIDENT, source, records))
    with pytest.raises(ValueError):
        smoke.probe(tmp_path, pin, live=True, experiment=inv.EXPERIMENT_VERSION)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("mode,passed", [("rejected", False), ("valid", True), ("abstained", False)])
def test_smoke_single_send_and_previous_marker_preserved(error_workload, synthetic_probe, mode, passed):
    records, _, claim = error_workload

    def respond(request):
        output = claim
        if mode == "rejected":
            output = claim.model_copy(update={"observation_refs": (records[4].evidence_id, records[1].evidence_id)})
        elif mode == "abstained":
            output = Diagnosis.parse({**claim.model_dump(), "outcome": "inconclusive", "observable": None,
                                      "http_status": None, "observation_refs": (), "uncertainty": "insufficient"})
        return httpx.Response(200, json={"id": "synthetic", "created": 1, "object": "chat.completion",
            "model": SETTINGS.model, "choices": [{"index": 0, "finish_reason": "stop",
                "message": {"role": "assistant", "content": output.model_dump_json()}}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 40, "total_tokens": 160}})
    report = synthetic_probe(respond)
    assert report["passed"] is passed
    if mode == "rejected":
        assert report["diagnosis"] is None and report["rejection"] == "unsupported_observation"
        assert report["diagnostic"]["unsupported_refs"] == (records[1].evidence_id,)
    else:
        assert report["diagnostic"] is None and report["rejection"] is None
        assert report["diagnosis"]["outcome"] == ("diagnosed" if passed else "inconclusive")
    assert report["usage"]["total"] == 160 and report["prompt_version"] == "baseline-v2"


def assert_provider_failure(report, expected):
    assert not report["passed"] and not report["timed_out"]
    assert report["failure"] == "provider" and report["rejection"] is None and report["diagnosis"] is None
    assert report["usage"] == Usage().model_dump()
    assert report["diagnostic"] == expected


@pytest.mark.parametrize("status,code,category,retryable", [
    (400, CANARY, "invalid_request", False), (401, CANARY, "authentication", False),
    (403, CANARY, "permission", False), (429, CANARY, "rate_limit", True),
    (429, "quota_exceeded", "quota_exhausted", False), (500, CANARY, "temporary", True),
    (503, CANARY, "temporary", True), (400, "unsupported_value", "unsupported", False),
])
def test_smoke_http_failure(synthetic_probe, status, code, category, retryable):
    def respond(request):
        return httpx.Response(status, json={"error": {"code": code, "message": CANARY}},
                              headers={"retry-after": "3", "authorization": CANARY})

    expected = {"category": category, "stage": "http_error", "http_status": status,
                "retryable": retryable, "retry_after_seconds": 3.0}
    if code != CANARY:
        expected["provider_code"] = code
    assert_provider_failure(synthetic_probe(respond), expected)


@pytest.mark.parametrize("failed", [CANARY, "", '{"outcome":"diagnosed"}'])
def test_structured_generation_failure_preserves_only_safe_code(synthetic_probe, failed):
    def respond(request):
        body = json.loads(request.content)
        assert body["model"] == "openai/gpt-oss-120b"
        assert body["reasoning_effort"] == "medium" and body["include_reasoning"] is False
        assert body["max_completion_tokens"] == 1024 and body["n"] == 1
        assert "reasoning_format" not in body and "tools" not in body
        assert body["response_format"] == {"type": "json_schema", "json_schema": {
            "name": "Diagnosis", "strict": True, "schema": Diagnosis.model_json_schema(),
        }}
        return httpx.Response(400, json={"error": {
            "code": "json_validate_failed", "message": CANARY, "failed_generation": failed,
            "schema_path": CANARY, "debug": {"tokens": [CANARY]},
        }})

    assert_provider_failure(synthetic_probe(respond), {
        "category": "structured_output_failed", "stage": "http_error", "http_status": 400,
        "provider_code": "json_validate_failed", "retryable": False,
    })


@pytest.mark.parametrize("mode,stage", [
    ("bad_json", "response_validation"), ("bad_shape", "response_validation"),
    ("invalid_usage", "response_validation"), ("oversize", "response_guard"),
    ("encoding", "response_guard"), ("sdk", "sdk_normalization"),
    ("finish", "completion_normalization"), ("empty", "completion_normalization"),
    ("transport", "transport"), ("read_error", "response_read"),
])
def test_smoke_failure_stage(synthetic_probe, monkeypatch, mode, stage):
    if mode == "sdk":
        from langchain_groq import ChatGroq
        original = ChatGroq.ainvoke

        async def broken_normalizer(self, *args, **kwargs):
            await original(self, *args, **kwargs)
            raise ValueError(CANARY)

        monkeypatch.setattr(ChatGroq, "ainvoke", broken_normalizer)

    def respond(request):
        if mode == "transport":
            raise httpx.ConnectError(CANARY)
        if mode == "read_error":
            class BrokenStream(httpx.AsyncByteStream):
                async def __aiter__(self):
                    yield b"{"
                    raise httpx.ReadError(CANARY)

            return httpx.Response(200, stream=BrokenStream())
        if mode == "bad_json":
            return httpx.Response(200, content=CANARY.encode())
        if mode == "oversize":
            return httpx.Response(200, content=b"x" * (64 * 1024 + 1))
        if mode == "encoding":
            return httpx.Response(200, headers={"content-encoding": "unsupported"})
        body = {"id": "synthetic", "created": 1, "object": "chat.completion", "model": SETTINGS.model,
                "choices": [{"index": 0, "finish_reason": "length" if mode == "finish" else "stop",
                             "message": {"role": "assistant", "content": "" if mode == "empty" else CANARY}}]}
        if mode == "bad_shape":
            body["choices"] = []
        if mode == "invalid_usage":
            body["usage"] = {"prompt_tokens": CANARY}
        return httpx.Response(200, json=body)

    # The SDK wraps response-hook guard failures as connection errors. Preserve the
    # adapter's existing retry classification while distinguishing the actual stage.
    temporary = stage in ("transport", "response_guard", "response_read")
    expected = {"stage": stage, "category": "temporary" if temporary else "malformed", "retryable": temporary}
    if mode == "finish":
        expected["category"] = "token_limit"
    if mode != "transport":
        expected["http_status"] = 200
    assert_provider_failure(synthetic_probe(respond), expected)


def test_smoke_missing_usage_does_not_cause_provider_failure(synthetic_probe, error_workload):
    _, _, claim = error_workload
    report = synthetic_probe(lambda request: httpx.Response(200, json={
        "id": "synthetic", "created": 1, "object": "chat.completion", "model": SETTINGS.model,
        "choices": [{"index": 0, "finish_reason": "stop",
                     "message": {"role": "assistant", "content": claim.model_dump_json()}}],
    }))
    assert not report["passed"] and report["usage"] == Usage().model_dump()
    assert report["diagnosis"] == claim.model_dump() and report["failure"] is None
    assert report["diagnostic"] is None and report["rejection"] is None


@pytest.fixture
def pilot_run(tmp_path, monkeypatch, error_workload):
    from evaluation.baseline import pilot, runner
    from evaluation.capture.contracts import new_truth

    for name in ("exports", "private"):
        (tmp_path / name).mkdir(mode=0o700)
    healthy, _ = collect()
    captures = {}
    ids = []
    for scenario, view in pilot.SCHEDULE:
        truth = new_truth(scenario)
        key = truth.incident_id
        ids.append(key)
        folder = tmp_path / "private" / key
        folder.mkdir(mode=0o700)
        runner._write_once(folder / "truth.json", truth.model_dump_json().encode())
        runner._write_once(tmp_path / "exports" / (key + ".json"), b"{}")
        incident = INCIDENT.model_copy(update={"incident_id": key})
        records = []
        for row in error_workload[0] if scenario == "http_500" else healthy:
            data = row.model_dump(exclude={"content_sha256"})
            data["incident_id"] = key
            data["evidence_id"] = "ev_" + uuid4().hex[:16]
            if scenario == "latency" and row.source == "traces":
                data["end"] = row.start + timedelta(milliseconds=510)
                for fact in data["facts"]:
                    fact["duration_ms"] = 510.0
            if scenario == "latency" and row is healthy[3]:
                data["facts"][0]["value"] = 510.0
            records.append(Observation.parse(data).seal())
        raw = json.dumps([r.model_dump(mode="json") for r in records]).encode()
        source = MCPInput(raw, sha256(raw).hexdigest())
        captures[key] = (incident, source, from_mcp(incident, source, Ledger()))
    monkeypatch.setattr(pilot, "read_handoff", lambda root, key: captures[key])
    digest, manifest = pilot.freeze(tmp_path, ids)
    calls, delays, reads, responses = [], [], [], []
    original = httpx.AsyncClient.__init__
    read = runner._read

    def track(path, limit):
        if path.name == "truth.json" or path.parent.name == "judgments":
            reads.append(len(calls))
        return read(path, limit)

    async def sleep(seconds):
        delays.append(seconds)

    async def respond(req):
        body = json.loads(req.content)
        calls.append(body)
        assert body["max_completion_tokens"] == 4096 and body["temperature"] == 0.7
        assert body["response_format"]["json_schema"]["strict"]
        assert "truth_sha256" not in str(body) and "scenario" not in str(body) and CANARY not in str(body)
        if responses:
            return responses.pop(0)
        rows = json.loads(body["messages"][-1]["content"])["evidence"]
        if len(rows) < 15:
            output = Diagnosis(outcome="inconclusive", service="gateway", observable=None, http_status=None,
                               causal_status="inconclusive", root_cause=None, observation_refs=(), cause_refs=(),
                               missing=("logs", "traces"), uncertainty="insufficient")
        elif rows[4]["facts"][0]["status"] == 500:
            output = error_workload[2].model_copy(update={"observation_refs": (rows[4]["evidence_id"],)})
        elif rows[5]["facts"][0]["duration_ms"] > 300:
            output = error_workload[2].model_copy(update={"observable": "latency", "http_status": None,
                                                         "observation_refs": (rows[5]["evidence_id"],)})
        else:
            output = Diagnosis(outcome="healthy", service="gateway", observable=None, http_status=None,
                               causal_status="not_applicable", root_cause=None,
                               observation_refs=tuple(rows[j]["evidence_id"] for j in (0, 1, 3, 4)),
                               cause_refs=(), missing=(), uncertainty=None)
        return httpx.Response(200, json={"id": "synthetic", "created": 1, "object": "chat.completion",
            "model": SETTINGS.model, "choices": [{"index": 0, "finish_reason": "stop",
                "message": {"role": "assistant", "content": output.model_dump_json()}}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 40, "total_tokens": 160}})

    def init(self, **kwargs):
        original(self, **kwargs, transport=httpx.MockTransport(respond))

    monkeypatch.setattr(runner, "_read", track)
    monkeypatch.setattr(pilot.asyncio, "sleep", sleep)
    monkeypatch.setattr(httpx.AsyncClient, "__init__", init)
    monkeypatch.setenv("GROQ_API_KEY", "synthetic-credential-canary")
    return digest, manifest, calls, delays, reads, responses


def test_pilot_order_quotas_and_truth_isolation(pilot_run, tmp_path):
    from evaluation.baseline import pilot
    digest, plan, calls, delays, reads, _ = pilot_run
    report = asyncio.run(pilot.execute(tmp_path, digest, free_plan=True))
    assert len(calls) == report.summary.provider_attempts == report.summary.completed == 12
    assert delays == [65] * 11 and reads == [i for i in range(1, 13) for _ in range(2)]
    assert report.summary.symptom.display() == "9/9" and report.summary.abstention.display() == "9/9"
    assert report.summary.causal.denominator == 0 and report.summary.reported_total == 1920
    assert plan.token_limit == report.summary.estimated_input + 12 * 4096
    assert [len(r.execution.citations) for r in report.results] == [15] * 9 + [1, 4, 4]
    assert "synthetic-credential-canary" not in report.model_dump_json()
    with pytest.raises(FileExistsError):
        asyncio.run(pilot.execute(tmp_path, digest, free_plan=True))
    assert len(calls) == 12


@pytest.mark.parametrize("defect", ["authorization", "free_plan", "manifest", "budget", "uncertain", "evidence",
                                   "out_of_order", "stop_policy"])
def test_pilot_rejects_unsafe_preflight(pilot_run, tmp_path, defect):
    from evaluation.baseline import pilot
    digest, plan, calls, _, reads, _ = pilot_run
    if defect == "authorization":
        digest = "0" * 64
    if defect in ("manifest", "budget", "stop_policy"):
        data = plan.model_dump()
        if defect == "budget":
            data["token_limit"] -= 1
        elif defect == "stop_policy":
            data["stop_policy"] = "ignore"
        else:
            data["temperature"] = 0.9
        raw = json.dumps(data).encode()
        (tmp_path / "pilot.json").write_bytes(raw)
        digest = sha256(raw).hexdigest()
    if defect in ("uncertain", "out_of_order"):
        entry = plan.entries[0 if defect == "uncertain" else 2]
        marker = {"manifest_sha256": digest, "case_id": entry.case.case_id, "reservation": entry.reservation}
        pilot.runner._write_once(tmp_path / "markers" / (entry.case.incident_id + ".json"),
                                 json.dumps(marker).encode())
    if defect == "evidence":
        (tmp_path / "exports" / (plan.entries[-1].case.incident_id + ".json")).write_text('{"changed":true}')
    if defect == "uncertain":
        with pytest.raises(FileNotFoundError):
            asyncio.run(pilot.execute(tmp_path, digest, free_plan=True))
        assert not calls and not reads
        return
    with pytest.raises(ValueError):
        asyncio.run(pilot.execute(tmp_path, digest, free_plan=defect != "free_plan"))
    assert not calls and not reads


def test_pilot_rate_limit_pauses_and_resume_never_retries(pilot_run, tmp_path):
    from evaluation.baseline import pilot
    digest, plan, calls, delays, reads, responses = pilot_run
    responses.append(httpx.Response(429, json={"error": {"message": CANARY}}))
    with pytest.raises(ValueError, match="paused"):
        asyncio.run(pilot.execute(tmp_path, digest, free_plan=True))
    assert len(calls) == 1 and reads == [1, 1]
    report = asyncio.run(pilot.execute(tmp_path, digest, free_plan=True))
    assert len(calls) == 12 and len(delays) == 11
    assert report.summary.operational_failures == 1 and report.summary.symptom.display() == "8/9"
    assert report.results[0].execution.diagnostic.category == "rate_limit"
    assert report.summary.reported_total is None and CANARY not in report.model_dump_json()


def test_pilot_keeps_rejected_diagnosis_and_provider_failure(pilot_run, tmp_path):
    from evaluation.baseline import pilot
    digest, plan, calls, delays, reads, responses = pilot_run
    responses.append(httpx.Response(503, json={"error": {"message": CANARY}}))
    responses.append(httpx.Response(200, json={"id": "synthetic", "created": 1, "object": "chat.completion",
        "model": SETTINGS.model, "choices": [{"index": 0, "finish_reason": "stop", "message": {
            "role": "assistant", "content": '{"unexpected":true}'}}]}))
    report = asyncio.run(pilot.execute(tmp_path, digest, free_plan=True))
    assert len(calls) == 12 and report.summary.operational_failures == 2
    assert report.results[0].execution.diagnostic.http_status == 503
    assert report.results[1].execution.failure.category == "validation"
    assert report.summary.symptom.display() == "7/9" and report.summary.reported_total is None
    assert CANARY not in report.model_dump_json()
