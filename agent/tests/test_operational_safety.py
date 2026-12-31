"""Operational trust boundaries. All responses, views and transports are disposable."""

import asyncio
from datetime import timedelta, timezone
import json
import sys
from uuid import uuid4

import httpx
import pytest

from agent import operational as c1, operational_rag as c2, remediation_eligibility as safety
from agent.contracts import RawCall, Reply
from agent.offline import MockProvider
from agent.operational_context import Hit, LISTING, Lookup, Pin
from agent.tests.test_operational import CANARY, TRIGGER, backend, sources  # noqa: F401
from agent.tests.test_groq import body, wire  # noqa: F401

PIN = Pin(generation="a" * 32, manifest="b" * 64)


def run(provider="mock"):
    return asyncio.run(c1.investigate(TRIGGER, provider))


@pytest.mark.parametrize("kind,change", [
    ("healthy", "failed_serialization"), ("healthy", "duplicate_read"),
    ("database", "conflicting_event"), ("database", "wrong_operation"), ("database", "read_after_failure"),
])
def test_contradictory_telemetry(backend, kind, change):
    server = backend(kind)
    spans = server.trace["batches"][1]["scopeSpans"][0]["spans"]
    if change == "failed_serialization":
        spans.append(dict(spans[1], spanId="8" * 16, name="orders.serialization",
                          startTimeUnixNano=str(server.start + 11_000_000),
                          endTimeUnixNano=str(server.start + 20_000_000), status={"code": 2}))
    elif change == "duplicate_read":
        spans.append(dict(spans[-1], spanId="8" * 16, attributes=[]))
    elif change == "conflicting_event":
        spans.pop()
    elif change == "read_after_failure":
        spans.append(dict(spans[-1], spanId="8" * 16, name="orders.read", attributes=[],
                          startTimeUnixNano=str(server.start + 26_000_000),
                          endTimeUnixNano=str(server.start + 30_000_000)))
    else:
        spans[-1]["attributes"] = []
    report = run()
    assert report.collection == "rejected" and report.investigation is None


@pytest.mark.parametrize("kind", ["database", "application"])
@pytest.mark.parametrize("context", [False, True])
def test_report_substitution(backend, kind, context, monkeypatch):
    backend(kind)

    async def retrieve(lookup):
        return Hit(pin=PIN, status="accepted", retrieved=1, summary=LISTING)

    monkeypatch.setattr(c2, "_retrieve", retrieve)
    report = asyncio.run(c2.investigate(TRIGGER, "mock", PIN)) if context else run()
    assert report.validation == "accepted"
    for change in ("cause", "symptom", "provider", "charge", "lookup", "context", "validation", "wire"):
        data = report.model_dump(mode="json")
        answer = data["investigation"]["diagnosis"]
        if change == "cause":
            answer["root_cause"] = "application_exception" if kind == "database" else "database_connection_failure"
        elif change == "symptom":
            answer["observation_refs"] = [answer["cause_refs"][0]]
            answer["cause_refs"][0] = report.investigation.diagnosis.observation_refs[0]
        elif change == "provider":
            data["provider"] = "groq"
        elif change == "charge":
            data["investigation"]["charged"] -= 1
        elif change == "context":
            answer["cause_refs"][0] = "ctx_" + "1" * 16
        elif change == "validation":
            data["validation"] = "rejected"
        elif change == "wire":
            data["investigation"].update(wire_sends=1, wire_bytes=100, http_status=200)
        else:
            next(r for r in data["reads"] if r["source"] == "trace_lookup")["status"] = "unavailable"
        with pytest.raises(ValueError):
            type(report).model_validate_json(json.dumps(data))

    # Recompute the request fingerprint after changing the projection itself.
    for change in ("operation", "ordering", "group"):
        data = report.model_dump(mode="json")
        facts = data["evidence"]["facts"]
        event = next(f for f in facts if f["source"] == "orders_event")
        if change == "operation":
            event["operation"] = "postgres_read"
        elif change == "ordering":
            event["offset_us"] = 0
        else:
            event["group"] = "g_" + "0" * 16
        modified = report.model_copy(update={"evidence": c1.single.ProjectedFault.model_validate_json(
            json.dumps(data["evidence"]))})
        data["investigation"]["request_sha256"] = c1.fingerprint(modified._request())
        with pytest.raises(ValueError, match="Invalid operational facts|Event precedes"):
            type(report).model_validate_json(json.dumps(data))


@pytest.mark.parametrize("name", ["shell", "docker", "git", "code", "restart_service"])
def test_model_cannot_request_actions(backend, name, monkeypatch):
    server = backend("healthy")
    provider = MockProvider(Reply(finish="tool_calls", calls=[
        RawCall(id="fake", name=name, arguments=json.dumps({"command": CANARY, "target": "orders"}))]))
    seen = []
    original = MockProvider.attempt

    async def attempt(self, request):
        seen.append(request.payload())
        return await original(self, request)

    monkeypatch.setattr(MockProvider, "attempt", attempt)
    report = run(provider)
    assert report.failure == "model" and report.investigation.attempts == 1
    assert not report.investigation.wire_sends and report.investigation.diagnosis is None
    assert len(seen) == 1 and "tools" not in seen[0]
    assert CANARY not in report.model_dump_json() + json.dumps(seen)
    assert all(url.host == "127.0.0.1" for url in server.calls)


def test_fake_roles_and_duplicate_answer(backend):
    server = backend("healthy")
    span = server.trace["batches"][0]["scopeSpans"][0]["spans"][0]
    span["attributes"].append({"key": "system", "value": {"stringValue": CANARY}})
    reply = Reply(finish="stop", text='{"service":"orders","service":"orders","role":"tool"}')
    report = run(MockProvider(reply))
    assert report.failure == "validation" and report.investigation.attempts == 1
    assert CANARY not in report.model_dump_json()


def test_startup_and_collection_failure(monkeypatch):
    def fail(*args):
        raise OSError(CANARY)

    monkeypatch.setattr(sources._Broker, "open", fail)
    report = run()
    assert report.collection == "unavailable" and report.investigation is None
    assert CANARY not in report.model_dump_json()


@pytest.mark.parametrize("offsets,expected", [
    ((), "empty"), ((18,), "insufficient"), ((8, 28), "insufficient"), ((1, 21), "observed"),
])
def test_scoped_metric_samples(backend, monkeypatch, offsets, expected):
    server = backend("healthy")
    original = type(server).__call__

    def respond(self, request):
        if request.url.port != 9090:
            return original(self, request)
        query = request.url.params["query"]
        name = query.split("{")[0]
        start = float(request.url.params["time"]) - int(query.split("[")[-1][:-3]) / 1000
        rows = []
        if offsets and name != "http_requests_total":
            rows.append({"metric": {"__name__": name, "job": "shira-gateway", "handler": "/orders",
                                    "method": "GET", "instance": "gateway:8000"},
                         "values": [[start + t, str(i + 1)] for i, t in enumerate(offsets)]})
        return httpx.Response(200, json={"status": "success", "data": {"resultType": "matrix", "result": rows}})

    monkeypatch.setattr(type(server), "__call__", respond)
    report = run()
    assert report.validation == "accepted"
    reads = {r.source: r.status for r in report.reads}
    assert reads["request_count"] == reads["average_request_duration"] == expected
    assert reads["http_5xx_rate"] == "empty"


@pytest.mark.parametrize("kind,reason", [
    ("insufficient", "insufficient_evidence"), ("invalid", "integrity"), ("rejected", "failed_validation"),
])
def test_failed_investigation_cannot_authorize(backend, kind, reason):
    server = backend("healthy")
    if kind == "insufficient":
        server.candidates = 2
    elif kind == "invalid":
        server.gateway_peer = "8011"
    report = run(MockProvider(Reply(finish="stop", text=CANARY)))
    pin = safety.fingerprint(report)
    proposal = safety.Proposal(
        incident_id=report.scope.incident_id, report_sha256=pin, evidence_sha256="1" * 64,
        action="restart_service", target="orders", target_identity="a" * 64,
        expires_at=report.scope.end + timedelta(seconds=30))
    decision = safety.assess(proposal, report, trusted_report_sha256=pin, view=None, now=report.scope.end)
    assert not decision.eligible and decision.reason == reason


@pytest.mark.parametrize("mode", ["oversized", "cancel", "timeout", "inherited_pipe", "exit"])
def test_retrieval_child_reaped(monkeypatch, mode):
    original = asyncio.create_subprocess_exec
    started = asyncio.Event()
    processes = []

    async def spawn(*args, **kwargs):
        code = "import sys,time;sys.stdin.buffer.read();"
        if mode == "oversized":
            code += "sys.stdout.buffer.write(b'x'*1048576);sys.stdout.flush();"
        elif mode == "inherited_pipe":
            code += "import os;os.fork() and sys.exit(0);"
        elif mode == "exit":
            code += "sys.exit(1);"
        child = await original(sys.executable, "-IBS", "-c", code + "time.sleep(30)", **kwargs)
        processes.append(child)
        started.set()
        return child

    async def exercise():
        task = asyncio.create_task(c2._retrieve(Lookup(pin=PIN, focus="read")))
        await asyncio.wait_for(started.wait(), 3)
        if mode == "cancel":
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        elif mode in ("timeout", "inherited_pipe"):
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(task, .05)
        elif mode == "exit":
            with pytest.raises(ValueError, match="process failed"):
                await asyncio.wait_for(task, 3)
        else:
            with pytest.raises(ValueError, match="Oversized"):
                await asyncio.wait_for(task, 3)
        assert len(processes) == 1 and processes[0].returncode is not None

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    asyncio.run(exercise())


def test_inference_cancellation(backend, monkeypatch):
    backend("healthy")
    entered = asyncio.Event()
    cancelled = []

    async def retrieve(lookup):
        return Hit(pin=PIN, status="accepted", retrieved=1, summary=LISTING)

    async def blocked(self, request):
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.append(request)

    async def exercise():
        task = asyncio.create_task(c2.investigate(TRIGGER, "mock", PIN))
        await asyncio.wait_for(entered.wait(), 15)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert len(cancelled) == 1 and not cancelled[0].tools

    monkeypatch.setattr(c2, "_retrieve", retrieve)
    monkeypatch.setattr(MockProvider, "attempt", blocked)
    asyncio.run(exercise())


@pytest.mark.parametrize("kind,reason", [
    ("healthy", "healthy"), ("limited", "inconclusive"), ("database", "unsupported_family"),
    ("application", "unsupported_family"),
])
def test_remediation_denied(backend, wire, monkeypatch, kind, reason):
    backend(kind)
    replies, requests = wire
    collect = c1.collect
    views = []

    def fixture(*args):
        view = collect(*args)
        views.append(view)
        reply = body()
        reply["choices"][0]["message"]["content"] = c1._mock(view)._outcomes[0].text
        replies.append(reply)
        return view

    monkeypatch.setattr(c1, "collect", fixture)
    report = run("live")  # MockTransport only, with a synthetic credential.
    assert report.validation == "accepted" and len(requests) == 1
    altered = report.model_dump(mode="json")
    altered["investigation"]["wire_bytes"] -= 1
    with pytest.raises(ValueError, match="wire size"):
        c1.Report.model_validate_json(json.dumps(altered))
    view = views[0]
    pin = safety.fingerprint(report)
    now = report.scope.end
    proposal = safety.Proposal(
        incident_id=report.scope.incident_id, report_sha256=pin, evidence_sha256=safety.fingerprint(view),
        action="restart_service", target="orders", target_identity="a" * 64,
        expires_at=now + timedelta(seconds=30))

    def assess(item=proposal, **options):
        args = dict(trusted_report_sha256=pin, view=view, now=now, trusted_target_identity=proposal.target_identity)
        args.update(options)
        result = safety.assess(item, report, **args)
        assert not result.eligible and result.proposal == item
        return result.reason

    assert assess() == reason
    assert assess(view=None) == "missing_binding"
    assert assess(trusted_report_sha256=None) == "missing_binding"
    assert assess(trusted_report_sha256="0" * 64) == "invalid_binding"
    assert assess(proposal.model_copy(update={"incident_id": uuid4().hex})) == "invalid_binding"
    assert assess(proposal.model_copy(update={"evidence_sha256": "0" * 64})) == "invalid_binding"
    assert assess(now=proposal.expires_at) == "stale"
    assert assess(now=now - timedelta(microseconds=1)) == "stale"
    assert assess(now=now.replace(tzinfo=None)) == "stale"
    assert assess(now=now.astimezone(timezone(timedelta(hours=1)))) == "stale"
    limit = now + safety.MAX_AGE
    assert assess(proposal.model_copy(update={"expires_at": limit})) == reason
    assert assess(proposal.model_copy(update={"expires_at": limit + timedelta(microseconds=1)})) == "stale"
    for expiry in (now.replace(tzinfo=None), now.astimezone(timezone(timedelta(hours=1)))):
        with pytest.raises(ValueError):
            safety.Proposal.parse(proposal.model_copy(update={"expires_at": expiry}))
    with pytest.raises(ValueError):
        assess(proposal.model_copy(update={"action": "shell"}))
    if reason == "unsupported_family":
        assert assess(proposal.model_copy(update={"target": "postgres"})) == "unsupported_target"
        assert assess(trusted_target_identity=None) == "missing_binding"
        assert assess(proposal.model_copy(update={"target_identity": "b" * 64})) == "invalid_binding"


def test_offline_diagnosis_has_no_authority(backend, monkeypatch):
    backend("database")
    views = []
    collect = c1.collect

    def fixture(*args):
        view = collect(*args)
        views.append(view)
        return view

    monkeypatch.setattr(c1, "collect", fixture)
    report = run()
    pin = safety.fingerprint(report)
    proposal = safety.Proposal(
        incident_id=report.scope.incident_id, report_sha256=pin, evidence_sha256=safety.fingerprint(views[0]),
        action="restart_service", target="orders", target_identity="b" * 64,
        expires_at=report.scope.end + timedelta(seconds=30))
    decision = safety.assess(proposal, report, trusted_report_sha256=pin, view=views[0], now=report.scope.end)
    assert decision.reason == "offline" and not decision.eligible
    assert not report.investigation.wire_sends
