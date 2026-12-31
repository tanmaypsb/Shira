"""C2 exercises real isolated workers with disposable operational and retrieval inputs."""

import asyncio
import json
import subprocess
from unittest.mock import Mock

import pytest

from agent import operational as c1, operational_context as context, operational_rag as c2
from agent.contracts import Error, LLMError, Reply, Usage
from agent.offline import MockProvider, ReplayProvider, fingerprint
from agent.tests.test_operational import CANARY, TRIGGER, backend, sources  # noqa: F401

PIN = context.Pin(generation="a" * 32, manifest="b" * 64)


def run(provider="mock"):
    return asyncio.run(c2.investigate(TRIGGER, provider, PIN))


@pytest.fixture
def retrieval(monkeypatch):
    calls = []

    async def retrieve(lookup):
        calls.append(lookup)
        return context.Hit(pin=PIN, status="accepted", retrieved=5, summary=context.LISTING)

    monkeypatch.setattr(c2, "_retrieve", retrieve)
    return calls


@pytest.mark.parametrize("kind,focus,cause", [
    ("healthy", "read", None), ("database", "checkout", "database_connection_failure"),
    ("application", "serialization", "application_exception"), ("limited", "response", None),
])
def test_investigate(backend, retrieval, monkeypatch, kind, focus, cause):
    server = backend(kind)
    original = subprocess.run
    inputs = []

    def capture(command, *args, **kwargs):
        if "agent.operational_context" in command[-1]:
            inputs.append(kwargs["input"].decode())
            assert kwargs["env"] == {} and "--unshare-all" in command
        return original(command, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", capture)
    report = run()
    assert report.version == "c2-operational-v1" and report.validation == "accepted"
    assert c2.Report.model_validate_json(report.model_dump_json()) == report
    assert retrieval == [context.Lookup(pin=PIN, focus=focus)]
    assert report.retrieval.accepted == 1 and report.retrieval.estimated_overhead <= 512
    assert report.investigation.diagnosis.root_cause == cause
    if kind == "limited":
        assert report.investigation.diagnosis.causal_status == "inconclusive"
    outcome = report.investigation
    assert outcome.worker_verified and outcome.attempts == 1 and outcome.wire_sends == 0
    assert outcome.charged == outcome.estimated_input + 4096
    request = report._request()
    assert not request.tools and fingerprint(request) == outcome.request_sha256
    assert len(inputs) == 1 and json.loads(inputs[0]) == json.loads(request.messages[-1].content)
    for secret in (CANARY, server.trace_id, PIN.generation, PIN.manifest, report.scope.incident_id,
                   context.LISTING.chunk_id, context.LISTING.content_sha256, "apps/orders", "private-value"):
        assert secret not in inputs[0] and secret not in json.dumps(request.payload())
    assert context.LISTING.chunk_id not in report.model_dump_json()


@pytest.mark.parametrize("status", ["empty", "model_unavailable", "unavailable", "timeout", "no_summary"])
def test_evidence_only(backend, monkeypatch, status):
    if status == "timeout":
        # Exercise the retrieval deadline independently of MCP startup and the
        # observation window. Other cases still use the real collection path.
        def ready(collection, deadline):
            collection.search_count = 1
            collection.reads.update(trace_search="observed", trace_lookup="observed")
            return c1.single.View(
                incident_id=collection.scope.incident_id, reference_id=sources.new_id(),
                evidence=c1.single.Reference(gateway_status=200, orders_status=200,
                                             operation="postgres_read", result="read_ok", http_status=None))

        monkeypatch.setattr(c1, "collect", ready)
    else:
        backend("healthy")

    cancelled = []
    async def retrieve(lookup):
        if status == "timeout":
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.append(lookup)
                raise
        return context.Hit(pin=PIN, status=status, retrieved=int(status == "no_summary"))

    monkeypatch.setattr(c2, "_retrieve", retrieve)
    if status == "timeout":
        monkeypatch.setattr(c2, "RETRIEVAL_SECONDS", .01)
        report = asyncio.run(asyncio.wait_for(c2.investigate(TRIGGER, "mock", PIN), 3))
        assert cancelled == [context.Lookup(pin=PIN, focus="read")]
    else:
        report = run()
    assert report.retrieval.status == status and report.retrieval.evidence_only_fallback
    assert report.validation == "accepted" and report.investigation.attempts == 1
    assert report._request().messages[0].content == c1.single.PROMPT
    assert report.investigation.request_sha256 == fingerprint(report._request())


@pytest.mark.parametrize("status", ["invalid_generation", "invalid_metadata", "stale_revision",
                                    "unapproved_source", "unsafe_content", "budget"])
def test_reject(backend, monkeypatch, status):
    backend("healthy")

    async def retrieve(lookup):
        return context.Hit(pin=PIN, status=status, retrieved=0)

    monkeypatch.setattr(c2, "_retrieve", retrieve)
    report = run()
    assert report.retrieval.status == status and not report.retrieval.evidence_only_fallback
    assert report.investigation is None and report.validation == "not_run"


@pytest.mark.parametrize("field,value", [
    ("pin", context.Pin(generation="c" * 32, manifest=PIN.manifest)),
    ("summary", context.LISTING.model_copy(update={"summary": "checks_health"})),
    ("summary", context.LISTING.model_copy(update={"summary": CANARY})),
    ("retrieved", 6),
])
def test_corrupt_exchange(backend, monkeypatch, field, value):
    backend("healthy")

    async def retrieve(lookup):
        return context.Hit(pin=PIN, status="accepted", retrieved=1,
                           summary=context.LISTING).model_copy(update={field: value})

    monkeypatch.setattr(c2, "_retrieve", retrieve)
    report = run()
    assert report.retrieval.status == "invalid_metadata" and report.investigation is None
    assert CANARY not in report.model_dump_json()


def test_context_budget(backend, retrieval, monkeypatch):
    backend("healthy")
    monkeypatch.setattr(context, "MAX_OVERHEAD", 1)
    report = run()
    assert report.failure == report.retrieval.status == "budget" and report.investigation is None


def test_c1_and_missing_evidence(backend, retrieval):
    server = backend("healthy")
    report = asyncio.run(c1.investigate(TRIGGER, "mock"))
    assert report.version == "c1-operational-v1" and not retrieval and report.validation == "accepted"
    server.trace["batches"][1]["scopeSpans"][0]["spans"].pop()
    report = run()
    assert report.failure == "insufficient_evidence" and report.retrieval.status == "not_run"
    assert not retrieval and report.investigation is None


@pytest.mark.parametrize("citation", ["ctx_0123456789abcdef", "ctx_ffffffffffffffff", "ev_ffffffffffffffff"])
def test_citations(backend, retrieval, monkeypatch, citation):
    backend("healthy")
    monkeypatch.setattr(c2, "token_hex", lambda n: "0123456789abcdef")
    answer = run().investigation.diagnosis.model_dump()
    answer["observation_refs"] = [citation]
    report = run(MockProvider(Reply(finish="stop", text=json.dumps(answer))))
    assert report.failure == "validation" and report.investigation.diagnosis is None


def test_context_cannot_supply_proof(backend, retrieval):
    backend("limited")
    answer = run().investigation.diagnosis.model_dump()
    answer.update(causal_status="supported", root_cause="database_connection_failure", missing=[],
                  uncertainty=None, cause_refs=["ev_ffffffffffffffff", "ev_fffffffffffffffe"])
    report = run(MockProvider(Reply(finish="stop", text=json.dumps(answer))))
    assert report.failure == "validation" and not report.investigation.diagnosis


def test_exact_replay(backend, retrieval, monkeypatch, tmp_path):
    backend("healthy")
    monkeypatch.setattr(sources, "new_id", lambda: "ev_" + "d" * 16)
    monkeypatch.setattr(c2, "token_hex", lambda n: "e" * 16)
    first = run()
    reply = Reply(finish="stop", text=first.investigation.diagnosis.model_dump_json(),
                  usage=Usage(prompt=200, completion=100, reasoning=70, total=300))
    path = tmp_path / "replay.json"
    path.write_text(json.dumps({"version": 1, "entries": [
        {"request_sha256": first.investigation.request_sha256, "reply": reply.model_dump()}]}))
    result = run(ReplayProvider(path))
    assert result.validation == "accepted" and result.investigation.charged == 300
    monkeypatch.setattr(c2, "token_hex", lambda n: "f" * 16)
    mismatch = run(ReplayProvider(path))
    assert mismatch.investigation.provider_error == Error.REPLAY_MISMATCH
    assert mismatch.investigation.attempts == 1


@pytest.mark.parametrize("error", [Error.TEMPORARY, Error.TIMEOUT])
def test_no_retry(backend, retrieval, error):
    backend("healthy")
    provider = MockProvider(LLMError(error), Reply(finish="stop", text=CANARY))
    report = run(provider)
    assert report.investigation.attempts == 1 and len(provider._outcomes) == 1
    assert report.investigation.provider_error == error and report.investigation.wire_sends == 0


def test_no_live():
    with pytest.raises(ValueError):
        run("live")


def test_usage_anomaly_and_malformed(backend, retrieval, monkeypatch):
    backend("healthy")
    # Keep the reference citation fixed across both fresh synthetic scopes.
    monkeypatch.setattr(sources, "new_id", lambda: "ev_" + "d" * 16)
    reply = run().investigation.diagnosis
    provider = MockProvider(Reply(finish="stop", text=reply.model_dump_json(),
                                  usage=Usage(prompt=400, total=10)))
    outcome = run(provider).investigation
    assert outcome.usage_anomaly and not outcome.diagnosis and outcome.failure == "provider"
    assert outcome.charged == outcome.estimated_input + 4096
    outcome = run(MockProvider(Reply(finish="stop", text=CANARY))).investigation
    assert outcome.failure == "validation" and outcome.response == "model" and outcome.attempts == 1
    assert CANARY not in outcome.model_dump_json()


def test_worker_mismatch_stops_before_attempt(backend, retrieval, monkeypatch):
    backend("healthy")
    monkeypatch.setattr(c2, "isolated", Mock(side_effect=ValueError("worker mismatch")))
    outcome = run().investigation
    assert outcome.failure == "isolation" and not outcome.worker_verified
    assert outcome.attempts == outcome.charged == 0


def test_unapproved_worker_input():
    with pytest.raises(ValueError):
        context.Context(id="ctx_" + "a" * 16, summary=CANARY)
    with pytest.raises(ValueError):
        context.Context(id="ctx_" + "a" * 16, summary="reads_database", private=CANARY)
    with pytest.raises(ValueError):
        context.Lookup(pin=PIN, focus=CANARY)


@pytest.mark.parametrize("payload", [
    b"{}", b"x" * 4097, b'{"unexpected":"private"}',
    context.Hit(pin=PIN, status="empty", retrieved=0).model_dump_json().replace(
        '"status":"empty"', '"status":"unsafe_content","status":"empty"').encode(),
])
def test_bounded_process_exchange(monkeypatch, payload):
    process = Mock(returncode=None, pid=12345)
    kill_group = Mock()
    monkeypatch.setattr(c2.os, "killpg", kill_group)
    async def wait():
        process.returncode = 0
        return 0

    async def start(*args, **kwargs):
        process.stdout = asyncio.StreamReader()
        process.stdout.feed_data(payload)
        process.stdout.feed_eof()
        assert args[-3:] == ("-B", "-m", "rag.operational")
        assert kwargs["start_new_session"]
        assert "GROQ_API_KEY" not in kwargs["env"] and kwargs["env"]["HF_HUB_OFFLINE"] == "1"
        return process

    process.wait = wait
    monkeypatch.setattr(asyncio, "create_subprocess_exec", start)
    monkeypatch.setenv("GROQ_API_KEY", CANARY)
    lookup = context.Lookup(pin=PIN, focus="read")
    with pytest.raises(ValueError):
        asyncio.run(c2._retrieve(lookup))
    assert process.returncode == 0
    assert kill_group.called == (len(payload) > 4096)
    if kill_group.called:
        kill_group.assert_called_once_with(process.pid, c2.signal.SIGKILL)
    assert process.stdin.write.call_args.args == (lookup.model_dump_json().encode(),)


def test_report_rejects_contradictory_counts_and_charges(backend, retrieval):
    backend("healthy")
    report = run()
    for field in ("estimated_input", "charged"):
        data = report.model_dump()
        data["investigation"][field] -= 1
        with pytest.raises(ValueError, match="accounting"):
            c2.Report.model_validate(data)
    for status, count in (("empty", 1), ("no_summary", 0), ("timeout", 2), ("not_run", 1)):
        with pytest.raises(ValueError, match="retrieval count"):
            context.RetrievalResult(status=status, retrieved=count)


def test_late_context_reverts_to_c1(backend, retrieval, monkeypatch):
    backend("healthy")
    started = c1.monotonic()
    monkeypatch.setattr(c1, "monotonic", iter((started, started + 1, started + 1, started + 65)).__next__)
    monkeypatch.setattr(c2, "monotonic", iter((started + 1, started + 62, started + 62)).__next__)
    report = run()
    assert report.retrieval.status == "timeout" and report.retrieval.evidence_only_fallback
    assert not report.retrieval.context and report.investigation.attempts == 1
    assert report._request().messages[0].content == c1.single.PROMPT
