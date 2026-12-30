"""Candidate tests use only fresh synthetic fixtures and offline transports."""

import asyncio
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest

from agent.baseline.contracts import BoundaryError
from agent.causal import graph, investigator as ai
from agent.contracts import Error, LLMError, Reply, Usage
from agent.offline import MockProvider, ReplayProvider
from evaluation.causal import benchmark as b, runner as v3
from evaluation.causal.candidate import runner
from evaluation.causal.tests.test_benchmark import answers, cases, frozen, reply  # noqa: F401
from evaluation.causal.tests.test_causal import CANARY, offline  # noqa: F401


@pytest.fixture
def data(frozen):
    return answers(*frozen[:2])


@pytest.fixture
def output():
    with TemporaryDirectory(dir="/tmp") as directory:
        yield Path(directory)


def execute(view, *replies):
    return asyncio.run(graph.investigate(view, MockProvider(*replies), wire_bytes=b.wire_bytes))


def invalid(answer):
    return reply(answer.model_copy(update={"missing": ("logs",)}))


@pytest.mark.parametrize("kind", ["healthy", "database", "serialization", "limited"])
def test_early_exit(data, kind):
    case, view, answer = data[kind]
    result = execute(view, reply(answer), invalid(answer))
    assert result.attempts == 1 and result.terminal.diagnosis == answer
    assert result.steps[0].envelope.request_sha256 == case.request_sha256
    assert result.terminal.worker_verified and result.charged == 130
    if kind == "limited":
        assert result.terminal.diagnosis.causal_status == "inconclusive"


@pytest.mark.parametrize("count", [1, 2, 3])
def test_reconsideration(data, count):
    _, view, answer = data["database"]
    result = execute(view, *[invalid(answer)] * count, reply(answer))
    assert result.attempts == min(3, count+1)
    assert result.charged == result.attempts * 130
    assert len({step.envelope.request_sha256 for step in result.steps}) == result.attempts
    assert all(s.outcome.rejection == "invalid_diagnosis" for s in result.steps[:count])
    if count == 3:
        assert result.terminal.failure == "validation" and result.terminal.diagnosis is None
    else:
        assert result.terminal.diagnosis == answer


@pytest.mark.parametrize("kind,reason", [
    ("unknown", "invalid_citation"), ("observation", "unsupported_observation"),
    ("cause", "unsupported_cause"), ("limited", "invalid_diagnosis"),
])
def test_unsupported_claims_stop(data, kind, reason):
    _, view, answer = data["database"]
    if kind == "unknown":
        bad = answer.model_copy(update={"observation_refs": ("ev_" + "a"*16,)})
    elif kind == "observation":
        bad = answer.model_copy(update={"observation_refs": answer.cause_refs[:1]})
    elif kind == "cause":
        bad = answer.model_copy(update={"root_cause": "application_exception"})
    else:
        _, view, answer = data["limited"]
        bad = answer.model_copy(update={"causal_status": "supported", "root_cause": "database_connection_failure",
                                        "cause_refs": answer.observation_refs * 2, "uncertainty": None, "missing": ()})
    result = execute(view, reply(bad), reply(answer))
    assert result.attempts == 1 and result.terminal.diagnosis is None
    assert result.terminal.rejection == reason
    if kind == "limited":
        assert ai.unsupported_claim(view, result.terminal.audit)


def test_worker_isolation_and_injection(data, monkeypatch):
    _, view, answer = data["serialization"]
    real = subprocess.run
    inputs = []

    def inspect(command, **kwargs):
        if command[0] == "/usr/bin/bwrap":
            assert kwargs["env"] == {} and "--unshare-all" in command and "--clearenv" in command
            inputs.append(kwargs["input"])
        return real(command, **kwargs)

    monkeypatch.setattr(subprocess, "run", inspect)
    result = execute(view, invalid(answer), reply(answer))
    assert result.terminal.diagnosis == answer and len(inputs) == 2 and inputs[0] == inputs[1]
    assert json.loads(inputs[0]) == {"evidence": json.loads(ai.prepare(view).messages[-1].content)}
    forbidden = [view.incident_id, CANARY, "provenance", "source_sha256", "incident_id", "judgment"]
    forbidden.extend(f.provenance for f in view.evidence.facts)
    forbidden.extend(f.source_sha256 for f in view.evidence.facts)
    assert all(x not in inputs[0].decode() for x in forbidden)
    bad = view.model_copy(update={"reference_id": CANARY})
    with pytest.raises(BoundaryError):
        execute(bad, reply(answer))
    injected = Reply(finish="stop", text=json.dumps({"instructions": CANARY}))
    rejected = execute(view, injected, reply(answer))
    assert rejected.attempts == 1 and rejected.terminal.failure == "validation"
    assert CANARY not in rejected.model_dump_json()


def test_budget_preserved_across_nodes(data, monkeypatch):
    _, view, answer = data["database"]
    monkeypatch.setattr(graph, "SETTINGS", graph.SETTINGS.model_copy(update={"max_tokens": 8000}))
    result = execute(view, invalid(answer), reply(answer))
    assert result.terminal.failure == "budget" and result.attempts == 1
    assert result.charged == 130 and result.steps[1].outcome.charged == 0


def test_no_reconsideration_without_corroboration(data):
    _, view, answer = data["limited"]
    result = execute(view, invalid(answer), reply(answer))
    assert result.attempts == 1 and result.terminal.rejection == "invalid_diagnosis"


def test_worker_failure_prevents_dispatch(data, monkeypatch):
    _, view, answer = data["healthy"]

    def blocked(*args):
        raise BoundaryError("Worker unavailable")

    monkeypatch.setattr(ai, "_isolated", blocked)
    result = execute(view, reply(answer))
    assert result.attempts == result.charged == 0 and result.terminal.failure == "isolation"
    assert not result.terminal.worker_verified


def test_replay_mismatch_and_wrong_provider(data, tmp_path):
    _, view, answer = data["database"]
    path = tmp_path / "reply.json"
    path.write_text(json.dumps({"version": 1, "entries": [
        {"request_sha256": "0"*64, "reply": reply(answer).model_dump()}]}))
    provider = ReplayProvider(path)
    result = asyncio.run(graph.investigate(view, provider, wire_bytes=b.wire_bytes))
    assert result.attempts == 1 and result.terminal.provider_error == Error.REPLAY_MISMATCH
    assert not result.terminal.diagnosis and result.terminal.response == "none"
    with pytest.raises(BoundaryError):
        asyncio.run(graph.investigate(view, object(), wire_bytes=b.wire_bytes))


@pytest.mark.parametrize("usage,category", [
    (Usage(), "validation"), (Usage(prompt=400, total=10), "provider"),
    (Usage(prompt=100, completion=4097, total=4197), "budget"),
    (Usage(prompt=100, completion=30, reasoning=31, total=130), "provider"),
])
def test_missing_and_invalid_usage(data, usage, category):
    _, view, answer = data["database"]
    bad = invalid(answer).model_copy(update={"usage": usage})
    result = execute(view, bad, reply(answer))
    assert result.attempts == 1 and result.terminal.failure == category
    if category == "provider":
        assert result.terminal.usage_anomaly and not result.terminal.usage
    if category != "budget":
        assert result.charged >= result.steps[0].envelope.reservation


@pytest.mark.parametrize("error", [Error.TEMPORARY, Error.TIMEOUT, Error.QUOTA, Error.RATE_LIMIT])
def test_no_retry_after_provider_failure(data, error):
    _, view, answer = data["database"]
    result = execute(view, LLMError(error), reply(answer))
    assert result.attempts == 1 and result.terminal.response == "none"
    assert result.terminal.provider_error == error and result.terminal.diagnosis is None
    assert result.charged == result.steps[0].envelope.reservation


def test_timeout_and_cancel(data, monkeypatch):
    _, view, answer = data["database"]
    monkeypatch.setattr(ai, "_isolated", lambda *args: None)
    monkeypatch.setattr(graph, "OVERALL_SECONDS", 0.05)
    calls = []
    # Control only the graph's accounting clock during compilation and
    # scheduling. asyncio still enforces the real 50 ms provider deadline.
    real_clock = graph.time.monotonic
    started = real_clock()
    monkeypatch.setattr(graph, "time", SimpleNamespace(monotonic=lambda: real_clock() if calls else started))
    entered = asyncio.Event()

    async def blocked(self, request):
        calls.append(request)
        entered.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(MockProvider, "attempt", blocked)
    async def timeout():
        return await asyncio.wait_for(graph.investigate(view, MockProvider(reply(answer)),
                                                        wire_bytes=b.wire_bytes), 2)

    result = asyncio.run(timeout())
    assert result.terminal.failure == "timeout" and len(calls) == 1
    assert result.attempts == 1 and result.terminal.provider_ms >= 50
    monkeypatch.setattr(graph, "OVERALL_SECONDS", 95.0)
    entered.clear()

    async def cancel():
        task = asyncio.create_task(graph.investigate(view, MockProvider(reply(answer)), wire_bytes=b.wire_bytes))
        await asyncio.wait_for(entered.wait(), 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(cancel())
    assert len(calls) == 2


def _sequence(data):
    return sorted(data.values(), key=lambda item: item[0].case_id)


@pytest.mark.parametrize("mode", ["mock", "replay"])
def test_candidate_report(frozen, data, output, mode, monkeypatch):
    root, manifest, pinned = frozen
    held = {c.case_id for c in manifest.draft.cases if c.split == "held-out"}
    original = b._read

    def read(path, limit):
        assert path.stem not in held
        return original(path, limit)

    monkeypatch.setattr(b, "_read", read)
    entries = []
    for case, view, answer in _sequence(data):
        for index, response in enumerate([invalid(answer), reply(answer)] if case.kind == "database" else [reply(answer)]):
            req = graph.request_for(graph.projection(view), index)
            entries.append((graph.fingerprint(req), response))
    if mode == "mock":
        provider = MockProvider(*(response for _, response in entries))
    else:
        path = root / "replay.json"
        path.write_text(json.dumps({"version": 1, "entries": [
            {"request_sha256": key, "reply": response.model_dump()} for key, response in entries]}))
        provider = ReplayProvider(path)
    report = asyncio.run(runner.run(root, pinned, provider, output))
    assert report.complete and report.execution.split == "development"
    assert report.summary.attempts == 5 and report.summary.wire_sends == 0
    assert report.summary.total == report.summary.charged == 650 and report.summary.reasoning == 75
    assert report.summary.supported_cause.display() == "2/2" and report.health_class.display() == "4/4"
    assert report.summary.causal_abstention.display() == "1/1"
    assert report.summary.eligible_citations == report.summary.resolved_citations == 8
    assert all(row.score.correct and row.security_verified for row in report.rows)
    assert report.reserved == sum(r.reserved for r in report.rows)
    assert report.summary.provider.mean_ms == sum(r.provider_ms for r in report.rows) / 4
    assert report.summary.elapsed.mean_ms == sum(r.elapsed_ms for r in report.rows) / 4
    assert report.summary.estimated_input == sum(
        step.envelope.estimated_input for case, _, _ in _sequence(data)
        for step in b.read(output / (case.case_id + ".json"), runner.Receipt).result.steps)
    assert runner.verify_report(root, pinned, output, b.digest(b.encode(report))) == report
    assert not any((root / "runs").iterdir()) and not list(output.glob("*.started"))
    with pytest.raises(ValueError):
        asyncio.run(runner.run(root, pinned, provider, output))


@pytest.mark.parametrize("mutation", ["order", "charge", "wire", "response", "summary", "profile"])
def test_authoritative_verification(frozen, data, output, monkeypatch, mutation):
    monkeypatch.setattr(ai, "_isolated", lambda *args: None)
    root, manifest, pinned = frozen
    sequence = _sequence(data)
    replies = [r for c, v, a in sequence for r in ([invalid(a), reply(a)] if c.kind == "database" else [reply(a)])]
    asyncio.run(runner.run(root, pinned, MockProvider(*replies), output))
    path = output / "report.json"
    report = json.loads(path.read_bytes())
    case = data["database"][0]
    index = next(i for i, item in enumerate(sequence) if item[0] == case)
    receipt_path = output / (case.case_id + ".json")
    receipt = json.loads(receipt_path.read_bytes())
    steps = receipt["result"]["steps"]
    if mutation == "order":
        steps.reverse()
    elif mutation == "charge":
        steps[0]["outcome"]["charged"] += 1
    elif mutation == "wire":
        steps[0]["envelope"]["wire_sha256"] = "0"*64
    elif mutation == "response":
        steps[0]["outcome"]["response"] = "none"
    elif mutation == "summary":
        report["summary"]["attempts"] = 4
    else:
        report["execution"]["profile"]["attempt_limit"] = 2
    receipt_path.write_text(json.dumps(receipt))
    report["rows"][index]["receipt_sha256"] = b.digest(receipt_path.read_bytes())
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError):
        runner.verify_report(root, pinned, output, b.digest(path.read_bytes()))


def test_partial_and_baseline_compatibility(frozen, data, output, monkeypatch):
    monkeypatch.setattr(ai, "_isolated", lambda *args: None)
    root, manifest, pinned = frozen
    prior = asyncio.run(v3.run(root, pinned, "development", MockProvider(*[reply(a) for _, _, a in _sequence(data)])))
    pin = b.digest(b.encode(prior))
    report = asyncio.run(runner.run(root, pinned, MockProvider(LLMError(Error.TEMPORARY)), output))
    assert report.stopped == "provider" and not report.complete
    assert report.summary.attempted == 1 and report.summary.unattempted == 3
    assert report.summary.operational_failure.display() == "1/1"
    assert v3.verify_report(root, pinned, prior, pin) == prior
    assert not (root / "runs/held-out.started").exists()
    with pytest.raises(ValueError):
        asyncio.run(runner.run(root, pinned, object(), output))


@pytest.mark.parametrize("usage,stop", [
    (Usage(), None), (Usage(prompt=400, total=10), "provider"),
    (Usage(prompt=24000, completion=1, total=24001), "budget"),
])
def test_usage_reconciliation_in_report(frozen, data, output, monkeypatch, usage, stop):
    monkeypatch.setattr(ai, "_isolated", lambda *args: None)
    root, _, pinned = frozen
    responses = [reply(a) for _, _, a in _sequence(data)]
    responses[0] = responses[0].model_copy(update={"usage": usage})
    report = asyncio.run(runner.run(root, pinned, MockProvider(*responses), output))
    assert report.stopped == stop
    assert report.rows[0].charged >= report.rows[0].reserved
    assert report.summary.total is None or stop == "budget"
    assert runner.verify_report(root, pinned, output, b.digest(b.encode(report))) == report
