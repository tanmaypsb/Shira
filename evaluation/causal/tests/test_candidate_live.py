"""Synthetic manifests, fake time and a network-blocked Groq SDK transport."""

import asyncio
from datetime import UTC, datetime, timedelta
import json
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest

from agent.causal import graph, investigator as ai
from agent.tests.test_groq import KEY, body, wire  # noqa: F401
from evaluation.causal import benchmark as b, runner as v3
from evaluation.causal.candidate import live, runner
from evaluation.causal.tests.test_benchmark import answers, cases, frozen  # noqa: F401
from evaluation.causal.tests.test_causal import CANARY, offline  # noqa: F401


class Clock:
    def __init__(self):
        self.value = 1000.0
        self.waits = []
        self.extra = 0

    def now(self):
        return self.value

    def utc(self):
        return datetime(2026, 1, 1, tzinfo=UTC) + timedelta(seconds=self.value)

    async def sleep(self, seconds):
        self.waits.append(seconds)
        self.value += seconds + self.extra


def response(answer, **fields):
    data = body(**fields)
    data["choices"][0]["message"]["content"] = answer.model_dump_json()
    return data


def invalid(answer):
    return response(answer.model_copy(update={"missing": ("logs",)}))


def reconsideration(s, *, reject_twice=False):
    index = next(i for i, case in enumerate(s.cases) if case.kind != "limited")
    s.responses.extend(response(a) for a in s.answers)
    s.responses.insert(index, invalid(s.answers[index]))
    if reject_twice:
        s.responses[index + 1] = invalid(s.answers[index])
    return index


@pytest.fixture
def setup(frozen, monkeypatch, wire):
    root, manifest, pinned = frozen
    registry = root / "registry"
    registry.mkdir(mode=0o700)
    monkeypatch.setattr(v3, "REGISTRY", registry)
    clock = Clock()
    monkeypatch.setattr(live.Dispatch, "now", staticmethod(clock.now))
    monkeypatch.setattr(live, "_now", clock.now)
    monkeypatch.setattr(live, "_utc", clock.utc)
    monkeypatch.setattr(live, "asyncio", SimpleNamespace(sleep=clock.sleep))
    profile = b.digest(b.encode(runner.profile(manifest.draft, live=True)))
    _, cases, views, _, pairs = live._preflight(root, pinned, profile)
    data = answers(root, manifest)
    ordered = [data[c.kind][2] for c in cases]
    tokens = sum(e.reservation for pair in pairs for e in pair)
    auth = live.Authorization(version="b6-langgraph-authorization-v1", authorization_id=uuid4().hex,
                              manifest_sha256=pinned, profile_sha256=profile, split="development",
                              checked_at=clock.utc(), expires_at=clock.utc()+timedelta(minutes=30),
                              free_plan_verified=True, zero_cost_verified=True, available_requests=8,
                              available_tokens=tokens, authorized_requests=8, authorized_tokens=tokens)
    path = root / "auth.json"
    b._write_once(path, b.encode(auth))
    args = (root, pinned, profile, path, b.digest(b.encode(auth)))
    return SimpleNamespace(root=root, args=args, clock=clock, auth=auth, registry=registry,
                           cases=cases, views=views, pairs=pairs, answers=ordered,
                           responses=wire[0], requests=wire[1], output=root / "runs/candidate")


def execute(s):
    return asyncio.run(live.live(*s.args))


def verify(s, pin):
    return live.verify_report(*s.args[:3], s.args[-1], pin)


def test_real_sdk_pacing_and_claims(setup, monkeypatch):
    s = setup
    baseline = s.registry / ("single-call-" + s.cases[0].incident_group + ".started")
    b._write_once(baseline, b"existing baseline")
    s.responses.extend(response(a) for a in s.answers)
    index = next(i for i, c in enumerate(s.cases) if c.kind == "serialization")
    s.responses.insert(index, invalid(s.answers[index]))
    sent = []
    original = live.GroqProvider.attempt

    async def attempt(self, request):
        assert self.settings == graph.LIVE_SETTINGS and self.baseline
        assert len(list(s.output.glob("*.*.started"))) == len(sent) + 1
        assert len(list(s.output.glob("*.*.json"))) == len(sent)
        sent.append(s.clock.now())
        s.clock.value += 2
        return await original(self, request)

    monkeypatch.setattr(live.GroqProvider, "attempt", attempt)
    report = execute(s)
    assert report.complete and report.summary.attempts == report.summary.wire_sends == 5
    assert report.summary.total == report.summary.charged == 135 and report.summary.reasoning == 10
    assert report.rows[index].elapsed_ms == 69000 and report.rows[index].provider_ms == 4000
    assert report.summary.elapsed.mean_ms == 18750 and report.summary.elapsed.median_ms == 2000
    assert report.summary.provider.mean_ms == 2500
    assert report.resource_medians() == {"tokens": 27, "elapsed_ms": 2000, "attempts": 1}
    assert report.rows[index].total_tokens == 54
    assert s.clock.waits == [65] * 5 and all(b - a == 67 for a, b in zip(sent, sent[1:]))
    assert all(r.score.correct and r.security_verified for r in report.rows)
    assert report.reserved == sum(pair[0].reservation for pair in s.pairs) + s.pairs[index][1].reservation
    assert len(s.requests) == 5 and s.requests[index]["messages"][1] == s.requests[index+1]["messages"][1]
    assert s.requests[index]["messages"][0] != s.requests[index+1]["messages"][0]
    for request in s.requests:
        assert request["max_completion_tokens"] == 4096 and request["reasoning_effort"] == "medium"
        assert request["response_format"]["json_schema"]["strict"] and request["include_reasoning"] is False
        payload = json.dumps(request)
        assert all(x not in payload for x in (KEY, CANARY, "provenance", "source_sha256", "judgment", "held-out"))
        assert all(c.case_id not in payload and c.incident_group not in payload for c in s.cases)
    assert baseline.read_bytes() == b"existing baseline"
    assert len(list(s.registry.glob("candidate-*.started"))) == 4
    assert not (s.root / "runs/development.started").exists()
    assert verify(s, b.digest(b.encode(report))) == report
    with pytest.raises(ValueError):
        execute(s)
    assert len(s.requests) == 5


@pytest.mark.parametrize("field", ["profile", "manifest", "authorization", "expired", "short", "tokens",
                                   "consumed", "duplicate", "no_key"])
def test_preflight_rejects_before_claim(setup, monkeypatch, field):
    s = setup
    args = list(s.args)
    if field in ("profile", "manifest", "authorization"):
        args[{"profile": 2, "manifest": 1, "authorization": 4}[field]] = "0"*64
    elif field in ("expired", "short"):
        s.clock.value += 1801 if field == "expired" else 1200
    elif field == "tokens":
        raw = b.encode(s.auth.model_copy(update={"authorized_tokens": s.auth.authorized_tokens - 1}))
        args[3].write_bytes(raw)
        args[4] = b.digest(raw)
    elif field == "consumed":
        b._write_once(s.registry / (s.auth.authorization_id + ".authorization"), b.encode(s.auth))
    elif field == "duplicate":
        b._write_once(s.registry / ("candidate-" + s.cases[0].incident_group + ".started"), b"claimed")
    else:
        monkeypatch.delenv("GROQ_API_KEY")
    with pytest.raises((ValueError, ai.LLMError)):
        asyncio.run(live.live(*args))
    assert not s.requests and not s.output.exists()


@pytest.mark.parametrize("fault,stop", [
    ("network", "uncertain_delivery"), ("rate", "quota"), ("auth", "provider"),
    ("contradiction", "provider"), ("missing", None), ("malformed", "provider"),
    ("overrun", "budget"), ("decode", None),
])
def test_failure_receipts(setup, fault, stop):
    s = setup
    answer = s.answers[0]
    bad = invalid(answer)
    if fault == "network":
        bad = httpx.ConnectError(CANARY)
    elif fault in ("rate", "auth"):
        bad = httpx.Response(429 if fault == "rate" else 401, json={"error": {"message": CANARY}})
    elif fault == "contradiction":
        bad["usage"] = {"prompt_tokens": 400, "total_tokens": 10}
    elif fault == "missing":
        bad.pop("usage")
    elif fault == "malformed":
        bad["usage"] = {"prompt_tokens": True}
    elif fault == "overrun":
        bad["usage"] = {"prompt_tokens": 17000, "completion_tokens": 1, "total_tokens": 17001}
    else:
        bad["choices"][0]["message"]["content"] = "{}"
    s.responses.extend([bad, *(response(a) for a in s.answers[1:])])
    report = execute(s)
    assert report.stopped == stop
    assert len(s.requests) == (1 if stop else 4) and report.rows[0].attempts == 1
    assert report.summary.completed == (0 if stop else 3)
    if fault in ("network", "missing", "contradiction", "malformed"):
        assert report.rows[0].charged == s.pairs[0][0].reservation and report.summary.total is None
        with pytest.raises(ValueError):
            report.resource_medians()
    assert all(CANARY not in f.read_text() and KEY not in f.read_text() for f in s.output.iterdir())
    assert verify(s, b.digest(b.encode(report))) == report


def test_deadline_during_reconsideration(setup):
    s = setup
    index = reconsideration(s)
    s.clock.extra = 71
    report = execute(s)
    assert report.stopped == "timeout" and len(s.requests) == index + 1
    assert report.summary.attempts == index + 1 and report.rows[index].elapsed_ms == 136000
    assert len(list(s.output.glob("*.*.started"))) == index + 1


def test_deadline_budget_for_two_calls(setup, monkeypatch):
    s = setup
    index = reconsideration(s, reject_twice=True)
    original = live.GroqProvider.attempt
    deadlines = []
    timeout = asyncio.timeout

    def capture(seconds):
        deadlines.append(seconds)
        return timeout(seconds)

    async def attempt(self, request):
        s.clock.value += 29
        return await original(self, request)

    monkeypatch.setattr(live.GroqProvider, "attempt", attempt)
    monkeypatch.setattr(graph, "asyncio", SimpleNamespace(timeout=capture))
    monkeypatch.setattr(ai, "_isolated", lambda *args: setattr(s.clock, "value", s.clock.value + 5))
    report = execute(s)
    assert report.rows[index].elapsed_ms == 133000 and report.rows[index].attempts == 2
    assert report.rows[index].score.outcome.rejection == "invalid_diagnosis"
    assert len(s.requests) == 5 and deadlines == [30] * 5


def test_remaining_deadline_caps_second_provider(setup, monkeypatch):
    s = setup
    index = reconsideration(s)
    original = live.GroqProvider.attempt
    deadlines = []
    timeout = asyncio.timeout

    def capture(seconds):
        deadlines.append(seconds)
        return timeout(seconds)

    async def attempt(self, request):
        s.clock.value += 29
        return await original(self, request)

    monkeypatch.setattr(live.GroqProvider, "attempt", attempt)
    monkeypatch.setattr(graph, "asyncio", SimpleNamespace(timeout=capture))
    monkeypatch.setattr(ai, "_isolated", lambda *args: setattr(s.clock, "value", s.clock.value + 5))
    s.clock.extra = 4
    report = execute(s)
    assert deadlines[index:index+2] == [30, 27]
    assert report.stopped == "timeout" and report.rows[index].elapsed_ms == 137000
    assert report.summary.attempts == index+2 and not report.rows[index].score.correct


def test_maximum_reachable_requests_and_held_out_denial(setup, monkeypatch):
    s = setup
    monkeypatch.setattr(ai, "_isolated", lambda *args: None)
    held = {c.case_id for c in b.load(s.root, s.args[1]).draft.cases if c.split == "held-out"}
    read = b._read

    def guarded(path, limit):
        assert path.stem not in held
        return read(path, limit)

    monkeypatch.setattr(b, "_read", guarded)
    for case, answer in zip(s.cases, s.answers):
        s.responses.append(invalid(answer))
        if case.kind != "limited":
            s.responses.append(response(answer))
    report = execute(s)
    assert report.complete and report.summary.completed == 3
    assert report.summary.attempts == report.summary.wire_sends == 7
    assert report.summary.causal_abstention.display() == "0/1"
    assert report.summary.operational_failure.display() == "1/4"
    assert report.summary.citations.display() == "4/4" and report.summary.semantic_support.display() == "3/4"
    assert report.summary.elapsed.median_ms == 65000
    assert report.resource_medians() == {"tokens": 54, "elapsed_ms": 65000, "attempts": 2}
    assert report.summary.total == 7 * 27
    assert report.reserved == s.auth.authorized_tokens - next(
        pair[1].reservation for c, pair in zip(s.cases, s.pairs) if c.kind == "limited")
    assert len(s.requests) == 7 and s.clock.waits == [65] * 6


def test_worker_rejection_and_pre_dispatch_timeout(setup, monkeypatch):
    s = setup

    def denied(*args):
        raise ai.BoundaryError("Worker isolation unavailable")

    monkeypatch.setattr(ai, "_isolated", denied)
    report = execute(s)
    assert report.stopped == "isolation" and report.summary.attempts == 0
    assert not s.requests and not list(s.output.glob("*.*.started"))
    assert report.reserved == report.summary.charged == 0
    assert verify(s, b.digest(b.encode(report))) == report


def test_cancellation_consumes_claim(setup, monkeypatch):
    s = setup
    calls = []

    async def cancel(self, request):
        calls.append(request)
        raise asyncio.CancelledError

    monkeypatch.setattr(live.GroqProvider, "attempt", cancel)
    with pytest.raises(asyncio.CancelledError):
        execute(s)
    assert len(calls) == 1 and len(list(s.output.glob("*.*.started"))) == 1
    assert not list(s.output.glob("*.json"))
    with pytest.raises(ValueError):
        execute(s)
    assert len(calls) == 1


@pytest.mark.parametrize("mutation", ["receipt", "marker", "missing", "timing", "extra", "charge", "order", "tail"])
def test_journal_integrity(setup, monkeypatch, mutation):
    s = setup
    monkeypatch.setattr(ai, "_isolated", lambda *args: None)
    index = reconsideration(s)
    report = execute(s)
    pin = b.digest(b.encode(report))
    first = live._receipt_path(s.output, s.cases[index], 0)
    second = live._receipt_path(s.output, s.cases[index], 1)
    marker = live._claim_path(s.output, s.cases[index], 1)
    if mutation == "receipt":
        first.write_bytes(second.read_bytes())
    elif mutation == "marker":
        marker.write_bytes(live._claim_path(s.output, s.cases[index], 0).read_bytes())
    elif mutation == "missing":
        first.unlink()
    elif mutation == "extra":
        b._write_once(s.output / "unknown.json", b"{}")
    elif mutation == "order":
        first.write_bytes(live._receipt_path(s.output, s.cases[index + 1], 0).read_bytes())
    elif mutation == "tail":
        tail = live._receipt_path(s.output, s.cases[-1], 0)
        content = json.loads(tail.read_bytes())
        content["finished"] -= 0.001
        tail.write_text(json.dumps(content))
    else:
        content = json.loads(first.read_bytes())
        if mutation == "timing":
            content["finished"] += 1
        else:
            content["step"]["outcome"]["charged"] += 1
        first.write_text(json.dumps(content))
    with pytest.raises((ValueError, FileNotFoundError)):
        verify(s, pin)
