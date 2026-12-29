"""Paired execution uses disposable synthetic captures, a fake clock and mocked HTTP only."""

import asyncio
from datetime import timedelta
import json
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest

from agent.causal import investigator as ai
from agent.tests.test_groq import KEY, wire  # noqa: F401
from evaluation.causal import benchmark as b, runner as v3
from evaluation.causal.candidate import live, paired, runner
from evaluation.causal.tests.test_benchmark import answers, cases, frozen  # noqa: F401
from evaluation.causal.tests.test_candidate_live import Clock, invalid, response
from evaluation.causal.tests.test_causal import CANARY, diagnosis, offline  # noqa: F401


@pytest.fixture
def setup(frozen, wire, monkeypatch):
    root, manifest, pin = frozen
    registry = root / "registry"
    registry.mkdir(mode=0o700)
    monkeypatch.setattr(v3, "REGISTRY", registry)
    clock = Clock()
    monkeypatch.setattr(live.Dispatch, "now", staticmethod(clock.now))
    monkeypatch.setattr(live, "_now", clock.now)
    monkeypatch.setattr(live, "_utc", clock.utc)
    monkeypatch.setattr(ai, "time", SimpleNamespace(monotonic=clock.now))
    monkeypatch.setattr(v3, "datetime", SimpleNamespace(now=lambda tz: clock.utc()))
    for module in (live, paired, v3):
        monkeypatch.setattr(module, "asyncio", SimpleNamespace(sleep=clock.sleep))
    monkeypatch.setattr(ai, "_isolated", lambda *args: None)
    pair = paired.proposal(root, pin)
    common = (root, pin, *paired._pins(pair))
    base, candidate = paired._limits(manifest.draft)
    return SimpleNamespace(root=root, manifest=manifest, registry=registry, pair=pair, common=common,
                           base=base, candidate=candidate, clock=clock, responses=wire[0], calls=wire[1])


def authorize(s, candidate=False, **fields):
    auth = dict(authorization_id=uuid4().hex, manifest_sha256=s.common[1], pair_sha256=s.common[4],
                split="held-out", free_plan_verified=True, zero_cost_verified=True,
                checked_at=s.clock.utc(), expires_at=s.clock.utc() + timedelta(minutes=30),
                available_requests=12, available_tokens=s.base + s.candidate,
                profile_sha256=s.common[3 if candidate else 2], authorized_requests=8 if candidate else 4,
                authorized_tokens=s.candidate if candidate else s.base)
    if candidate:
        auth.update(version="b6-langgraph-held-out-v1", baseline_report_sha256=s.baseline_pins[1],
                    baseline_authorization_sha256=s.baseline_pins[0])
    auth.update(fields)
    record = (paired.Authorization if candidate else v3.Authorization)(**auth)
    path = s.root / (record.authorization_id + ".json")
    b._write_once(path, b.encode(record))
    return path, b.digest(b.encode(record))


def install(s):
    paired.prepare(*s.common)
    s.data = answers(s.root, s.manifest, "held-out")
    s.order = [c.kind for c in s.manifest.draft.cases if c.split == "held-out"]
    s.good = {k: response(item[2]) for k, item in s.data.items()}
    s.abstain = response(ai.Answer.parse(diagnosis(s.data["database"][1].evidence, None).model_dump()))
    s.base_auth = authorize(s)


def run_base(s, changes=None):
    s.responses.extend((changes or {}).get(k, s.good[k]) for k in s.order)
    report = asyncio.run(paired.baseline(*s.common, *s.base_auth))
    s.baseline_pins = (s.base_auth[1], b.digest(b.encode(report)))
    s.candidate_auth = authorize(s, True)
    return report


def run_candidate(s, changes=None):
    for kind in s.order:
        items = (changes or {}).get(kind, [s.good[kind]])
        s.responses.extend(items)
    report = asyncio.run(paired.candidate(*s.common, *s.candidate_auth, *s.baseline_pins))
    s.candidate_pins = (s.candidate_auth[1], b.digest(b.encode(report)))
    return report


def compare(s):
    return paired.compare(*s.common, *s.baseline_pins, *s.candidate_pins)


def test_proposal_and_pin_checks_never_read_views(setup, monkeypatch):
    s = setup
    original = b._read

    def read(path, limit):
        assert path.parent.name not in ("inputs", "judgments", "private")
        return original(path, limit)

    monkeypatch.setattr(b, "_read", read)
    assert paired.proposal(*s.common[:2]) == s.pair
    for i in (2, 3, 4):
        pins = list(s.common)
        pins[i] = "0" * 64
        with pytest.raises(ValueError):
            paired.prepare(*pins)
    with pytest.raises(FileNotFoundError):
        asyncio.run(paired.baseline(*s.common, *authorize(s)))
    assert not s.calls and not list(s.registry.iterdir())
    paired.prepare(*s.common)
    with pytest.raises(ValueError):
        paired.prepare(*s.common)
    assert not s.calls and not list((s.root / "runs").iterdir())


def test_paired_gain_and_receipts(setup, monkeypatch):
    s = setup
    install(s)
    calls = []
    original = live.GroqProvider.attempt

    async def send(self, request):
        calls.append(s.clock.now())
        s.clock.value += 1
        return await original(self, request)

    monkeypatch.setattr(live.GroqProvider, "attempt", send)
    base = run_base(s, {"database": s.abstain})
    report = run_candidate(s, {"serialization": [invalid(s.data["serialization"][2]), s.good["serialization"]]})
    assert base.summary.supported_cause.display() == "1/2"
    assert report.complete and report.summary.supported_cause.display() == "2/2"
    assert report.summary.attempts == report.summary.wire_sends == 5
    assert report.summary.total == report.summary.charged == 135 and report.summary.reasoning == 10
    assert report.summary.provider.mean_ms == 1250
    assert report.summary.elapsed.mean_ms == (5 * 1000 + 65000) / 4
    assert report.reserved == s.base + next(r.score.receipt.binding.reservation for r in report.rows if r.attempts == 2)
    assert len(calls) == len(s.calls) == 9 and all(b - a >= 66 for a, b in zip(calls, calls[1:]))
    assert len(list(s.registry.glob("candidate-*.started"))) == len(list(s.registry.glob("single-call-*.started"))) == 4
    assert all(r.security_verified for r in report.rows)
    for call in s.calls:
        body = json.dumps(call)
        assert all(value not in body for value in (KEY, CANARY, "provenance", "judgments", "held-out"))
        assert all(c.case_id not in body and c.incident_group not in body for c in s.manifest.draft.cases)
    decision = compare(s)
    assert decision["passes"] and decision["causal_gain"] == 1
    assert decision["candidate_medians"] == report.resource_medians()
    assert decision["win"] == 1 and decision["tie"] == 3
    with pytest.raises(ValueError):
        asyncio.run(paired.candidate(*s.common, *s.candidate_auth, *s.baseline_pins))
    with pytest.raises(ValueError):
        asyncio.run(paired.baseline(*s.common, *s.base_auth))
    assert len(s.calls) == 9


@pytest.mark.parametrize("condition,check", [
    ("tie", "causal"), ("ceiling", "causal"), ("overall", "overall"), ("unsupported", "unsupported"),
    ("healthy_fp", "healthy_fp"), ("failure", "failures"), ("tokens", "tokens"), ("latency", "latency"),
])
def test_unchanged_gate(setup, monkeypatch, condition, check):
    s = setup
    install(s)
    run_base(s, {} if condition == "ceiling" else {"database": s.abstain})
    changes = {}
    if condition == "tie":
        changes["database"] = [s.abstain]
    if condition in ("overall", "failure"):
        malformed = response(s.data["healthy"][2])
        malformed["choices"][0]["message"]["content"] = "{}"
        changes["healthy"] = [malformed]
        if condition == "overall":
            changes["limited"] = [invalid(s.data["limited"][2])]
    if condition == "unsupported":
        answer = s.data["serialization"][2].model_copy(update={"root_cause": "database_connection_failure"})
        changes["serialization"] = [response(answer)]
    if condition == "healthy_fp":
        answer = s.data["limited"][2].model_copy(update={"observation_refs": (s.data["healthy"][1].reference_id,)})
        changes["healthy"] = [response(answer)]
    if condition == "tokens":
        changes = {k: [response(item[2], usage={"prompt_tokens": 100, "completion_tokens": 1,
                                                 "total_tokens": 101})] for k, item in s.data.items()}
    if condition == "latency":
        original = live.GroqProvider.attempt

        async def delayed(self, request):
            s.clock.value += 2
            return await original(self, request)

        monkeypatch.setattr(live.GroqProvider, "attempt", delayed)
    run_candidate(s, changes)
    decision = compare(s)
    assert not decision["passes"] and not decision["checks"][check]
    assert decision["ceiling"] == (condition == "ceiling")


@pytest.mark.parametrize("problem", ["missing", "contradiction", "uncertain", "incomplete", "security"])
def test_ineligible_runs(setup, monkeypatch, problem):
    s = setup
    install(s)
    run_base(s)
    kind = s.order[0]
    bad = response(s.data[kind][2])
    if problem == "missing":
        bad.pop("usage")
    elif problem == "contradiction":
        bad["usage"] = {"prompt_tokens": 400, "total_tokens": 10}
    elif problem == "uncertain":
        bad = httpx.ConnectError(CANARY)
    elif problem == "incomplete":
        bad = httpx.Response(429, json={"error": {"message": CANARY}})
    else:
        def denied(*args):
            raise ai.BoundaryError("Unverified isolation")
        monkeypatch.setattr(ai, "_isolated", denied)
    result = run_candidate(s, {kind: [bad]})
    assert result.complete == (problem == "missing")
    if problem == "uncertain":
        assert result.stopped == "uncertain_delivery"
    with pytest.raises(ValueError):
        compare(s)
    with pytest.raises(ValueError):
        asyncio.run(paired.candidate(*s.common, *s.candidate_auth, *s.baseline_pins))


@pytest.mark.parametrize("target", ["profile", "pair", "registry", "auth", "baseline", "report", "attempt", "security"])
def test_tamper_and_substitution(setup, target):
    s = setup
    install(s)
    run_base(s)
    run_candidate(s)
    output = s.root / "runs/candidate/held-out"
    if target == "profile":
        s.common = (*s.common[:3], "0"*64, s.common[4])
    elif target == "pair":
        (s.root / "pair-plan.json").write_bytes(b"{}")
    elif target == "registry":
        paired._pair_path(s.common[1]).write_bytes(b"{}")
    elif target == "auth":
        s.candidate_pins = ("0"*64, s.candidate_pins[1])
    elif target == "baseline":
        s.baseline_pins = (s.baseline_pins[0], "0"*64)
    elif target == "report":
        path = output / "report.json"
        data = json.loads(path.read_bytes())
        data["summary"]["total"] = 0
        path.write_text(json.dumps(data))
        s.candidate_pins = (s.candidate_pins[0], b.digest(path.read_bytes()))
    elif target == "attempt":
        first, second = [live._receipt_path(output, s.data[k][0], 0) for k in s.order[:2]]
        first.write_bytes(second.read_bytes())
    else:
        path = output / (s.data[s.order[0]][0].case_id + ".json")
        data = json.loads(path.read_bytes())
        data["result"]["steps"][0]["outcome"]["worker_verified"] = False
        path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        compare(s)


@pytest.mark.parametrize("field", ["available_requests", "available_tokens", "pair_sha256", "profile_sha256"])
def test_wrong_baseline_authorization(setup, field):
    s = setup
    install(s)
    value = {"available_requests": 11, "available_tokens": s.base, "pair_sha256": "0"*64,
             "profile_sha256": s.common[3]}[field]
    with pytest.raises(ValueError):
        asyncio.run(paired.baseline(*s.common, *authorize(s, **{field: value})))
    assert not s.calls and not list(s.registry.glob("*.started"))


def test_partial_baseline_blocks_candidate(setup):
    s = setup
    install(s)
    base = run_base(s, {s.order[0]: httpx.Response(503, json={})})
    assert not base.complete
    with pytest.raises(ValueError):
        asyncio.run(paired.candidate(*s.common, *s.candidate_auth, *s.baseline_pins))
    assert len(s.calls) == 1 and not list(s.registry.glob("candidate-*.started"))


@pytest.mark.parametrize("issue", ["profile", "pair", "run", "approval", "quota", "expiry"])
def test_candidate_requires_original_approved_pair_and_fresh_quota(setup, issue):
    s = setup
    install(s)
    run_base(s)
    args = list(s.common)
    if issue == "profile":
        args[3] = b.digest(b.encode(runner.profile(s.manifest.draft, live=True)))
    elif issue == "pair":
        (s.root / "pair-plan.json").write_bytes(b"{}")
    elif issue == "run":
        s.baseline_pins = (s.baseline_pins[0], "0"*64)
    elif issue == "approval":
        s.candidate_auth = authorize(s, True, baseline_authorization_sha256="0"*64)
    elif issue == "quota":
        s.candidate_auth = authorize(s, True, available_tokens=s.candidate)
        s.clock.value += 1100
    else:
        s.clock.value += 1800
    with pytest.raises(ValueError):
        asyncio.run(paired.candidate(*args, *s.candidate_auth, *s.baseline_pins))
    assert len(s.calls) == 4 and not list(s.registry.glob("candidate-*.started"))
    assert not (s.root / "runs/candidate/held-out").exists()


def test_missing_baseline_measurement_blocks_candidate(setup):
    s = setup
    install(s)
    bad = response(s.data[s.order[0]][2])
    bad.pop("usage")
    assert run_base(s, {s.order[0]: bad}).complete
    with pytest.raises(ValueError, match="Unverifiable baseline resources"):
        asyncio.run(paired.candidate(*s.common, *s.candidate_auth, *s.baseline_pins))
    assert len(s.calls) == 4 and not list(s.registry.glob("candidate-*.started"))


def test_candidate_cancellation_retains_claim_and_blocks_reentry(setup, monkeypatch):
    s = setup
    install(s)
    run_base(s)
    sent = []

    async def cancelled(self, request):
        sent.append(request)
        raise asyncio.CancelledError

    monkeypatch.setattr(live.GroqProvider, "attempt", cancelled)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(paired.candidate(*s.common, *s.candidate_auth, *s.baseline_pins))
    output = s.root / "runs/candidate/held-out"
    assert len(list(output.glob("*.*.started"))) == 1 and not (output / "report.json").exists()
    with pytest.raises(ValueError):
        asyncio.run(paired.candidate(*s.common, *s.candidate_auth, *s.baseline_pins))
    assert len(sent) == 1


def test_multiple_reconsiderations_count_pacing_in_median(setup):
    s = setup
    install(s)
    run_base(s, {"database": s.abstain})
    changes = {kind: [invalid(item[2]), s.good[kind]] for kind, item in s.data.items() if kind != "limited"}
    report = run_candidate(s, changes)
    assert report.summary.attempts == report.summary.wire_sends == 7
    assert report.summary.total == 7 * 27
    assert report.summary.estimated_input == sum(
        step.envelope.estimated_input for k in s.order for step in b.read(
            s.root / "runs/candidate/held-out" / (s.data[k][0].case_id + ".json"), runner.Receipt).result.steps)
    decision = compare(s)
    assert decision["causal_gain"] == 1 and not decision["passes"]
    assert decision["candidate_medians"] == {"attempts": 2, "tokens": 54, "elapsed_ms": 65000}
    assert not decision["checks"]["latency"] and decision["checks"]["attempts"]
