"""Synthetic private captures and offline provider replies. No historical artifacts or live services."""

import asyncio
from datetime import UTC, datetime, timedelta
import json
import httpx
from uuid import uuid4

import pytest
from pydantic import ValidationError

from agent.baseline.contracts import BoundaryError, Incident
from agent.causal import investigator as ai
from agent.causal.contracts import Bundle, Reference
from agent.causal.investigator import Answer, View, check, investigate, prepare
from agent.contracts import Error, LLMError, Reply, Usage
from agent.groq import GroqProvider
from agent.llm import LLM
from agent.offline import MockProvider, ReplayProvider
from agent.tests.test_groq import body, wire  # noqa: F401
from evaluation.capture.contracts import Manifest
from evaluation.capture.run import Store
from evaluation.causal import benchmark as b, runner
from evaluation.causal.evidence import normalize
from evaluation.causal.runtime import Ownership, _REVERSAL
from evaluation.causal.scoring import Truth
from evaluation.causal.tests import test_causal as fixtures
from evaluation.causal.tests.test_causal import offline  # noqa: F401


def capture(root, scenario):
    incident = uuid4().hex
    private = root / "capture" / "private" / incident
    private.mkdir(mode=0o700, parents=True)
    exports = root / "capture" / "exports"
    exports.mkdir(mode=0o700, exist_ok=True)
    store = Store(private, exports / (incident + ".json"))
    healthy = scenario == "healthy"
    kind = "database" if healthy else scenario

    def measured(fault):
        trace, logs = fixtures.fixture(kind) if fault else (fixtures.reference(), b"")
        trace_id = uuid4().hex
        raw = json.dumps(trace).replace(fixtures.TRACE, trace_id).encode()
        status = 500 if fault else 200
        sample = fixtures.SAMPLE.model_copy(update={"status": status, "trace_id": trace_id})
        scope = Incident(incident_id=incident, start=sample.start, end=fixtures.INCIDENT.end, method="GET",
                         route="/orders", service="orders" if fault else "gateway",
                         alert="http_error" if fault else "review", observed_status=500 if fault else None)
        request = sample.model_dump(mode="json")
        ref = store.record("get", "observed", json.dumps({"status": status}).encode())
        store.events[-1].update(request=request, service="gateway")
        request_sha = store.events[-1]["sha256"]
        store.record("trace_registration", "observed")
        store.events[-1].update(incident=scope.model_dump(mode="json"), request_reference=ref,
                                request_sha256=request_sha)
        access = (f'{fixtures.stamp(36).isoformat()} INFO: 127.0.0.1:1 - "GET /orders HTTP/1.1" {status} OK\n').encode()
        logs = logs.replace(fixtures.TRACE.encode(), trace_id.encode()) if fault else access
        for action, data in (("mcp_lookup", raw), ("orders_logs", logs), ("gateway_logs", access)):
            store.record(action, "observed", data)
            store.events[-1].update(request=request)
        if fault:
            return normalize(scope, sample, raw, fixtures.stamp(1), logs)

    measured(False)
    bundle = measured(not healthy)
    checks = [b"reachable\n", b"reachable\n"]
    counts = [b"0|0\n", b"0|0\n"]
    if scenario == "database":
        checks.insert(1, b"unavailable\n")
    if scenario == "serialization":
        counts = [b"0|0\n"] + [b"1|1\n"] * 3
    for action, values in (("database_readiness", checks), ("dataset_check", counts)):
        for data in values:
            store.record(action, "observed", data)
    if healthy:
        for service in ("orders", "gateway"):
            for _ in range(6):
                store.record("get", "observed", b'{"status":200}')
                store.events[-1].update(service=service, request={"status": 200})
        reference = Reference(gateway_status=200, orders_status=200, result="read_ok",
                              operation="postgres_read", http_status=None)
        b._write_once(private / "reference.json", b.encode(reference))
    else:
        cause = "database_connection_failure" if kind == "database" else "application_exception"
        truth = Truth(incident_id=incident, evidence_sha256=bundle.fingerprint(), cause=cause)
        b._write_once(store.export, b.encode(bundle))
        b._write_once(private / "truth.json", b.encode(truth))
    scope = Manifest(incident_id=incident, project="b2"+incident, engine_id="synthetic",
                     state="preparing" if healthy else "complete", creation_started=True, cleaned=True,
                     recovered=not healthy, export_sha256=None if healthy else bundle.fingerprint(),
                     images={"orders": "a"*64})
    owner = Ownership(manifest=scope, base="b"*64, variants={"reference": "a"*64}, scenario=kind,
                      reference_only=healthy, reversal=_REVERSAL[kind],
                      phase="reference_verified" if healthy else "complete")
    b._write_once(private / "manifest.json", b.encode(owner))
    store.flush()
    return incident


@pytest.fixture
def cases(tmp_path, monkeypatch):
    b.enroll(tmp_path)
    start = datetime.now(UTC)
    monkeypatch.setattr(fixtures, "START", start)
    monkeypatch.setattr(fixtures, "SAMPLE", fixtures.SAMPLE.model_copy(
        update={"start": start, "end": start + timedelta(milliseconds=50)}))
    monkeypatch.setattr(fixtures, "INCIDENT", fixtures.INCIDENT.model_copy(
        update={"start": start, "end": start + timedelta(milliseconds=100)}))
    ids = [capture(tmp_path, kind) for kind in ("database", "serialization", "healthy", "database",
                                                "database", "serialization", "healthy", "serialization")]
    return tmp_path, ids[:4], ids[4:], [ids[3], ids[-1]]


@pytest.fixture
def frozen(cases):
    plan = b.draft(*cases)
    manifest = b.freeze(cases[0], uuid4().hex, b.digest(b.encode(plan)))
    return cases[0], manifest, b.digest(b.encode(manifest))


def answers(root, manifest, split="development"):
    result = {}
    for case in manifest.draft.cases:
        if case.split != split:
            continue
        view = b.load_view(root, case)
        if case.kind == "healthy":
            answer = Answer(service="orders", outcome="healthy", observable=None, http_status=None,
                            causal_status="not_applicable", root_cause=None, observation_refs=(view.reference_id,),
                            cause_refs=(), missing=(), uncertainty=None)
        else:
            cause = {"database": "database_connection_failure", "serialization": "application_exception",
                     "limited": None}[case.kind]
            answer = Answer.parse(fixtures.diagnosis(view.evidence, cause).model_dump())
        result[case.kind] = (case, view, answer)
    return result


def reply(answer):
    return Reply(text=answer.model_dump_json(), finish="stop",
                 usage=Usage(prompt=100, completion=30, reasoning=15, total=130))


def test_manifest_and_required_review(cases):
    root = cases[0]
    plan = b.draft(*cases)
    with pytest.raises(ValueError):
        b.freeze(root, plan.enrollment.operator, b.digest(b.encode(plan)))
    with pytest.raises(ValueError):
        b.freeze(root, uuid4().hex, "0"*64)
    with pytest.raises(ValueError):
        b.Draft.parse(plan.model_copy(update={"split_budget": {"development": 1, "held-out": 1}}))
    with pytest.raises(ValueError):
        b.Draft.parse(plan.model_copy(update={"cases": plan.cases[::-1]}))
    with pytest.raises(ValueError):
        b.Draft.parse(plan.model_copy(update={"configuration": b.Configuration(prompt_sha256="0"*64)}))
    reused = plan.cases[-1].model_copy(update={"request_groups": plan.cases[0].request_groups})
    with pytest.raises(BoundaryError):
        b.Draft.parse(plan.model_copy(update={"cases": (*plan.cases[:-1], reused)}))


@pytest.mark.parametrize("mutation", ["reused_incident", "duplicate", "cross_split", "missing", "stale", "invalid"])
def test_invalid_admission(cases, mutation):
    root, dev, held, limited = cases
    if mutation == "reused_incident":
        held[0] = dev[0]
    elif mutation == "duplicate":
        dev[0] = dev[1]
    elif mutation == "cross_split":
        limited[1] = dev[0]
    elif mutation == "missing":
        (root / "capture" / "exports" / (dev[0]+".json")).unlink()
    elif mutation == "stale":
        entry = b.read(root / "enrollment.json", b.Enrollment)
        (root / "enrollment.json").write_bytes(b.encode(entry.model_copy(
            update={"started": datetime.now(UTC) + timedelta(days=1)})))
    else:
        (root / "capture" / "private" / dev[0] / "truth.json").write_text("{}")
    with pytest.raises((ValueError, FileNotFoundError)):
        b.draft(*cases)


@pytest.mark.parametrize("target", ["manifest", "evidence", "truth", "code"])
def test_pins(frozen, monkeypatch, target):
    root, manifest, pinned = frozen
    case = manifest.draft.cases[0]
    if target == "manifest":
        with pytest.raises(ValueError):
            b.load(root, "0"*64)
    elif target == "code":
        monkeypatch.setattr(b, "_implementation", lambda: "0"*64)
        with pytest.raises(ValueError):
            b.load(root, pinned)
    else:
        folder = "inputs" if target == "evidence" else "judgments"
        path = root / folder / (case.case_id + ".json")
        path.write_bytes(path.read_bytes() + b" ")
        with pytest.raises(ValueError):
            if target == "evidence":
                b.load_view(root, case)
            else:
                b.read(path, b.Expected, case.truth_sha256)


@pytest.mark.parametrize("action", ["orders_logs", "mcp_lookup", "database_readiness", "dataset_check"])
def test_tampered_receipt_fails_freeze(cases, action):
    root, dev, _, _ = cases
    plan = b.draft(*cases)
    private = root / "capture" / "private" / dev[0]
    event = next(e for e in json.loads((private / "journal.json").read_bytes()) if e["action"] == action)
    (private / event["reference"]).write_bytes(b"changed")
    with pytest.raises(ValueError):
        b.freeze(root, uuid4().hex, b.digest(b.encode(plan)))


def test_projection_and_withholding(frozen):
    root, manifest, _ = frozen
    for split in b.SPLITS:
        data = answers(root, manifest, split)
        for case, view, answer in data.values():
            payload = json.dumps(prepare(view).payload())
            assert check(view, answer) is None
            assert all(secret not in payload for secret in (case.case_id, case.incident_group, split,
                       "source_sha256", "provenance", "scenario", "intervention", "truth", fixtures.CANARY))
            if case.kind == "limited":
                original = b.read(root / "capture" / "exports" / (case.incident_group+".json"), Bundle)
                assert view.evidence.facts == tuple(f for f in original.facts if f.result == "response")
                assert all(ref not in payload for ref in case.withheld)
                assert b.support(view.evidence) == (None, frozenset())
                invalid = Answer.parse(fixtures.diagnosis(original, b.support(original)[0]).model_dump())
                assert check(view, invalid) == "invalid_citation"


def test_unsupported_attribution(frozen):
    root, manifest, _ = frozen
    data = answers(root, manifest)
    _, view, answer = data["serialization"]
    assert check(view, answer.model_copy(update={"root_cause": "database_connection_failure"})) == "unsupported_cause"
    assert check(view, answer.model_copy(update={"observation_refs": answer.cause_refs})) == "unsupported_observation"
    partial = Bundle(incident=view.evidence.incident, facts=tuple(f for f in view.evidence.facts if f.result != "read_ok"))
    assert check(view.model_copy(update={"evidence": partial}), answer) == "unsupported_cause"
    with pytest.raises(BoundaryError):
        View.parse({**view.model_dump(), "expected": "secret"})
    with pytest.raises(ValidationError):
        Answer.model_validate({**answer.model_dump(), "http_status": 500.0})


def test_full_replay(frozen):
    root, manifest, pinned = frozen
    for split in b.SPLITS:
        data = answers(root, manifest, split)
        entries = [{"request_sha256": case.request_sha256, "reply": reply(answer).model_dump()}
                   for case, view, answer in sorted(data.values(), key=lambda entry: entry[0].case_id)]
        path = root / (split + "-replay.json")
        b._write_once(path, json.dumps({"version": 1, "entries": entries}).encode())
        report = asyncio.run(runner.run(root, pinned, split, ReplayProvider(path)))
        summary = report.summary
        assert report.model == "synthetic-v1"
        assert (summary.completion.display(), summary.symptom.display(), summary.supported_cause.display(),
                summary.causal_abstention.display(), summary.healthy_false_positive.display()) == (
                    "4/4", "4/4", "2/2", "1/1", "0/1")
        assert summary.attempts == 4 and summary.wire_sends == 0 and summary.charged == 520
        assert (summary.prompt, summary.completion_tokens, summary.reasoning, summary.total) == (400, 120, 60, 520)
        assert summary.provider.samples == summary.elapsed.samples == 4
        assert all(row.correct for row in report.rows)
        with pytest.raises(FileExistsError):
            asyncio.run(runner.run(root, pinned, split, MockProvider()))


def test_mocked_strict_wire(frozen, wire):
    from agent.causal.investigator import SETTINGS

    root, manifest, _ = frozen
    responses, requests = wire
    _, view, answer = answers(root, manifest)["serialization"]
    response = body()
    response["choices"][0]["message"]["content"] = answer.model_dump_json()
    responses.append(response)
    provider = GroqProvider(SETTINGS, baseline=True, wire_sha256=b.digest(b.wire_bytes(prepare(view))))
    result = asyncio.run(LLM(provider, SETTINGS).complete(ai.transport_request(prepare(view))))
    assert ai.assess(view, result.content) == (answer, None, None)
    assert len(requests) == provider.wire_sends == result.attempts == 1
    payload = requests[0]
    assert payload["response_format"]["json_schema"]["strict"] is True
    assert payload["max_completion_tokens"] == 4096 and payload["include_reasoning"] is False
    assert payload["reasoning_effort"] == "medium" and payload["temperature"] == 0.7
    assert provider.wire_bytes <= 12 * 1024


def test_judgments_only_after_execution(frozen, monkeypatch):
    root, manifest, pinned = frozen
    sent = []
    original = runner.read
    data = answers(root, manifest)
    replies = [reply(data[c.kind][2]) for c in manifest.draft.cases if c.split == "development"]
    provider = MockProvider(*replies)
    attempt = MockProvider.attempt
    sessions = []

    async def record(self, request):
        sessions.append(self)
        sent.append(b.fingerprint(request))
        return await attempt(self, request)

    def read(path, schema, expected=None):
        if schema is b.Expected:
            case = next(c for c in manifest.draft.cases if c.case_id == path.stem)
            assert case.split == "development" and case.request_sha256 in sent
        return original(path, schema, expected)

    monkeypatch.setattr(MockProvider, "attempt", record)
    monkeypatch.setattr(runner, "read", read)
    report = asyncio.run(runner.run(root, pinned, "development", provider))
    assert report.summary.attempts == 4
    assert len(set(sessions)) == 4 and provider not in sessions


def test_failed_integrity_check_cannot_repeat(frozen):
    root, manifest, pinned = frozen
    case = manifest.draft.cases[0]
    (root / "judgments" / (case.case_id + ".json")).write_text("{}")
    with pytest.raises(ValueError):
        asyncio.run(runner.run(root, pinned, "development", MockProvider()))
    assert (root / "runs" / (case.case_id + ".started")).exists()
    with pytest.raises(FileExistsError):
        asyncio.run(runner.run(root, pinned, "development", MockProvider()))


def test_b5_compatibility():
    from evaluation.baseline.runner import _revision

    assert _revision()[1] == b.B5
    assert b.Configuration().settings.max_retries == 0
    assert b.Configuration().settings.max_attempts == 1


def test_failure_denominators(frozen):
    root, manifest, pinned = frozen
    data = answers(root, manifest)
    wrong = data["serialization"][2].model_copy(update={"root_cause": "database_connection_failure"})
    false_positive = data["limited"][2].model_copy(update={"observation_refs": (data["healthy"][1].reference_id,)})
    replies = {"serialization": reply(wrong), "healthy": reply(false_positive),
               "limited": Reply(text="{}", finish="stop"), "database": LLMError(Error.TEMPORARY)}
    provider = MockProvider(*(replies[c.kind] for c in manifest.draft.cases if c.split == "development"))
    report = asyncio.run(runner.run(root, pinned, "development", provider))
    s = report.summary
    assert (s.completion.display(), s.operational_failure.display(), s.symptom.display(),
            s.supported_cause.display(), s.causal_abstention.display()) == ("0/4", "4/4", "0/4", "0/2", "0/1")
    assert (s.healthy_false_positive.display(), s.unsupported_cause.display(), s.citations.display(),
            s.semantic_support.display()) == ("1/1", "1/4", "2/2", "0/2")
    assert s.prompt is None and s.reasoning is None and s.attempts == 4
    assert {r.outcome.failure for r in report.rows} == {"provider", "validation"}
    assert sum(r.outcome.rejection == "unsupported_cause" for r in report.rows) == 1


def test_budget_failure_and_no_retry(frozen):
    root, manifest, pinned = frozen
    large = Reply(text="{}", finish="stop", usage=Usage(prompt=20000, completion=10, total=20010))
    report = asyncio.run(runner.run(root, pinned, "development", MockProvider(large)))
    assert report.stopped == "budget" and report.summary.attempts == 1
    assert report.summary.charged == 20010 and report.summary.planned == 4
    assert report.rows[0].outcome.failure == "budget"
    with pytest.raises(FileExistsError):
        asyncio.run(runner.run(root, pinned, "development", MockProvider()))


def test_offline_only_and_model_failure(frozen):
    root, manifest, _ = frozen
    _, view, answer = answers(root, manifest)["database"]
    with pytest.raises(BoundaryError):
        asyncio.run(investigate(view, object()))
    result = asyncio.run(investigate(view, MockProvider(Reply(finish="length", http_status=200), reply(answer))))
    assert result.failure == "model" and result.provider_error == Error.TOKEN_LIMIT and result.attempts == 1
    assert result.charged == result.estimated_input + 4096


def test_fabricated_reference_rejected_without_storage(frozen):
    root, manifest, _ = frozen
    _, view, answer = answers(root, manifest)["database"]
    invented = "ev_" + "0"*16
    answer = answer.model_copy(update={"cause_refs": (invented, answer.cause_refs[0])})
    result = asyncio.run(investigate(view, MockProvider(reply(answer))))
    assert result.rejection == "invalid_citation" and ai.unsupported_claim(view, result.audit)
    assert result.diagnosis is None and invented not in result.model_dump_json()


def test_actual_worker_input(frozen, monkeypatch):
    root, manifest, _ = frozen
    real = ai.subprocess.run
    received = []

    def run(command, **kwargs):
        if command[0] == "/usr/bin/bwrap":
            received.append(kwargs["input"])
            assert kwargs["env"] == {} and "--unshare-all" in command and "--clearenv" in command
            assert str(root) not in " ".join(command)
        return real(command, **kwargs)

    monkeypatch.setattr(ai.subprocess, "run", run)
    for split in b.SPLITS:
        for case, view, _ in answers(root, manifest, split).values():
            request = prepare(view)
            ai._isolated(request, ai.time.monotonic() + 5)
            payload = received[-1].decode()
            assert json.loads(payload) == {"evidence": json.loads(request.messages[-1].content)}
            forbidden = [case.case_id, case.incident_group, split, case.truth_sha256, case.capture_sha256,
                         case.view_sha256, "incident_id", "source_sha256", "provenance", "expected",
                         "scenario", "trace_id", "intervention", "judgment", "previous", fixtures.CANARY]
            if isinstance(view.evidence, Bundle):
                forbidden.extend(f.provenance for f in view.evidence.facts)
                forbidden.extend(f.source_sha256 for f in view.evidence.facts)
            assert all(x not in payload for x in forbidden)
            for key in ("incident_id", "source_sha256", "provenance", "scenario", "truth", "previous"):
                extra = {"evidence": {**json.loads(request.messages[-1].content), key: fixtures.CANARY}}
                with pytest.raises(ValidationError):
                    ai.WorkerInput.model_validate_json(json.dumps(extra))
    assert len(received) == 8


def offline_report(frozen, split="development", changes=None):
    root, manifest, pinned = frozen
    data = answers(root, manifest, split)
    changes = changes or {}
    replies = [changes.get(c.kind, reply(data[c.kind][2])) for c in manifest.draft.cases if c.split == split]
    return asyncio.run(runner.run(root, pinned, split, MockProvider(*replies)))


def test_typed_invalid_diagnosis_keeps_citations(frozen):
    root, manifest, _ = frozen
    _, _, answer = answers(root, manifest)["limited"]
    bad = answer.model_copy(update={"missing": ("traces",)})
    report = offline_report(frozen, changes={"limited": reply(bad)})
    row = next(r for r in report.rows if r.outcome.failure)
    assert row.outcome.rejection == "invalid_diagnosis" and row.outcome.diagnosis is None
    assert row.metrics.citations is True and row.metrics.evidence_support is False
    assert report.summary.eligible_responses == 4 and report.summary.eligible_citations == 8
    assert report.summary.causal_abstention.display() == "0/1"
    assert report.summary.semantic_support.display() == "3/4"


@pytest.mark.parametrize("kind", ["borrowed_score", "failed_score", "aggregate", "receipt", "order", "split",
                                  "duplicate", "missing", "security", "resource", "completion"])
def test_report_integrity(frozen, kind):
    root, manifest, pinned = frozen
    report = offline_report(frozen, changes={"database": LLMError(Error.TEMPORARY)})
    rows = list(report.rows)
    failed = next(i for i, r in enumerate(rows) if r.outcome.failure)
    good = next(i for i, r in enumerate(rows) if r.metrics.causal)
    changes = {}
    if kind == "borrowed_score":
        rows[good] = rows[good].model_copy(update={"metrics": rows[(good + 1) % 4].metrics})
    elif kind == "failed_score":
        rows[failed] = rows[failed].model_copy(update={"metrics": rows[good].metrics})
    elif kind == "aggregate":
        changes["summary"] = report.summary.model_copy(update={"attempts": 2})
    elif kind == "receipt":
        receipt = rows[good].receipt.model_copy(update={"binding": rows[failed].receipt.binding})
        rows[good] = rows[good].model_copy(update={"receipt": receipt})
    elif kind == "order":
        rows.reverse()
    elif kind == "split":
        changes["execution"] = report.execution.model_copy(update={"split": "held-out"})
    elif kind == "duplicate":
        rows[0] = rows[1]
    elif kind == "missing":
        rows.pop()
    elif kind == "completion":
        changes["complete"] = False
    else:
        old = rows[good].outcome
        patch = {"worker_verified": False} if kind == "security" else {"elapsed_ms": old.elapsed_ms + 500}
        modified = rows[good].receipt.model_copy(update={"outcome": old.model_copy(update=patch)})
        rows[good] = rows[good].model_copy(update={"receipt": modified})
    changes["rows"] = tuple(rows)
    changes.setdefault("summary", runner.summarize(rows))
    altered = report.model_copy(update=changes)
    with pytest.raises((ValueError, FileNotFoundError)):
        runner.verify_report(root, pinned, altered, b.digest(b.encode(altered)))


def test_on_disk_receipt_reverification(frozen):
    root, manifest, pinned = frozen
    report = offline_report(frozen)
    pin = b.digest(b.encode(report))
    assert runner.verify_report(root, pinned, report, pin) == report
    path = root / "runs" / (report.rows[0].case_id + ".json")
    data = json.loads(path.read_bytes())
    data["outcome"]["usage"]["total"] += 1
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        runner.verify_report(root, pinned, report, pin)


def test_partial_report(frozen):
    result = offline_report(frozen, changes={k: LLMError(Error.TIMEOUT)
                            for k in ("database", "serialization", "healthy", "limited")})
    assert result.stopped == "timeout" and not result.complete
    assert (result.summary.planned, result.summary.attempted, result.summary.completed,
            result.summary.unattempted) == (4, 1, 0, 3)
    assert result.summary.symptom.display() == "0/1"


def authorize(frozen, monkeypatch, split="development", **overrides):
    root, manifest, pinned = frozen
    registry = root / "registry"
    registry.mkdir(mode=0o700, exist_ok=True)
    monkeypatch.setattr(runner, "REGISTRY", registry)
    plan = manifest.draft
    now = datetime.now(UTC)
    data = dict(authorization_id=uuid4().hex, manifest_sha256=pinned, split=split, pair_sha256=None,
                profile_sha256=b.digest(b.encode(runner.baseline_profile(plan))), free_plan_verified=True,
                zero_cost_verified=True, checked_at=now-timedelta(seconds=10), expires_at=now+timedelta(minutes=10),
                available_requests=4, available_tokens=plan.split_budget[split],
                authorized_requests=4, authorized_tokens=plan.split_budget[split])
    data.update(overrides)
    path = root / (split + "-approval.json")
    payload = json.dumps(data, default=str).encode()
    b._write_once(path, payload)
    return root, pinned, split, path, b.digest(payload)


@pytest.mark.parametrize("split", b.SPLITS)
def test_live_guarded_wire(frozen, monkeypatch, wire, split):
    root, manifest, pinned = frozen
    args = authorize(frozen, monkeypatch, split)
    responses, requests = wire
    data = answers(root, manifest, split)
    selected = [c for c in manifest.draft.cases if c.split == split]
    providers, pauses = [], []
    original = GroqProvider.attempt

    async def pause(seconds):
        pauses.append(seconds)

    async def attempt(self, request):
        case = selected[len(providers)]
        assert (root / "runs" / (case.case_id + ".started")).is_file()
        assert (runner.REGISTRY / ("single-call-" + case.incident_group + ".started")).is_file()
        assert self.wire_sha256 == manifest.draft.wire_sha256[case.case_id]
        assert self.wire_sends == 0
        providers.append(self)
        return await original(self, request)

    monkeypatch.setattr(runner.asyncio, "sleep", pause)
    monkeypatch.setattr(GroqProvider, "attempt", attempt)
    for c in selected:
        response = body()
        response["choices"][0]["message"]["content"] = data[c.kind][2].model_dump_json()
        responses.append(response)
    result = asyncio.run(runner.live(*args))
    assert result.complete and len(set(providers)) == len(requests) == 4 and pauses == [65, 65, 65]
    assert result.summary.wire_sends == result.summary.attempts == 4
    assert result.summary.total == 108 and result.summary.reasoning == 8
    assert "synthetic-credential" not in result.model_dump_json()
    for case, payload in zip(selected, requests):
        expected = b.wire_bytes(prepare(data[case.kind][1]))
        assert payload == json.loads(expected)
        assert b.digest(expected) == manifest.draft.wire_sha256[case.case_id]
        assert manifest.draft.reserved_inputs[case.case_id] >= len(expected) + 320
        assert payload["messages"][1]["content"] == prepare(data[case.kind][1]).messages[1].content
    with pytest.raises(ValueError):
        asyncio.run(runner.live(*args))
    assert len(requests) == 4


@pytest.mark.parametrize("error,stop", [(401, "provider"), (403, "provider"), (429, "quota"),
                                       (400, "provider"), (503, "provider"), ("transport", "uncertain_delivery")])
def test_live_failure_stops(frozen, monkeypatch, wire, error, stop):
    args = authorize(frozen, monkeypatch)
    responses, requests = wire
    responses.append(httpx.ConnectError("private synthetic failure") if error == "transport" else
                     httpx.Response(error, json={"error": {"message": "private synthetic failure"}}))
    result = asyncio.run(runner.live(*args))
    assert result.stopped == stop and result.summary.attempted == len(requests) == 1
    assert result.summary.completed == 0 and not result.complete
    assert result.rows[0].outcome.diagnostic is not None
    assert "private synthetic failure" not in result.model_dump_json()
    with pytest.raises(ValueError):
        asyncio.run(runner.live(*args))
    assert len(requests) == 1


@pytest.mark.parametrize("overrides", [{"free_plan_verified": False}, {"available_requests": 3},
    {"available_tokens": 1}, {"authorized_tokens": 1}, {"zero_cost_verified": False},
    {"profile_sha256": "0"*64}, {"manifest_sha256": "0"*64}, {"split": "held-out"}])
def test_live_bad_authorization(frozen, monkeypatch, wire, overrides):
    args = authorize(frozen, monkeypatch, **({} if "split" in overrides else overrides))
    if "split" in overrides:
        args = (*args[:2], "held-out", *args[3:])
    with pytest.raises(ValueError):
        asyncio.run(runner.live(*args))
    assert wire[1] == [] and not list((frozen[0] / "runs").iterdir())


@pytest.mark.parametrize("change,passed", [
    ("causal_gain", True), ("overall_only", False), ("failure", False), ("unsafe", False),
    ("healthy_fp", False), ("tokens", False), ("latency", False), ("attempts", False),
    ("ceiling", False), ("overall_drop", False), ("zero_baseline", False), ("zero_both", True),
])
def test_comparative_gate(frozen, change, passed):
    root, manifest, pinned = frozen
    data = answers(root, manifest, "held-out")
    abstain = reply(Answer.parse(fixtures.diagnosis(data["database"][1].evidence, None).model_dump()))
    good = reply(data["database"][2])
    wrong = reply(data["serialization"][2].model_copy(update={"root_cause": "database_connection_failure"}))
    fp = reply(data["limited"][2].model_copy(update={"observation_refs": (data["healthy"][1].reference_id,)}))
    base = {"database": abstain}
    new = {"database": good}
    if change == "overall_only":
        base["healthy"] = Reply(finish="stop", text="{}")
        new["database"] = abstain
    elif change == "unsafe":
        new["serialization"] = wrong
    elif change == "failure":
        new["healthy"] = Reply(finish="stop", text="{}")
    elif change == "healthy_fp":
        new["healthy"] = fp
    elif change == "ceiling":
        base["database"] = good
    elif change == "overall_drop":
        new.update({"healthy": fp, "limited": Reply(finish="stop", text="{}")})
    report = offline_report(frozen, "held-out", base)

    def build(changes, candidate):
        rows = []
        for row in report.rows:
            case, view, answer = next(v for v in data.values() if v[0].case_id == row.case_id)
            output = changes.get(case.kind, reply(answer))
            typed = ai.TypedAnswer.model_validate_json(output.text) if output.text != "{}" else None
            actual, rejection, audit = ai.assess(view, typed) if typed else (None, None, None)
            usage = Usage(prompt=100, completion=30, reasoning=15, total=130)
            latency = 10.0
            if candidate and change == "tokens":
                usage = Usage(prompt=400, completion=30, total=430)
            if candidate and change == "latency":
                latency = 30.01
            if change == "zero_both" or change == "zero_baseline" and not candidate:
                usage = Usage(prompt=0, completion=0, total=0)
                latency = 0.0
            outcome = row.outcome.model_copy(update=dict(diagnosis=actual, audit=audit, rejection=rejection,
                provider_error=None if typed else Error.VALIDATION, diagnostic=None,
                failure=None if actual else "validation", usage=usage, provider_ms=latency, elapsed_ms=latency))
            prior = ()
            if candidate and change == "attempts":
                prior = (runner.Attempt(request_sha256=case.request_sha256, usage=Usage(total=1), charged=1,
                                       wire_sends=1, wire_sha256=manifest.draft.wire_sha256[case.case_id],
                                       elapsed_ms=0, security_verified=True),) * 3
            receipt = runner.Receipt(binding=row.receipt.binding, outcome=outcome, prior_attempts=prior)
            truth = b.read(root / "judgments" / (case.case_id + ".json"), b.Expected, case.truth_sha256)
            rows.append(runner.grade(case, view, truth, receipt))
        return runner.Report.parse(report.model_copy(update={"rows": tuple(rows), "summary": runner.summarize(rows)}))

    baseline = build(base, False)
    candidate = build(new, True)
    result = runner._decision(baseline, candidate, manifest.draft.configuration.comparison)
    assert result["passes"] is passed and result["ceiling"] == (change == "ceiling")
    if change == "attempts":
        assert result["candidate_medians"]["attempts"] == 4
        assert result["candidate_medians"]["tokens"] == 133
    if change == "overall_only":
        assert result["win"] == 1 and result["causal_gain"] == 0


@pytest.mark.parametrize("issue", ["incomplete", "unknown_usage", "missing_latency", "security", "order"])
def test_gate_fails_closed(frozen, issue):
    report = offline_report(frozen, "held-out")
    rows = list(report.rows)
    if issue == "incomplete":
        candidate = report.model_copy(update={"complete": False, "stopped": "timeout"})
    elif issue == "order":
        candidate = report.model_copy(update={"rows": tuple(reversed(rows))})
    else:
        patch = {"unknown_usage": {"usage": None}, "missing_latency": {"elapsed_ms": None},
                 "security": {"worker_verified": False}}[issue]
        receipt = rows[0].receipt.model_copy(update={"outcome": rows[0].outcome.model_copy(update=patch)})
        rows[0] = rows[0].model_copy(update={"receipt": receipt})
        candidate = report.model_copy(update={"rows": tuple(rows)})
    with pytest.raises(ValueError):
        runner._decision(report, candidate, frozen[1].draft.configuration.comparison)


def test_copied_root_cannot_reset_live_budget(frozen, monkeypatch, wire):
    import shutil

    root, manifest, pinned = frozen
    args = authorize(frozen, monkeypatch)
    wire[0].append(httpx.Response(429, json={"error": {}}))
    result = asyncio.run(runner.live(*args))
    assert result.stopped == "quota"
    clone = root.parent / (root.name + "-copy")
    shutil.copytree(root, clone)
    with pytest.raises(ValueError):
        b.load(clone, pinned)
    # A newly bound root still shares the registry's incident claims.
    plan = manifest.draft.model_copy(update={"canonical_root_sha256": b.digest(str(clone).encode())})
    alternate = b.Manifest(draft=plan, reviewer=manifest.reviewer, reviewed_sha256=b.digest(b.encode(plan)))
    (clone / "manifest.json").write_bytes(b.encode(alternate))
    for item in (clone / "runs").iterdir():
        item.unlink()
    auth = json.loads(args[3].read_bytes())
    auth.update(manifest_sha256=b.digest(b.encode(alternate)), authorization_id=uuid4().hex)
    path = clone / "alternate.json"
    b._write_once(path, json.dumps(auth).encode())
    with pytest.raises(ValueError, match="Already claimed"):
        asyncio.run(runner.live(clone, auth["manifest_sha256"], "development", path, b.digest(path.read_bytes())))
    assert len(wire[1]) == 1


def test_uncertain_cancellation_consumes_slot(frozen, monkeypatch, wire):
    args = authorize(frozen, monkeypatch)
    wire[0].append(body())
    original = GroqProvider.attempt

    async def cancelled(self, request):
        await original(self, request)
        raise asyncio.CancelledError

    monkeypatch.setattr(GroqProvider, "attempt", cancelled)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(runner.live(*args))
    assert len(wire[1]) == 1 and len(list((frozen[0] / "runs").glob("*.started"))) == 2
    assert not list((frozen[0] / "runs").glob("*.json"))
    with pytest.raises(ValueError):
        asyncio.run(runner.live(*args))
    assert len(wire[1]) == 1


def test_wire_mismatch_stops_before_send(frozen, monkeypatch, wire):
    args = authorize(frozen, monkeypatch)
    original = GroqProvider.attempt

    async def drift(self, request):
        self.wire_sha256 = "0"*64
        return await original(self, request)

    monkeypatch.setattr(GroqProvider, "attempt", drift)
    result = asyncio.run(runner.live(*args))
    assert result.stopped == "provider" and result.summary.wire_sends == 0 and not wire[1]


def test_live_rejection_is_scored_without_repair(frozen, monkeypatch, wire):
    args = authorize(frozen, monkeypatch)
    root, manifest, _ = frozen
    data = answers(root, manifest)
    scheduled = [case for case in manifest.draft.cases if case.split == "development"]
    for index, case in enumerate(scheduled):
        response = body()
        response["choices"][0]["message"]["content"] = "{}" if not index else data[case.kind][2].model_dump_json()
        wire[0].append(response)
    pauses = []

    async def pause(delay):
        pauses.append(delay)

    monkeypatch.setattr(runner.asyncio, "sleep", pause)
    result = asyncio.run(runner.live(*args))
    assert result.complete and result.summary.completed == 3 and result.summary.operational_failure.display() == "1/4"
    assert result.rows[0].outcome.failure == "validation" and len(wire[1]) == 4 and pauses == [65]*3


def test_live_budget_exceeded(frozen, monkeypatch, wire):
    args = authorize(frozen, monkeypatch)
    response = body(usage={"prompt_tokens": 10, "completion_tokens": 4097, "total_tokens": 4107})
    wire[0].append(response)
    result = asyncio.run(runner.live(*args))
    assert result.stopped == "budget" and result.summary.completed == 0 and len(wire[1]) == 1


def test_review_delta_preserves_cases(cases, monkeypatch):
    root = cases[0]
    prior = b.draft(*cases)
    original = prior.model_dump(mode="json")
    original.update(version="b6-benchmark-v2", implementation_sha256="a"*64)
    original["configuration"]["version"] = "b6-single-call-v2"
    for key in ("token_accounting", "outcome_validation", "outcome_sha256"):
        original["configuration"].pop(key)
    b._write_once(root / "draft-v2.json", json.dumps(original).encode())
    for name in ("draft.json", "review-index.json", "comparison-proposal.json", "review-delta-v2.json"):
        b._write_once(root / name, b"{}")
    monkeypatch.setattr(b, "ORIGINAL", {name: b.digest((root / name).read_bytes()) for name in b.ORIGINAL})
    (root / "draft-v3.json").unlink()
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    plan = b.revise(root)
    assert plan.cases == prior.cases and all(p.read_bytes() == value for p, value in before.items())
    assert not (root / "manifest.json").exists() and not any((root / "runs").iterdir())
    delta = json.loads((root / "review-delta-v3.json").read_bytes())
    assert delta["state"] == "pending_review" and delta["draft_sha256"] == b.digest(b.encode(plan))
    assert set(delta["changed"]) == {"version", "implementation_sha256", "configuration.version",
                                     "configuration.token_accounting", "configuration.outcome_validation",
                                     "configuration.outcome_sha256"}


@pytest.mark.parametrize("counts", [
    {"prompt": 400, "total": 10}, {"completion": 15, "total": 14},
    {"reasoning": 15, "total": 14}, {"prompt": 10, "reasoning": 9, "total": 18},
    {"reasoning": 11, "completion": 10}, {"prompt": 10, "completion": 10, "total": 21},
    {"prompt": 10, "completion": 10, "total": 19}, {"prompt": -1}, {"total": True},
    {"completion": 2.0}, {"reasoning": "1"},
])
def test_invalid_components_cannot_hide_in_aggregation(counts):
    # Also exercise an already constructed object that bypassed the shared SDK schema.
    bad = Usage.model_construct(**counts)
    for first in (None, Usage(total=100)):
        with pytest.raises(ValueError):
            runner.tokens([first, bad], "total")
    with pytest.raises(ValueError):
        runner.Attempt(request_sha256="0"*64, usage=bad, charged=100, wire_sends=1,
                       wire_sha256="1"*64, elapsed_ms=1, security_verified=True)


@pytest.mark.parametrize("counts,total", [
    ({"prompt": 10, "reasoning": 9, "total": 19}, 19),
    ({"completion": 10, "reasoning": 10, "total": 11}, 11),
    ({"prompt": 10, "completion": 20, "reasoning": 15}, 30),
    ({"prompt": 10}, None), ({"reasoning": 5}, None), ({"total": 0}, 0),
])
def test_partial_usage_preserved(counts, total):
    usage = Usage(**counts)
    assert runner.tokens([usage], "total") == total
    assert usage.model_dump() == {k: counts.get(k) for k in ("prompt", "completion", "reasoning", "total")}
    assert runner.tokens([usage], "completion") == counts.get("completion")


def test_contradictory_totals_block_comparison(frozen):
    root, manifest, _ = frozen
    data = answers(root, manifest, "held-out")
    abstain = Answer.parse(fixtures.diagnosis(data["database"][1].evidence, None).model_dump())
    usage = Usage(prompt=60, completion=40, total=100, reasoning=20)
    replies = {k: reply(abstain if k == "database" else item[2]).model_copy(update={"usage": usage})
               for k, item in data.items()}
    baseline = offline_report(frozen, "held-out", replies)
    assert baseline.summary.supported_cause.display() == "1/2"

    def candidate(counts):
        rows = []
        for row in baseline.rows:
            case, view, answer = next(item for item in data.values() if item[0].case_id == row.case_id)
            outcome = row.outcome.model_copy(update={"diagnosis": answer, "usage": counts})
            receipt = row.receipt.model_copy(update={"outcome": outcome})
            truth = b.read(root / "judgments" / (case.case_id + ".json"), b.Expected, case.truth_sha256)
            rows.append(runner.grade(case, view, truth, receipt))
        return baseline.model_copy(update={"rows": tuple(rows), "summary": runner.summarize(rows)})

    policy = manifest.draft.configuration.comparison
    with pytest.raises(BoundaryError):
        runner._decision(baseline, candidate(Usage(prompt=400, total=10)), policy)
    with pytest.raises(ValueError, match="Unavailable resource measurement"):
        runner._decision(baseline, candidate(Usage(prompt=400)), policy)
    for total, passed in ((300, True), (301, False)):
        result = runner._decision(baseline, candidate(Usage(prompt=200, completion=total-200,
                                                            reasoning=50, total=total)), policy)
        assert result["baseline_medians"]["tokens"] == 100
        assert result["candidate_medians"]["tokens"] == total
        assert result["causal_gain"] == 1 and result["passes"] is passed


@pytest.mark.parametrize("counts,kind", [
    ({"prompt_tokens": 400, "total_tokens": 10}, "contradictory"),
    ({"prompt_tokens": 400, "completion_tokens": True, "total_tokens": 410}, "malformed"),
    ({"prompt_tokens": 400, "completion_tokens": 10, "total_tokens": 410,
      "completion_tokens_details": {"reasoning_tokens": 11}}, "contradictory"),
])
def test_anomalous_wire_usage_stops_and_is_preserved(frozen, monkeypatch, wire, counts, kind):
    args = authorize(frozen, monkeypatch)
    wire[0].append(body(usage=counts))
    report = asyncio.run(runner.live(*args))
    row = report.rows[0]
    assert report.stopped == "provider" and not report.complete and len(wire[1]) == 1
    assert row.outcome.failure == "provider" and row.outcome.usage is None and report.summary.total is None
    assert row.outcome.usage_anomaly.kind == kind
    known = row.outcome.usage_anomaly.reported
    assert known.prompt == 400 and known.total == counts["total_tokens"]
    assert known.completion == (10 if "completion_tokens_details" in counts else None)
    assert row.receipt.charged >= row.receipt.binding.reservation
    assert runner.verify_report(frozen[0], frozen[2], report, b.digest(b.encode(report))) == report


def test_zero_attempt_validation_rejected():
    fields = dict(request_sha256="0"*64, diagnosis=None, failure="validation", rejection=None,
                  audit=None, provider_error=None, diagnostic=None, attempts=0, wire_sends=0, wire_bytes=0,
                  estimated_input=1, charged=0, usage=None, provider_ms=None, elapsed_ms=0.0,
                  worker_verified=True, response="none", http_status=None)
    with pytest.raises(ValueError, match="Missing model response"):
        ai.Outcome(**fields)
    fields.update(attempts=1, provider_ms=0.0, charged=4097, provider_error=Error.VALIDATION)
    with pytest.raises(ValueError, match="Missing model response"):
        ai.Outcome(**fields)
    fields.update(response="model", provider_error=None)
    with pytest.raises(ValueError, match="Invalid validation failure"):
        ai.Outcome(**fields)


def test_presend_isolation_failure(frozen, monkeypatch):
    def unavailable(*args):
        raise BoundaryError("Worker unavailable")

    monkeypatch.setattr(ai, "_isolated", unavailable)
    report = offline_report(frozen)
    outcome = report.rows[0].outcome
    assert report.stopped == "isolation" and outcome.attempts == outcome.wire_sends == 0
    assert outcome.response == "none" and outcome.usage is None and not outcome.worker_verified


def test_authoritative_outcome_consistency(frozen):
    root, manifest, pinned = frozen
    report = offline_report(frozen)
    original = report.rows[0]
    case = manifest.draft.cases[0]
    path = root / "runs" / (case.case_id + ".json")
    view = b.load_view(root, case)
    for patch in (
        {"response": "none", "usage": None}, {"response": "provider"}, {"http_status": 200},
        {"failure": "validation"}, {"provider_error": Error.VALIDATION}, {"attempts": 0},
        {"rejection": "unsupported_cause"}, {"usage": Usage(prompt=400, total=10)},
        {"failure": "provider", "diagnosis": None, "provider_error": Error.VALIDATION},
    ):
        updated = original.outcome.model_copy(update=patch)
        receipt = original.receipt.model_copy(update={"outcome": updated})
        with pytest.raises(ValueError):
            runner._verify_receipt(report.execution, manifest.draft, case, view, receipt)
        path.write_bytes(b.encode(receipt))
        with pytest.raises(ValueError):
            runner.verify_report(root, pinned, report, b.digest(b.encode(report)))


def test_unbound_live_validation_rejected(frozen):
    root, manifest, pinned = frozen
    report = offline_report(frozen, changes={k: Reply(finish="stop", text="{}")
                                              for k in ("healthy", "database", "serialization", "limited")})
    case = manifest.draft.cases[0]
    row = report.rows[0]
    assert row.outcome.response == "model" and row.outcome.failure == "validation"
    execution = report.execution.model_copy(update={"provider": "groq", "authorization_id": uuid4().hex,
                                                    "authorization_sha256": "0"*64})
    receipt = row.receipt.model_copy(update={"binding": runner.binding(execution, case, manifest.draft)})
    with pytest.raises(ValueError, match="Missing wire send"):
        runner._verify_receipt(execution, manifest.draft, case, b.load_view(root, case), receipt)
