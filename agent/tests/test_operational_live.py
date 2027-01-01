"""No live calls. Real SDK, restricted workers, synthetic lab and mock transport."""

import asyncio
from datetime import timedelta
import json
import sys
from uuid import uuid4

import httpx
import pytest

from agent import operational_live as live, operational_context as context
from agent.baseline.contracts import BoundaryError
from agent.recovery import controller, investigator, storage
from agent.recovery.evidence import FIXTURE, digest
from agent.tests.test_groq import body, wire  # noqa: F401
from agent.tests.test_recovery import provision, sample, outage, response, pin, investigate


@pytest.fixture
def lab(tmp_path, monkeypatch):
    flow = provision(tmp_path, endpoint_mode=True)
    ledger = flow.ledger
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _: "authorize free-only C5 " + digest(live._plan(ledger)))
    live.authorize(ledger)
    return flow


def healthy(flow):
    return sample(200, body=flow.backend.body, owner=flow.ledger.lab, start=live.now() - timedelta(seconds=1))


def reply(text):
    data = body()
    data["choices"][0]["message"]["content"] = text
    return data


def healthy_reply(flow, workload):
    return reply(live.operational._mock(live._healthy(flow.ledger.lab, workload))._outcomes[0].text)


def run(flow, index, evidence):
    return asyncio.run(live._run(flow.ledger, index, evidence))


def test_unauthorized_and_missing_credentials(tmp_path, lab, monkeypatch):
    (tmp_path / "other").mkdir()
    flow = lab
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(live.LLMError):
        run(flow, 0, healthy(flow))
    assert not list(live._directory(flow.ledger).glob("*.claim"))
    with pytest.raises(BoundaryError):
        live.authorize(flow.ledger)
    with pytest.raises(FileNotFoundError):
        live._authorization(provision(tmp_path / "other", endpoint_mode=True).ledger)


def test_approval_phrase(tmp_path, monkeypatch):
    flow = provision(tmp_path, endpoint_mode=True)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _: "yes")
    with pytest.raises(BoundaryError):
        live.authorize(flow.ledger)
    assert not live._directory(flow.ledger).exists()


def healthy_pair(lab, wire, monkeypatch):
    outcomes, requests = wire
    first = healthy(lab)
    outcomes.append(healthy_reply(lab, first))
    result = run(lab, 0, first)
    assert result.wire_sends == 1 and result.charged == 27
    with pytest.raises(BoundaryError):
        run(lab, 0, first)
    with pytest.raises(BoundaryError):
        run(lab, 1, first)
    clock = live.now()
    monkeypatch.setattr(live, "now", lambda: clock + timedelta(seconds=66))

    async def retrieve(lookup):
        return context.Hit(pin=lookup.pin, status="accepted", retrieved=5, summary=context.LISTING)

    monkeypatch.setattr(live.operational_rag, "_retrieve", retrieve)
    second = healthy(lab)
    outcomes.append(healthy_reply(lab, second))
    result = run(lab, 1, second)
    assert result.wire_sends == 1 and result.charged == 27
    assert "reads_database" in requests[1]["messages"][-1]["content"]
    assert live.PIN.generation not in json.dumps(requests)
    return clock


def test_pinned_run(lab, wire, monkeypatch):
    outcomes, requests = wire
    clock = healthy_pair(lab, wire, monkeypatch)
    monkeypatch.setattr(live, "now", lambda: clock + timedelta(seconds=132, microseconds=1))
    from agent.tests import test_recovery
    monkeypatch.setattr(test_recovery, "now", live.now)
    evidence = outage(lab.backend)
    lab.ledger.write("capture.json", evidence)
    monkeypatch.setattr(live, "now", lambda: clock + timedelta(seconds=133))
    outcomes.append(reply(response(evidence).text))
    report = run(lab, 2, evidence)
    assert report.provider == "groq" and report.wire_sends == 1
    assert report.answer.cause == "orders_process_unavailable"
    live.verify_outage(lab.ledger, evidence, report)
    assert len(requests) == 3
    for request in requests:
        assert request["n"] == 1 and request["max_completion_tokens"] == 4096
        assert "tools" not in request and request["response_format"]["json_schema"]["strict"]
        assert lab.ledger.lab.orders.container not in json.dumps(request)
    assert [storage._record(live._directory(lab.ledger) / (name + ".json"), live.Receipt).reserved
            for name in live.CASES] == [7288, 7593, 6352]
    pin(lab.ledger, "report", digest(report))
    monkeypatch.setattr(live.Workflow.__module__ + "._now", live.now)
    lab.propose(evidence, report)
    with pytest.raises(BoundaryError):
        asyncio.run(lab.execute())
    assert not lab.backend.dispatched
    with pytest.raises(BoundaryError):
        live.verify_outage(lab.ledger, evidence, report.model_copy(update={"provider": "mock"}))


def isolated(root, pins, issued, monkeypatch):
    session = uuid4().hex
    path = root / ("lifecycle-" + session)
    path.mkdir(mode=0o700)
    (root / session).mkdir(mode=0o700)
    plan = controller.Plan(session=session, engine=uuid4().hex, production_engine="production-engine",
                           issued=issued, expires=issued + timedelta(minutes=10), images=controller.IMAGES,
                           fixture=controller.ORDERS_DIGEST, probe_sha256=controller.PROBE_SHA,
                           tempo_sha256=controller.TEMPO_SHA)
    storage._write(path / "plan.json", plan)
    for kind, value in (("plan", digest(plan)), ("fixture", plan.fixture)):
        storage._publish(pins / f"{session}-{kind}.sha256", (value + "\n").encode())
    journal = controller.Journal(root, pins, session)
    monkeypatch.setattr(controller, "now", lambda: issued)
    journal.load()
    journal.add("prepare")
    for name in ("network", *controller.ORDER):
        identity = uuid4().hex * 2
        journal.add("creating", name)
        journal.add("created", name, identity)
        if name != "network":
            journal.add("starting", name, identity)
            journal.add("started", name, identity)
    for step in ("seeding", "seeded", "ready"):
        journal.add(step)
    lab = plan.lab(journal.ids)
    storage._write(root / session / "lab.json", lab)
    storage._publish(pins / f"{session}-lab.sha256", (digest(lab) + "\n").encode())
    from agent.tests.test_recovery import Fake
    fake = Fake(lab)
    fake.body = json.dumps(FIXTURE).encode()
    fake.changes = {"readiness": "removed_endpoint_timeout"}
    return live.Workflow(storage.Ledger(root, pins, session), fake), journal


def test_continue_one_unused_outage(tmp_path, monkeypatch, wire):
    root, pins = tmp_path / "root", tmp_path / "pins"
    root.mkdir(mode=0o700)
    pins.mkdir(mode=0o700)
    clock = live.now()
    initial, journal = isolated(root, pins, clock - timedelta(seconds=20), monkeypatch)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _: "authorize free-only C5 " + digest(live._plan(initial.ledger)))
    live.authorize(initial.ledger)
    healthy_pair(initial, wire, monkeypatch)
    source = initial.ledger.lab.session
    fresh_time = clock + timedelta(minutes=11)
    fresh, _ = isolated(root, pins, fresh_time, monkeypatch)
    monkeypatch.setattr(live, "now", lambda: fresh_time + timedelta(seconds=20))
    with pytest.raises(BoundaryError):
        live.authorize(fresh.ledger, source)
    monkeypatch.setattr(controller, "now", lambda: fresh_time - timedelta(seconds=1))
    journal.add("cleanup")
    for name, identity in reversed(tuple(journal.ids.items())):
        journal.add("removing", name, identity)
        journal.add("removed", name, identity)
    journal.add("clean")
    plan, _ = live._continuation(fresh.ledger, source)
    assert plan.attempts == 1 and plan.total == 6356
    monkeypatch.setattr("builtins.input", lambda _: "authorize free-only C5 " + digest(plan))
    live.authorize(fresh.ledger, source)
    with pytest.raises(BoundaryError):
        run(fresh, 0, healthy(fresh))
    another, _ = isolated(root, pins, fresh_time, monkeypatch)
    with pytest.raises(BoundaryError):
        live.authorize(another.ledger, source)
    from agent.tests import test_recovery
    monkeypatch.setattr(test_recovery, "now", live.now)
    fresh.backend.finished = live.now() - timedelta(seconds=10)
    evidence = outage(fresh.backend)
    fresh.ledger.write("capture.json", evidence)
    wire[0].append(reply(response(evidence).text))
    report = run(fresh, 2, evidence)
    live.verify_outage(fresh.ledger, evidence, report)
    with pytest.raises(BoundaryError):
        run(fresh, 2, evidence)
    assert len(wire[1]) == 3 and not fresh.backend.dispatched
    old = live._directory(initial.ledger) / "context.json"
    old.write_bytes(old.read_bytes() + b" ")
    with pytest.raises(BoundaryError):
        live.verify_outage(fresh.ledger, evidence, report)


@pytest.mark.parametrize("fault", ["unknown", "invalid", "provider", "usage", "timeout", "missing"])
def test_no_replacement(lab, wire, fault):
    outcomes, requests = wire
    sample = healthy(lab)
    data = healthy_reply(lab, sample)
    if fault == "unknown":
        data["choices"][0]["message"]["content"] = data["choices"][0]["message"]["content"].replace(
            sample.http_ref, "ev_" + "a" * 16)
    if fault == "invalid":
        data["choices"][0]["message"]["content"] = "{}"
    if fault == "provider":
        data = httpx.Response(429, json={"error": {"message": "limit"}})
    if fault == "usage":
        data["usage"]["total_tokens"] = 999
    if fault == "missing":
        del data["usage"]
    if fault == "timeout":
        data = httpx.ReadTimeout("synthetic")
    outcomes.append(data)
    with pytest.raises(BoundaryError):
        run(lab, 0, sample)
    with pytest.raises(BoundaryError):
        run(lab, 0, sample)
    assert len(requests) == 1 and not lab.backend.dispatched
    assert storage._record(live._directory(lab.ledger) / "healthy.json", live.Receipt).outcome == "failed"


def test_missing_context_never_falls_back(lab, wire, monkeypatch):
    outcomes, requests = wire
    first = healthy(lab)
    outcomes.append(healthy_reply(lab, first))
    run(lab, 0, first)
    clock = live.now()
    monkeypatch.setattr(live, "now", lambda: clock + timedelta(seconds=66))

    async def retrieve(lookup):
        return context.Hit(pin=lookup.pin, status="unavailable", retrieved=0)

    monkeypatch.setattr(live.operational_rag, "_retrieve", retrieve)
    with pytest.raises(BoundaryError):
        run(lab, 1, healthy(lab))
    assert len(requests) == 1


def test_budget_guard(lab, wire, monkeypatch):
    monkeypatch.setattr(live, "LIMITS", (7287, 7593, 6356))
    # An altered limit must not validate the existing authorization.
    with pytest.raises(ValueError):
        run(lab, 0, healthy(lab))
    assert not wire[1]


def test_cancelled_before_send(lab, wire, monkeypatch):
    async def cancelled(*args):
        raise asyncio.CancelledError

    monkeypatch.setattr(live.single, "_execute", cancelled)
    with pytest.raises(asyncio.CancelledError):
        run(lab, 0, healthy(lab))
    receipt = storage._record(live._directory(lab.ledger) / "healthy.json", live.Receipt)
    assert receipt.outcome == "cancelled" and receipt.sends == 0 and not wire[1]
    with pytest.raises(BoundaryError):
        run(lab, 0, healthy(lab))


def test_pinned_approval_cannot_be_forged(lab, wire):
    path = lab.ledger.pins / (lab.ledger.lab.session + "-c5.sha256")
    path.write_text("0" * 64 + "\n")
    with pytest.raises(BoundaryError):
        run(lab, 0, healthy(lab))
    assert not wire[1]


def test_live_cannot_use_mock_binding(lab):
    evidence = outage(lab.backend)
    report = investigate(evidence)
    with pytest.raises(BoundaryError):
        live.verify_outage(lab.ledger, evidence, report)
    with pytest.raises(ValueError):
        investigator.Investigation.parse(report.model_copy(update={"provider": "groq", "wire_sends": 1}))
