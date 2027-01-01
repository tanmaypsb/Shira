"""C4 uses disposable owner files and fake action dispatches only."""

import asyncio
from datetime import UTC, datetime, timedelta
import json
import sys
from uuid import uuid4

import httpx
import pytest

from agent.baseline.contracts import BoundaryError, Incident, Window
from agent.contracts import Reply, Usage
from agent.offline import MockProvider, ReplayProvider, fingerprint
from agent.recovery import evidence as ev, investigator as inv, workflow as wf
from agent.recovery.protocol import Approval, Report, propose
from agent.recovery.storage import Ledger
from agent.tests.test_operational import Backend

SEC = timedelta(seconds=1)


def now():
    return datetime.now(UTC)


def lab():
    session = uuid4().hex
    resources = {k: ev.Resource(container=uuid4().hex * 2, image=uuid4().hex * 2) for k in ev.SERVICES}
    return ev.Lab(mode="owner_authorized_isolated_recovery", session=session, engine="isolated-lab-engine",
                  production_engine="production-engine", socket=f"unix:///run/user/1000/shira-c4-{session}.sock",
                  network="a" * 64, fixture=ev.EMPTY_ORDERS, issued=now() - 30 * SEC, expires=now() + 600 * SEC,
                  **resources)


def sample(status=502, body=b"[]", edit=None, start=None, *, owner=None):
    owner = owner or lab()
    backend = Backend("healthy")
    backend.status = status
    backend.start = int((start or now()).timestamp() * 1e9)
    trace = backend._trace()
    client = trace["batches"][0]["scopeSpans"][0]["spans"][1]
    client["attributes"].append({"key": "url.full", "value": {"stringValue": "http://orders:8000/orders"}})
    if status == 502:
        trace["batches"].pop()
        client["status"] = {"code": 2}
        client["attributes"] = [a for a in client["attributes"] if a["key"] != "http.response.status_code"]
        client["attributes"].append({"key": "error.type", "value": {"stringValue": "httpx.ConnectError"}})
    rows = [{"timestamp_ns": str(backend.start + 49_000_000), "line": backend.access()}]
    if edit:
        edit(trace, client, rows)
    scope = Incident(start=max(owner.issued, ev.timestamp(backend.start) - SEC), end=ev.timestamp(backend.start) + SEC,
                     incident_id=uuid4().hex, service="gateway", alert="review", method="GET", route="/orders")
    return ev.workload(lab=owner, scope=scope, status=status, body=body, trace_json=json.dumps(trace), access_rows=rows,
                       discovered_id=backend.trace_id)


class Fake:
    def __init__(self, lab):
        self.lab = lab
        self.finished = now() - 15 * SEC
        self.running = False
        self.dispatched = []
        self.changes = {}
        self.action = None
        self.request = 200
        self.body = b"[]"

    def snapshot(self, start):
        endpoint = None
        if self.lab.version != "c4-isolated-lab-v1":
            endpoint = ev.Endpoint(lab_sha256=ev.digest(self.lab), target=self.lab.orders, network=self.lab.network,
                                   endpoint_id="b" * 64, address="172.18.0.3", subnet="172.18.0.0/16")
        values = dict(lab_sha256=ev.digest(self.lab), target=self.lab.orders, network=self.lab.network,
                      state="running" if self.running else "exited", healthy=ev.PEERS,
                      readiness="healthy" if self.running else "connection_refused",
                      administration="unexpected", finished=self.finished, endpoint=endpoint,
                      start=start, end=start + timedelta(microseconds=1))
        return ev.Inspection(**(values | self.changes))

    async def inspect(self, lab):
        assert lab == self.lab
        result = self.snapshot(now())
        await asyncio.sleep(0)
        return result

    async def workload(self, lab):
        assert lab == self.lab
        if self.request != 200 and self.running:
            return None
        result = sample(200 if self.running else 502, self.body, owner=lab)
        await asyncio.sleep(0.06)
        return result

    async def start(self, lab):
        self.dispatched.append(lab.orders.container)
        self.running = True
        if self.action:
            return await self.action()
        return True


def outage(fake):
    request = sample(start=now() - 3 * SEC, owner=fake.lab)
    scope = Window(start=now() - 5 * SEC, end=now() - SEC)
    return ev.observe(fake.lab, scope, request, fake.snapshot(now() - 2 * SEC))


def response(evidence, **edit):
    projection = inv.project(evidence)
    answer = dict(symptom=502, symptom_ref=projection.http_ref, cause=ev.FAMILY,
                  client_ref=projection.client_ref, readiness_ref=projection.readiness_ref,
                  state_ref=projection.state_ref, stop_reason="unknown")
    return Reply(finish="stop", text=json.dumps(answer | edit),
                 usage=Usage(prompt=100, completion=50, reasoning=25, total=150))


def investigate(evidence, reply=None):
    return asyncio.run(inv.investigate(evidence, MockProvider(reply or response(evidence))))


def pin(ledger, name, value):
    path = ledger.pins / f"{ledger.lab.session}-{name}.sha256"
    with path.open("x") as stream:
        path.chmod(0o600)
        stream.write(value + "\n")


def owner_file(path, data):
    path.write_bytes(data)
    path.chmod(0o600)


def provision(tmp_path, *, endpoint_mode=False):
    root, pins = tmp_path / "registry", tmp_path / "pins"
    lab_record = lab()
    if endpoint_mode:
        lab_record = ev.Lab.parse(lab_record.model_copy(update={"version": "c4-isolated-lab-v3"}))
    for path in (root, pins, root / lab_record.session):
        path.mkdir(mode=0o700)
    owner_file(root / lab_record.session / "lab.json", ev.canonical(lab_record))
    owner_file(pins / f"{lab_record.session}-lab.sha256", (ev.digest(lab_record) + "\n").encode())
    ledger = Ledger(root, pins, lab_record.session)
    fake = Fake(lab_record)
    if endpoint_mode:
        fake.changes = {"readiness": "removed_endpoint_timeout"}
    return wf.Workflow(ledger, fake)


def setup(tmp_path, monkeypatch, *, approved=True, endpoint_mode=False):
    flow = provision(tmp_path, endpoint_mode=endpoint_mode)
    ledger = flow.ledger
    evidence = asyncio.run(flow.collect())
    report = investigate(evidence)
    pin(ledger, "report", ev.digest(report))
    case = flow.propose(evidence, report)
    if approved:
        approve(flow, case, monkeypatch)
    return flow, case


def approve(flow, case, monkeypatch):
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _: f"approve {ev.ACTION} {ev.digest(case.proposal)}")
    pin(flow.ledger, "approval", flow.approve())


def test_real_worker_and_exact_replay(tmp_path, monkeypatch):
    evidence = outage(Fake(lab()))
    submitted = []
    run = inv.subprocess.run

    def capture(*args, **kwargs):
        submitted.append(kwargs["input"])
        assert kwargs["env"] == {}
        return run(*args, **kwargs)

    monkeypatch.setattr(inv.subprocess, "run", capture)
    report = investigate(evidence)
    assert report.charged == 150 and report.attempts == 1 and report.wire_sends == 0
    assert report.isolation == "verified" and report.answer.stop_reason == "unknown"
    assert json.loads(submitted[0]) == report.projection.model_dump()
    for private in (evidence.incident, evidence.lab.session, evidence.lab.orders.container,
                    evidence.request.trace, ev.digest(evidence), evidence.lab.socket):
        assert private.encode() not in submitted[0]
    request = report.projection.request()
    assert not request.tools and fingerprint(request) == report.request_sha256
    path = tmp_path / "replay"
    path.write_text(json.dumps({"version": 1, "entries": [
        {"request_sha256": report.request_sha256, "reply": response(evidence).model_dump()}]}))
    replay = asyncio.run(inv.investigate(evidence, ReplayProvider(path)))
    assert replay.answer == report.answer and replay.provider == "replay"
    with pytest.raises(BoundaryError):
        asyncio.run(inv.investigate(outage(Fake(lab())), ReplayProvider(path)))


@pytest.mark.parametrize("changes", [
    {"symptom_ref": "ev_" + "0" * 16}, {"client_ref": "ctx_" + "1" * 16},
    {"state_ref": None}, {"stop_reason": "database_connection_failure"}, {"action": ev.ACTION},
    {"target": "inventory"}, {"cause": "application_exception"}, {"symptom": 500}, {"cause": "inconclusive"},
])
def test_unsupported_answers(changes):
    evidence = outage(Fake(lab()))
    with pytest.raises(BoundaryError):
        investigate(evidence, response(evidence, **changes))


def test_inconclusive_no_eligibility():
    evidence = outage(Fake(lab()))
    reply = response(evidence, cause="inconclusive", client_ref=None, state_ref=None, readiness_ref=None)
    report = investigate(evidence, reply)
    with pytest.raises(ValueError):
        propose(evidence.lab, evidence, report, ev.digest(report), now())


@pytest.mark.parametrize("change", [
    lambda t, c, r: c.update(parentSpanId="0" * 16),
    lambda t, c, r: c["attributes"][-2]["value"].update(stringValue="http://payments:8000/orders"),
    lambda t, c, r: c["attributes"][-1]["value"].update(stringValue="TimeoutError"),
    lambda t, c, r: c.update(status={"code": 1}),
    lambda t, c, r: r[0].update(line=r[0]["line"].replace("8010", "8001")),
    lambda t, c, r: r[0].update(timestamp_ns="0"),
    lambda t, c, r: r.append(r[0]),
    lambda t, c, r: c.update(traceId="1" * 32),
    lambda t, c, r: c["attributes"].append(c["attributes"][0]),
])
def test_invalid_http_chain(change):
    with pytest.raises(BoundaryError):
        sample(edit=change)


@pytest.mark.parametrize("change", [
    {"state": "running"}, {"readiness": "healthy"}, {"healthy": ("gateway", "inventory", "payments")},
    {"administration": "disabled"}, {"administration": "unknown"}, {"network": "b" * 64},
    {"finished": "future"}, {"lab_sha256": "a" * 64},
])
def test_outage_requires_independent_stopped_state(change):
    fake = Fake(lab())
    fake.changes = {"finished": now() + SEC} if change.get("finished") == "future" else change
    with pytest.raises(ValueError):
        outage(fake)


def test_no_healthy_or_500_incident():
    evidence = outage(Fake(lab()))
    with pytest.raises(ValueError):
        ev.Outage.parse(evidence.model_copy(update={"request": sample(200, start=evidence.request.start)}))
    with pytest.raises(BoundaryError):
        sample(500)


def test_synthetic_recovery_and_restart(tmp_path, monkeypatch):
    flow, case = setup(tmp_path, monkeypatch)
    result = asyncio.run(flow.execute())
    assert result.state == "recovered" and result.verification == "verified"
    assert result.data_integrity == "unchanged" and result.dispatch == "acknowledged"
    assert result.attempts == 1 and len(result.citations) == 2
    assert case.proposal.lab.orders.container not in result.model_dump_json()
    assert flow.backend.dispatched == [case.proposal.lab.orders.container]
    ledger = flow.ledger
    reopened = wf.Workflow(Ledger(ledger.root, ledger.pins, ledger.lab.session), flow.backend)
    assert reopened.inspect()[1] == result
    with pytest.raises(BoundaryError):
        asyncio.run(reopened.execute())
    assert len(flow.backend.dispatched) == 1


def test_recovery_binds_new_endpoint_across_fresh_workload(tmp_path, monkeypatch):
    flow, case = setup(tmp_path, monkeypatch, endpoint_mode=True)
    assert case.evidence.version == "c4-outage-v3"
    previous = case.evidence.inspection.endpoint
    projection = case.investigation.projection
    assert projection.readiness == "removed_endpoint_timeout"
    assert previous.address not in projection.model_dump_json()
    assert previous.endpoint_id not in projection.model_dump_json()

    async def reassigned():
        flow.backend.changes = {"endpoint": previous.model_copy(
            update={"endpoint_id": "c" * 64, "address": "172.18.0.23"})}
        return True

    flow.backend.action = reassigned
    result = asyncio.run(flow.execute())
    flow.verify_report(result)
    assert result.state == "recovered" and result.attempts == 1


def test_changed_endpoint_before_dispatch_is_denied(tmp_path, monkeypatch):
    flow, case = setup(tmp_path, monkeypatch, endpoint_mode=True)
    flow.backend.changes["endpoint"] = case.evidence.inspection.endpoint.model_copy(
        update={"address": "172.18.0.24"})
    assert asyncio.run(flow.execute()).state == "rejected"
    assert not flow.backend.dispatched


def test_removed_endpoint_transport_variation_across_capture_and_preflight(tmp_path, monkeypatch):
    original = Fake.inspect
    observations = []

    async def inspect(self, owner):
        if self.running:
            self.changes.pop("readiness", None)
        else:
            self.changes["readiness"] = ("removed_endpoint_timeout" if not observations
                                         else "removed_endpoint_unreachable")
            observations.append(self.changes["readiness"])
        return await original(self, owner)

    monkeypatch.setattr(Fake, "inspect", inspect)
    flow, case = setup(tmp_path, monkeypatch, endpoint_mode=True)
    assert case.evidence.inspection.readiness == "removed_endpoint_unreachable"
    flow.backend.changes = {}
    result = asyncio.run(flow.execute())
    assert result.state == "recovered" and len(flow.backend.dispatched) == 1
    assert observations == ["removed_endpoint_timeout", "removed_endpoint_unreachable",
                            "removed_endpoint_unreachable"]


def test_approval_is_explicit_and_revocable(tmp_path, monkeypatch):
    flow, case = setup(tmp_path, monkeypatch, approved=False)
    with pytest.raises(BoundaryError):
        asyncio.run(flow.execute())
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _: "yes")
    with pytest.raises(BoundaryError):
        flow.approve()
    approve(flow, case, monkeypatch)
    flow.revoke()
    assert flow.inspect()[1].state == "revoked"
    with pytest.raises(BoundaryError):
        asyncio.run(flow.execute())
    assert not flow.backend.dispatched


@pytest.mark.parametrize("component", ["lab", "report", "approval"])
def test_wrong_independent_pin(tmp_path, monkeypatch, component):
    flow, _ = setup(tmp_path, monkeypatch)
    path = flow.ledger.pins / f"{flow.ledger.lab.session}-{component}.sha256"
    owner_file(path, b"0" * 64 + b"\n")
    with pytest.raises(BoundaryError):
        asyncio.run(flow.execute())
    assert not flow.backend.dispatched


@pytest.mark.parametrize("name", ["approval.json", "case.json", "01.json"])
def test_tampered_record(tmp_path, monkeypatch, name):
    flow, case = setup(tmp_path, monkeypatch)
    path = flow.ledger.path / name
    original = path.read_bytes()
    owner_file(path, original.replace(case.proposal.lab.orders.container.encode(), b"a" * 64))
    with pytest.raises(BoundaryError):
        asyncio.run(flow.execute())
    assert not flow.backend.dispatched


def test_expired(tmp_path, monkeypatch):
    flow, case = setup(tmp_path, monkeypatch)
    monkeypatch.setattr(wf, "_now", lambda: case.proposal.expires)
    assert asyncio.run(flow.execute()).state == "expired"
    assert not flow.backend.dispatched


@pytest.mark.parametrize("change", [
    {"state": "running"}, {"network": "c" * 64}, {"readiness": "healthy"}, {"administration": "disabled"},
    {"target": ev.Resource(container="1" * 64, image="2" * 64)}, {"healthy": ()},
])
def test_pre_dispatch_change(tmp_path, monkeypatch, change):
    flow, _ = setup(tmp_path, monkeypatch)
    flow.backend.changes = change
    assert asyncio.run(flow.execute()).state == "rejected"
    assert not flow.backend.dispatched


def test_concurrent_executors(tmp_path, monkeypatch):
    flow, _ = setup(tmp_path, monkeypatch)

    async def both():
        return await asyncio.gather(flow.execute(), flow.execute(), return_exceptions=True)

    results = asyncio.run(both())
    assert sum(isinstance(r, BlockingIOError) for r in results) == 1
    assert sum(isinstance(r, Report) and r.state == "recovered" for r in results) == 1
    assert len(flow.backend.dispatched) == 1


def test_lost_acknowledgement_and_reconciliation(tmp_path, monkeypatch):
    flow, _ = setup(tmp_path, monkeypatch)

    async def lost():
        raise OSError("private")

    flow.backend.action = lost
    result = asyncio.run(flow.execute())
    assert result.state == "uncertain" and result.dispatch == "uncertain"
    rec = asyncio.run(flow.reconcile())
    assert rec.observed == "independently_recovered" and rec.attribution == "unknown"
    assert flow.inspect()[1].state == "uncertain"
    with pytest.raises(BoundaryError):
        asyncio.run(flow.execute())
    assert len(flow.backend.dispatched) == 1


@pytest.mark.parametrize("failure", ["readiness", "http", "missing_evidence", "data_integrity"])
def test_acknowledgement_is_not_recovery(tmp_path, monkeypatch, failure):
    flow, _ = setup(tmp_path, monkeypatch)

    async def update():
        if failure == "readiness":
            flow.backend.changes["readiness"] = "failed"
        if failure == "http":
            flow.backend.request = 500
        if failure == "missing_evidence":
            flow.backend.workload = lambda lab: None
        if failure == "data_integrity":
            flow.backend.body = json.dumps(ev.FIXTURE).encode()
        return True

    flow.backend.action = update
    result = asyncio.run(flow.execute())
    assert result.dispatch == "acknowledged" and result.escalation == failure
    assert result.verification != "verified" and not result.citations
    with pytest.raises(ValueError):
        Report.parse(result.model_copy(update={"state": "recovered"}))
    assert len(flow.backend.dispatched) == 1


def test_collection_and_report_binding(tmp_path, monkeypatch):
    flow, case = setup(tmp_path, monkeypatch, approved=False)
    evidence = outage(flow.backend)
    assert evidence.request.status == 502
    assert flow.inspect()[1].state == "proposed"
    with pytest.raises(BoundaryError):
        asyncio.run(flow.collect())
    for original, report in ((evidence, case.investigation), (case.evidence, case.investigation.model_copy(
            update={"provider": "replay"})), (None, case.investigation)):
        with pytest.raises(ValueError):
            propose(flow.ledger.lab, original, report, case.proposal.report_sha256, now())
    with pytest.raises(ValueError):
        propose(flow.ledger.lab, case.evidence, case.investigation, case.proposal.report_sha256, case.proposal.expires)
    assert not flow.backend.dispatched


def test_change_of_lab_or_approval(tmp_path, monkeypatch):
    flow, case = setup(tmp_path, monkeypatch)
    p = case.proposal
    approval = flow.ledger.read("approval.json", Approval)
    for change in ({"target": "d" * 64}, {"proposal_sha256": "a" * 64},
                   {"issued": p.created - SEC}, {"expires": p.expires + SEC}):
        with pytest.raises(ValueError):
            Approval.parse(approval.model_copy(update=change)).bind(p)
    with pytest.raises(ValueError):
        ev.Lab.parse(p.lab.model_copy(update={"engine": p.lab.production_engine}))
    with pytest.raises(ValueError):
        ev.Lab.parse(p.lab.model_copy(update={"socket": "unix:///var/run/docker.sock"}))
    assert not flow.backend.dispatched


def test_expiry_after_claim(tmp_path, monkeypatch):
    flow, case = setup(tmp_path, monkeypatch)
    inspect = flow.backend.inspect

    async def late(lab):
        result = await inspect(lab)
        monkeypatch.setattr(wf, "_now", lambda: case.proposal.expires)
        return result

    flow.backend.inspect = late
    result = asyncio.run(flow.execute())
    assert result.state == "expired" and result.claimed and not result.attempts
    assert not flow.backend.dispatched


@pytest.mark.parametrize("step", ["claim", "before_send", "after_send"])
def test_interrupted_persistence(tmp_path, monkeypatch, step):
    flow, _ = setup(tmp_path, monkeypatch)
    ledger = flow.ledger
    original = ledger.write

    def interrupted(name, entry):
        if name == {"claim": "02.json", "before_send": "03.json", "after_send": "04.json"}[step]:
            raise SystemExit
        original(name, entry)

    monkeypatch.setattr(ledger, "write", interrupted)
    with pytest.raises(SystemExit):
        asyncio.run(flow.execute())
    assert ledger.claim.is_file()
    reopened = wf.Workflow(Ledger(ledger.root, ledger.pins, ledger.lab.session), flow.backend)
    with pytest.raises((BoundaryError, FileExistsError)):
        asyncio.run(reopened.execute())
    assert len(flow.backend.dispatched) == int(step == "after_send")
    rec = asyncio.run(reopened.reconcile())
    assert rec.observed == ("independently_recovered" if step == "after_send" else "stopped")


@pytest.mark.parametrize("stage", ["preflight", "dispatch", "verification"])
@pytest.mark.parametrize("cancel", [True, False])
def test_deadlines_and_cancellation(tmp_path, monkeypatch, stage, cancel):
    flow, _ = setup(tmp_path, monkeypatch)

    async def hang(*args):
        if cancel:
            raise asyncio.CancelledError
        await asyncio.Event().wait()

    monkeypatch.setattr(wf, "PRECHECK_SECONDS", 0.01)
    monkeypatch.setattr(wf, "ACTION_SECONDS", 0.01)
    monkeypatch.setattr(wf, "VERIFY_SECONDS", 0.01)
    if stage == "preflight":
        flow.backend.inspect = hang
    elif stage == "dispatch":
        flow.backend.action = hang
    else:
        flow.backend.workload = hang
    if cancel:
        with pytest.raises(asyncio.CancelledError):
            asyncio.run(flow.execute())
    else:
        asyncio.run(flow.execute())
    result = flow.inspect()[1]
    assert result.state == {"preflight": "rejected", "dispatch": "uncertain", "verification": "unverified"}[stage]
    assert len(flow.backend.dispatched) == int(stage != "preflight")
    with pytest.raises(BoundaryError):
        asyncio.run(flow.execute())


def test_unsafe_records_block_execution(tmp_path, monkeypatch):
    flow, _ = setup(tmp_path, monkeypatch)
    path = flow.ledger.path / "approval.json"
    path.chmod(0o644)
    with pytest.raises(BoundaryError):
        asyncio.run(flow.execute())
    path.chmod(0o600)
    moved = path.with_suffix(".copy")
    path.rename(moved)
    path.symlink_to(moved)
    with pytest.raises(BoundaryError):
        asyncio.run(flow.execute())
    assert not flow.backend.dispatched


def test_report_consistency_and_journal_binding(tmp_path, monkeypatch):
    flow, _ = setup(tmp_path, monkeypatch)
    result = asyncio.run(flow.execute())
    assert result.backend == "synthetic"
    flow.verify_report(result)
    with pytest.raises(BoundaryError):
        flow.verify_report(result.model_copy(update={"citations": result.citations[::-1]}))
    for change in ({"attempts": 0}, {"claimed": False}, {"approval": "none"}, {"citations": ()},
                   {"data_integrity": "unknown"}, {"verification": "failed"}, {"dispatch": "uncertain"}):
        with pytest.raises(ValueError):
            Report.parse(result.model_copy(update=change))
    path = flow.ledger.path / "06.json"
    owner_file(path, path.read_bytes().replace(ev.EMPTY_ORDERS.encode(), b"0" * 64))
    with pytest.raises(BoundaryError):
        flow.inspect()
    assert len(flow.backend.dispatched) == 1


def test_negative_control_claim_replay(tmp_path, monkeypatch):
    flow, _ = setup(tmp_path, monkeypatch)
    assert asyncio.run(flow.execute()).state == "recovered"
    for path in flow.ledger.path.glob("0[2-9].json"):
        path.unlink()
    with pytest.raises(BoundaryError):
        asyncio.run(flow.execute())
    assert len(flow.backend.dispatched) == 1


def test_negative_control_stale_post_action_evidence(tmp_path, monkeypatch):
    flow, case = setup(tmp_path, monkeypatch)

    async def stale(lab):
        return sample(200, start=case.evidence.request.start, owner=lab)

    flow.backend.workload = stale
    result = asyncio.run(flow.execute())
    assert result.state == "unverified" and not result.citations


def test_denial_and_no_implicit_approval(tmp_path, monkeypatch):
    flow, case = setup(tmp_path, monkeypatch, approved=False)
    report = Report.denied(case.proposal.incident, "rejected")
    assert report.state == "denied" and not report.attempts
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    with pytest.raises(BoundaryError):
        flow.approve()
    assert not flow.backend.dispatched


def test_owner_bound_engine_request_with_mock_transport(tmp_path, monkeypatch):
    from agent.recovery import controller, docker

    original, case = setup(tmp_path, monkeypatch, approved=False)
    ledger = original.ledger
    # No socket or network transport is opened. Exercise the real dispatch guard and request builder.
    monkeypatch.setattr(Ledger, "local", classmethod(lambda cls, session: ledger))
    monkeypatch.setattr(docker, "_socket", lambda endpoint: tmp_path)
    monkeypatch.setattr(controller, "verify_stop", lambda lab: original.backend.snapshot(case.evidence.start - SEC))
    calls = []

    def handle(request):
        calls.append((request.method, request.url.path, request.url.query, request.content))
        return httpx.Response(204)

    engine = docker._Docker(ledger.lab)
    monkeypatch.setattr(engine, "_engine", lambda lab: httpx.AsyncClient(
        base_url="http://localhost", transport=httpx.MockTransport(handle), trust_env=False))
    monkeypatch.setattr(engine, "inspect", original.backend.inspect)
    flow = wf.Workflow(ledger, engine)
    with pytest.raises(BoundaryError):
        flow.inspect()  # Synthetic history cannot be relabeled as Docker.
    for name in ("00.json", "case.json"):
        (ledger.path / name).unlink()
    case = flow.propose(case.evidence, case.investigation)
    approve(flow, case, monkeypatch)
    result = asyncio.run(flow.execute())
    assert calls == [("POST", "/containers/" + ledger.lab.orders.container + "/start", b"", b"")]
    assert result.backend == "isolated_docker" and result.verification == "failed"
    with pytest.raises(BoundaryError):
        asyncio.run(flow.execute())
    wire = ledger.root / ("wire-" + ledger.lab.orders.container + ".json")
    wire.unlink()
    with pytest.raises(BoundaryError):
        flow.inspect()
    assert len(calls) == 1


def test_engine_ownership_and_identity():
    from agent.recovery.docker import _identity

    owner = lab()
    network = owner.project + "_lab"
    labels = {"com.docker.compose.project": owner.project, "com.docker.compose.service": "orders",
              "shira.c4.session": owner.session, "shira.c4.administration": "enabled"}
    obj = dict(Id=owner.orders.container, Image="sha256:" + owner.orders.image, Config={"Labels": labels},
               HostConfig={"NetworkMode": network, "Privileged": False, "PortBindings": {}},
               NetworkSettings={"Networks": {network: {"NetworkID": owner.network, "Aliases": ["orders"]}}},
               Mounts=[], State={"Paused": False, "Restarting": False, "Dead": False})
    assert _identity(owner, "orders", obj) == obj["State"]
    for change in ({"Id": "orders"}, {"Image": "sha256:" + "0" * 64}, {"Mounts": [{}]},
                   {"Config": {"Labels": labels | {"shira.c4.administration": "disabled"}}},
                   {"NetworkSettings": {"Networks": {network: {"NetworkID": "f" * 64, "Aliases": ["orders"]}}}}):
        with pytest.raises(BoundaryError):
            _identity(owner, "orders", obj | change)


@pytest.mark.parametrize("outcome", ["stopped", "running_unverified", "identity_changed", "inaccessible", "unknown"])
def test_reconcile_does_not_dispatch(tmp_path, monkeypatch, outcome):
    flow, _ = setup(tmp_path, monkeypatch)

    async def lost():
        return False

    flow.backend.action = lost
    assert asyncio.run(flow.execute()).state == "uncertain"
    if outcome == "stopped":
        flow.backend.running = False
    elif outcome == "running_unverified":
        flow.backend.request = 500
    else:
        async def error(lab):
            raise {"identity_changed": wf.IdentityChanged, "inaccessible": OSError, "unknown": ValueError}[outcome]

        flow.backend.inspect = error
    result = asyncio.run(flow.reconcile())
    assert result.observed == outcome and result.attribution == "unknown"
    assert len(flow.backend.dispatched) == 1
