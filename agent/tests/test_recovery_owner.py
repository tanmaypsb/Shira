"""Exercise the owner sequence with disposable records and a simulated terminal."""

import asyncio
import sys
from time import monotonic, sleep
from uuid import uuid4

import pytest

from agent.baseline.contracts import BoundaryError
from agent.recovery import owner, storage
from agent.recovery.evidence import ACTION, digest
from agent.tests.test_recovery import investigate, provision


def exercise(tmp_path, monkeypatch, fault=None):
    flow = provision(tmp_path, endpoint_mode=True)
    ledger = flow.ledger
    session = ledger.lab.session
    report_path = ledger.root / f"investigation-{session}.json"
    approval_path = ledger.path / "approval.json"
    pin_path = ledger.pins / f"{session}-approval.sha256"
    timing = {}
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)

    def host(path, deadline):
        assert monotonic() < deadline
        if path == report_path:
            if fault == "missing_report":
                raise TimeoutError
            evidence = asyncio.run(flow.collect())
            report = investigate(evidence)
            storage._write(path, report)
            if fault == "tampered_report":
                path.write_bytes(path.read_bytes() + b" ")
            if fault == "symlink":
                other = tmp_path / "other"
                path.rename(other)
                path.symlink_to(other)
            timing["start"] = monotonic()
        else:
            assert path == ledger.path / "00.json"
            if fault == "missing_proposal":
                raise TimeoutError
            case = flow.propose(ledger.read("capture.json", owner.Outage),
                                storage._record(report_path, owner.Investigation))
            if fault == "tampered_proposal":
                target = ledger.path / "case.json"
                target.write_bytes(target.read_bytes().replace(b"eligible_lab_only", b"other"))
            if fault == "expired":
                monkeypatch.setattr(owner, "now", lambda: case.proposal.expires)
            if fault == "conflict":
                pin_path.write_text("0" * 64 + "\n")
                pin_path.chmod(0o600)

    def terminal(prompt):
        case, _, _ = flow._load()
        phrase = f"approve {ACTION} {digest(case.proposal)}"
        assert phrase in prompt
        start = monotonic()
        sleep(0.05)
        timing["response"] = monotonic() - start
        return "yes" if fault == "phrase" else phrase

    approve = flow.approve

    def after_approval():
        value = approve()
        if fault == "expired_between":
            monkeypatch.setattr(owner, "now", lambda: storage._record(approval_path, owner.Approval).expires)
        if fault == "tampered_approval":
            approval_path.write_bytes(approval_path.read_bytes() + b" ")
        if fault == "revoked":
            flow.revoke()
        if fault == "interrupted":
            def interrupted(*args, **kwargs):
                raise OSError("Interrupted pin publication")
            monkeypatch.setattr(storage.os, "link", interrupted)
        return "0" * 64 if fault == "digest" else value

    monkeypatch.setattr(owner, "_wait", host)
    monkeypatch.setattr("builtins.input", terminal)
    monkeypatch.setattr(flow, "approve", after_approval)
    if fault == "existing":
        pin_path.write_text("0" * 64 + "\n")
        pin_path.chmod(0o600)
    if fault == "wrong_session":
        monkeypatch.setattr(owner, "_wait", lambda *_: storage.Ledger(ledger.root, ledger.pins, uuid4().hex))
    if fault:
        with pytest.raises((BoundaryError, OSError, ValueError)):
            owner.run(ledger, lambda _: flow)
        with pytest.raises((BoundaryError, OSError, ValueError)):
            asyncio.run(flow.execute())
        assert not flow.backend.dispatched and not ledger.claim.exists()
        if fault in ("conflict", "existing"):
            assert pin_path.read_text() == "0" * 64 + "\n"
        return
    owner.run(ledger, lambda _: flow)
    elapsed = monotonic() - timing["start"]
    print(f"Owner processing {elapsed - timing['response']:.4f}s, simulated response {timing['response']:.4f}s")
    case, approval, entries = flow._load()
    assert entries[-1].state == "approved" and not flow.backend.dispatched
    ledger.pin("report", digest(case.investigation))
    ledger.pin("approval", digest(approval))
    return flow


def test_sequence_and_duplicate(tmp_path, monkeypatch):
    flow = exercise(tmp_path, monkeypatch)

    async def running():
        flow.backend.changes = {}
        return True

    flow.backend.action = running
    assert asyncio.run(flow.execute()).state == "recovered"
    with pytest.raises(BoundaryError):
        asyncio.run(flow.execute())
    assert len(flow.backend.dispatched) == 1


@pytest.mark.parametrize("fault", ["wrong_session", "missing_report", "tampered_report", "symlink",
                                  "missing_proposal", "tampered_proposal", "phrase", "expired",
                                  "expired_between", "tampered_approval", "digest", "revoked",
                                  "existing", "conflict", "interrupted"])
def test_no_dispatch(tmp_path, monkeypatch, fault):
    exercise(tmp_path, monkeypatch, fault)
