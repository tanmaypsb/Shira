"""One isolated lab, one proposal, one durable claim. No resumption or retries."""

import asyncio
from datetime import UTC, datetime, timedelta
from hashlib import sha256
import sys
from typing import Literal
from uuid import uuid4

from pydantic import AwareDatetime, model_validator

from agent.baseline.contracts import BoundaryError, Digest, IncidentId, Record, Window
from .evidence import ACTION, FAMILY, Inspection, Outage, Workload, digest, observe, require, utc
from .protocol import Approval, Case, Entry, Proof, Report, TRANSITIONS, propose
from .storage import Ledger, _record

PRECHECK_SECONDS = 10
ACTION_SECONDS = 10
VERIFY_SECONDS = 30
FAILURES = {
    "expired": {"expired"}, "revoked": {"revoked"}, "rejected": {"preflight", "cancelled"},
    "uncertain": {"lost_acknowledgement", "cancelled"},
    "unverified": {"missing_evidence", "verification_timeout", "identity", "cancelled"},
    "recovery_failed": {"readiness", "http", "data_integrity"},
}


def _now():
    return datetime.now(UTC)


def _entry(case, previous, state, at, approval, execution, reason=None, proof=None, *, backend):
    p = case.proposal
    utc(at)
    if previous:
        require(state in TRANSITIONS.get(previous.state, ()) and previous.at <= at)
    else:
        require(state == "proposed" and at == p.created)
    require(reason in FAILURES.get(state, {None}) and (proof is not None) == (state == "recovered"))
    if state == "approved":
        require(approval.issued == at)
    if state in ("approved", "claimed", "dispatching", "revoked"):
        require(approval.issued <= at < approval.expires)
    if state == "expired":
        require(at >= (approval.expires if approval else p.expires))
    if state == "claimed":
        require(execution is not None)
    elif previous:
        require(execution == previous.execution)
    if proof:
        proof.verify(case, previous.at, at)
    return Entry(backend=backend, state=state, at=at, previous=digest(previous) if previous else None,
                 proposal=digest(p), approval=digest(approval) if approval else None,
                 incident=p.incident, target=p.lab.orders.container, action=ACTION, execution=execution,
                 reason=reason, proof=proof)


def _report(case, entries):
    first, last = entries[0], entries[-1]
    p, state = case.proposal, last.state
    states = {entry.state for entry in entries}
    approved = "approved" if last.approval else "none"
    if state in ("expired", "revoked"):
        approved = state
    ack = "action_acknowledged" in states
    attempts = int("dispatching" in states)
    verification = "not_run"
    if ack:
        verification = {"recovered": "verified", "recovery_failed": "failed"}.get(state, "unverified")
    data = "unchanged" if last.proof else "changed" if last.reason == "data_integrity" else "unknown"
    citations = (last.proof.request.http_ref, last.proof.request.client_ref) if last.proof else ()
    return Report(backend=first.backend, incident=p.incident, investigation=FAMILY,
                  eligibility=p.eligibility, proposal=p.proposal_id,
                  target_ref="ev_" + sha256((p.proposal_id + last.target).encode()).hexdigest()[:16],
                  action=p.action, state=state, approval=approved, claimed=last.execution is not None,
                  dispatch="acknowledged" if ack else "uncertain" if attempts else "none", attempts=attempts,
                  verification=verification, data_integrity=data, citations=citations, escalation=last.reason,
                  elapsed_ms=(last.at - first.at).total_seconds() * 1000)


class Reconciliation(Record):
    version: Literal["c4-reconciliation-v1"] = "c4-reconciliation-v1"
    execution: IncidentId
    entry: Digest
    at: AwareDatetime
    observed: Literal["stopped", "running_unverified", "independently_recovered", "identity_changed",
                      "inaccessible", "unknown"]
    attribution: Literal["unknown"] = "unknown"
    escalation: Literal["owner_review_required"] = "owner_review_required"
    proof: Proof | None

    @model_validator(mode="after")
    def check(self):
        utc(self.at)
        require((self.observed == "independently_recovered") == (self.proof is not None))
        return self


class Workflow:
    def __init__(self, ledger: Ledger, backend):
        from .docker import _Docker

        self.ledger = ledger
        self.backend = backend
        self.mode = "isolated_docker" if isinstance(backend, _Docker) else "synthetic"
        if self.mode == "isolated_docker":
            local = Ledger.local(ledger.lab.session)
            require(ledger.root == local.root and ledger.pins == local.pins and local.lab == ledger.lab)

    @classmethod
    def local(cls, session):
        from .controller import verify_stop
        from .docker import _Docker

        ledger = Ledger.local(session)
        stopped = verify_stop(ledger.lab)
        return cls(ledger, _Docker(ledger.lab, prior=stopped.endpoint))

    async def collect(self):
        """Collect a new outage under the pinned lab scope. No action is authorized here."""
        l = self.ledger
        with l.lock():
            require({path.name for path in l.path.iterdir()} == {"lab.json"})
            require(not l.claim.exists() and not l.claim.is_symlink())
            start = _now()
            require(l.lab.issued <= start < l.lab.expires)
            if self.mode == "isolated_docker":
                from .controller import verify_stop

                stopped = verify_stop(l.lab)
                require(stopped.end <= start)
            async with asyncio.timeout(40):
                before = Inspection.parse(await self.backend.inspect(l.lab))
                before.bind(l.lab)
                require(before.stopped())
                if self.mode == "isolated_docker":
                    require(before.same_stop(stopped))
                request = Workload.parse(await self.backend.workload(l.lab))
                after = Inspection.parse(await self.backend.inspect(l.lab))
                require(before.same_stop(after)
                        and start <= before.start < before.end < request.start)
                evidence = observe(l.lab, Window(start=start, end=_now()), request, after)
                l.write("capture.json", evidence)
                return evidence

    def _load(self):
        """Rebuild the entire state from the immutable records and independent pins."""
        from agent.operational_live import verify_outage

        l = self.ledger
        case = l.read("case.json", Case)
        require(case.proposal.lab == l.lab and case.evidence == l.read("capture.json", Outage))
        verify_outage(l, case.evidence, case.investigation)
        l.pin("report", digest(case.investigation))
        files = {path.name for path in l.path.iterdir()}
        expected = {"lab.json", "capture.json", "case.json"}
        approval = None
        if "approval.json" in files:
            approval = l.read("approval.json", Approval)
            approval.bind(case.proposal)
            expected.add("approval.json")
        entries = []
        previous = None
        active = None
        for i in range(10):
            name = f"{i:02d}.json"
            if name not in files:
                break
            event = l.read(name, Entry)
            if event.state == "approved":
                require(approval is not None)
                active = approval
            require(event == _entry(case, previous, event.state, event.at, active, event.execution,
                                    event.reason, event.proof, backend=self.mode))
            if event.state == "claimed":
                require(_record(l.claim, Entry) == event)
            expected.add(name)
            entries.append(event)
            previous = event
        require(entries and active == approval)
        if previous.state == "approved" and (l.claim.exists() or l.claim.is_symlink()):
            # The global claim is authoritative even if the process died before its journal copy.
            claim = _record(l.claim, Entry)
            require(claim == _entry(case, previous, "claimed", claim.at, approval, claim.execution,
                                    backend=self.mode))
            entries.append(claim)
            previous = claim
        if previous.execution:
            l.pin("approval", digest(approval))
        if self.mode == "isolated_docker":
            wire = l.root / ("wire-" + l.lab.orders.container + ".json")
            dispatched = next((event for event in entries if event.state == "dispatching"), None)
            if wire.exists() or wire.is_symlink():
                require(dispatched is not None and _record(wire, Entry) == dispatched)
            elif any(event.state == "action_acknowledged" for event in entries):
                raise BoundaryError("Missing dispatch record")
        if "reconciliation.json" in files:
            rec = l.read("reconciliation.json", Reconciliation)
            require(rec.entry == digest(previous) and rec.execution == previous.execution
                    and rec.at >= previous.at and previous.state in (
                        "claimed", "dispatching", "uncertain", "action_acknowledged", "verifying", "unverified"))
            if rec.proof:
                rec.proof.verify(case, previous.at, rec.at)
            expected.add("reconciliation.json")
        require(files == expected)
        return case, approval, entries

    def _append(self, case, approval, entries, state, *, reason=None, proof=None, at=None):
        previous = entries[-1] if entries else None
        execution = uuid4().hex if state == "claimed" else previous.execution if previous else None
        event = _entry(case, previous, state, at or _now(), approval, execution, reason, proof, backend=self.mode)
        if state == "claimed":
            self.ledger.reserve(event)
        self.ledger.write(f"{len(entries):02d}.json", event)
        entries.append(event)

    def propose(self, evidence, investigation):
        from agent.operational_live import verify_outage

        l = self.ledger
        with l.lock():
            require({path.name for path in l.path.iterdir()} == {"lab.json", "capture.json"})
            require(l.read("capture.json", Outage) == evidence)
            require(not l.claim.exists() and not l.claim.is_symlink())
            l.pin("report", digest(investigation))
            verify_outage(l, evidence, investigation)
            case = propose(l.lab, evidence, investigation, digest(investigation), _now())
            l.write("case.json", case)
            self._append(case, None, [], "proposed", at=case.proposal.created)
            return case

    def inspect(self):
        with self.ledger.lock():
            case, _, entries = self._load()
            return case.summary(), _report(case, entries)

    def verify_report(self, report):
        """Recompute against the private journal. Structural validation alone is insufficient."""
        require(Report.parse(report) == self.inspect()[1])

    def approve(self):
        """The human must enter the exact action and digest on the local terminal."""
        with self.ledger.lock():
            case, _, entries = self._load()
            p = case.proposal
            require(entries[-1].state == "proposed" and sys.stdin.isatty() and sys.stdout.isatty())
            print(case.summary())
            phrase = f"approve {ACTION} {digest(p)}"
            require(input(f"Enter {phrase} to approve this single lab action\n") == phrase)
            approval = Approval(proposal_sha256=digest(p), action=ACTION, target=p.lab.orders.container,
                                issued=_now(), expires=p.expires)
            approval.bind(p)
            self.ledger.write("approval.json", approval)
            self._append(case, approval, entries, "approved", at=approval.issued)
            return digest(approval)

    def revoke(self):
        with self.ledger.lock():
            case, approval, entries = self._load()
            self._append(case, approval, entries, "revoked", reason="revoked")

    def _current(self, case, approval, entries):
        require((case, approval, entries) == self._load())
        self.ledger.pin("approval", digest(approval))
        now = _now()
        utc(now)
        require(entries[-1].at <= now)
        if now >= approval.expires:
            self._append(case, approval, entries, "expired", reason="expired", at=now)
            return False
        return True

    async def execute(self):
        with self.ledger.lock():
            case, approval, entries = self._load()
            require(entries[-1].state == "approved" and approval is not None)
            if not self._current(case, approval, entries):
                return _report(case, entries)
            if self.mode == "isolated_docker":
                from .controller import verify_stop

                stopped = verify_stop(case.proposal.lab)
                require(stopped.same_stop(case.evidence.inspection)
                        and stopped.end <= case.evidence.start)
            self._append(case, approval, entries, "claimed")
            try:
                async with asyncio.timeout(PRECHECK_SECONDS) as deadline:
                    check = Inspection.parse(await self.backend.inspect(case.proposal.lab))
                    require(not deadline.expired())
                    check.bind(case.proposal.lab)
                    require(check.same_stop(case.evidence.inspection)
                            and entries[-1].at <= check.start < check.end <= _now())
                if not self._current(case, approval, entries):
                    return _report(case, entries)
                require(timedelta(0) <= _now() - check.end <= timedelta(seconds=2))
                self._append(case, approval, entries, "dispatching")
                require((case, approval, entries) == self._load())
                self.ledger.pin("approval", digest(approval))
                remaining = (approval.expires - _now()).total_seconds()
                require(0 < remaining and timedelta(0) <= _now() - check.end <= timedelta(seconds=2))
                async with asyncio.timeout(min(remaining, ACTION_SECONDS)) as deadline:
                    if self.mode == "isolated_docker":
                        ack = await self.backend._start(self, check, entries[-1])
                    else:
                        ack = await self.backend.start(case.proposal.lab)
                    require(ack is True and not deadline.expired() and _now() < approval.expires)
                self._append(case, approval, entries, "action_acknowledged")
                self._append(case, approval, entries, "verifying")
                async with asyncio.timeout(VERIFY_SECONDS) as deadline:
                    proof, reason = await self._verify(case, entries[-1].at)
                    if deadline.expired():
                        raise TimeoutError
                if reason:
                    state = "recovery_failed" if reason in FAILURES["recovery_failed"] else "unverified"
                    self._append(case, approval, entries, state, reason=reason)
                else:
                    self._append(case, approval, entries, "recovered", proof=proof)
            except (Exception, asyncio.CancelledError) as exc:
                state = entries[-1].state
                cancelled = isinstance(exc, asyncio.CancelledError)
                if state == "claimed":
                    result, reason = "rejected", "preflight"
                elif state == "dispatching":
                    result, reason = "uncertain", "lost_acknowledgement"
                elif state in ("verifying", "action_acknowledged"):
                    result = "unverified"
                    reason = ("identity" if isinstance(exc, IdentityChanged) else
                              "verification_timeout" if isinstance(exc, TimeoutError) else "missing_evidence")
                else:
                    raise
                self._append(case, approval, entries, result, reason="cancelled" if cancelled else reason)
                if cancelled:
                    raise
            return _report(case, entries)

    async def _verify(self, case, since):
        lab = case.proposal.lab
        first = Inspection.parse(await self.backend.inspect(lab))
        first.bind(lab)
        require(since < first.start and first.end <= _now())
        if first.state == "running" and first.readiness != "healthy" and self.mode == "isolated_docker":
            for _ in range(5):
                await asyncio.sleep(0.5)
                first = Inspection.parse(await self.backend.inspect(lab))
                first.bind(lab)
                require(since < first.start and first.end <= _now())
                if first.state != "running" or first.readiness == "healthy":
                    break
        if first.state != "running" or first.readiness != "healthy":
            return None, "readiness"
        result = await self.backend.workload(lab)
        if result is None:
            return None, "http"
        request = Workload.parse(result)
        require(first.end < request.start and request.lab_sha256 == digest(lab))
        if request.status != 200:
            return None, "http"
        if request.body_sha256 != lab.fixture:
            return None, "data_integrity"
        final = Inspection.parse(await self.backend.inspect(lab))
        require(first.endpoint == final.endpoint)
        proof = Proof(inspection=final, request=request)
        proof.verify(case, since, _now())
        return proof, None

    async def reconcile(self):
        """Read-only observation of a possibly dispatched action. Never infer causation."""
        with self.ledger.lock():
            case, _, entries = self._load()
            last = entries[-1]
            require(last.state in ("claimed", "dispatching", "uncertain", "action_acknowledged",
                                   "verifying", "unverified"))
            proof = None
            observed = "unknown"
            try:
                async with asyncio.timeout(VERIFY_SECONDS):
                    check = Inspection.parse(await self.backend.inspect(case.proposal.lab))
                    check.bind(case.proposal.lab)
                    require(last.at < check.start and check.end <= _now())
                    observed = "stopped" if check.state == "exited" else "running_unverified"
                    if check.state == "running":
                        proof, _ = await self._verify(case, last.at)
                        if proof:
                            observed = "independently_recovered"
            except IdentityChanged:
                observed = "identity_changed"
            except (OSError, TimeoutError):
                observed = "inaccessible"
            except Exception:
                pass
            rec = Reconciliation(execution=last.execution, entry=digest(last), at=_now(),
                                 observed=observed, proof=proof)
            self.ledger.write("reconciliation.json", rec)
            return rec


class IdentityChanged(BoundaryError):
    pass
