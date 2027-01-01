"""C4 proposal, approval, immutable journal and public report contracts."""

from datetime import timedelta
from typing import Literal
from uuid import uuid4

from pydantic import AwareDatetime, model_validator

from agent.baseline.contracts import Digest, Duration, EvidenceId, IncidentId, Record
from agent.remediation_eligibility import MAX_AGE
from .evidence import ACTION, FAMILY, Inspection, Lab, Outage, Workload, digest, require, utc
from .investigator import Investigation

Action = Literal["start_stopped_orders_container"]
CHECKS = ("same_running_target", "direct_readiness", "gateway_200", "correlated_checkout_read",
          "healthy_dependencies", "pinned_orders_fixture")
State = Literal["proposed", "approved", "claimed", "dispatching", "action_acknowledged", "verifying",
                "recovered", "recovery_failed", "unverified", "uncertain", "rejected", "expired", "revoked"]
TRANSITIONS = {
    "proposed": ("approved", "expired", "rejected"),
    "approved": ("claimed", "revoked", "expired", "rejected"),
    "claimed": ("dispatching", "expired", "rejected"),
    "dispatching": ("action_acknowledged", "uncertain"),
    "action_acknowledged": ("verifying", "unverified"),
    "verifying": ("recovered", "recovery_failed", "unverified"),
}


class Proposal(Record):
    version: Literal["c4-proposal-v1"] = "c4-proposal-v1"
    proposal_id: IncidentId
    incident: IncidentId
    report_sha256: Digest
    evidence_sha256: Digest
    lab: Lab
    action: Action = ACTION
    created: AwareDatetime
    expires: AwareDatetime
    eligibility: Literal["eligible_lab_only"] = "eligible_lab_only"
    approval: Literal["human_required"] = "human_required"
    checks: tuple[str, ...] = CHECKS

    @model_validator(mode="after")
    def check(self):
        utc(self.created)
        utc(self.expires)
        require(self.lab.issued <= self.created < self.expires <= self.lab.expires
                and self.expires - self.created <= MAX_AGE and self.checks == CHECKS)
        return self


class Case(Record):
    proposal: Proposal
    evidence: Outage
    investigation: Investigation

    @model_validator(mode="after")
    def check(self):
        p, e, r = self.proposal, self.evidence, self.investigation
        r.bind(e)
        require(r.answer.cause == FAMILY and p.lab == e.lab and p.incident == e.incident
                and p.evidence_sha256 == digest(e) and p.report_sha256 == digest(r)
                and e.end <= p.created and p.expires == min(e.end + MAX_AGE, p.lab.expires))
        return self

    def summary(self):
        p, r = self.proposal, self.investigation
        return (f"Incident {p.incident} | GET /orders HTTP 502 | {r.answer.cause} | stop reason unknown\n"
                f"Evidence {r.projection.model_dump_json()}\n"
                f"Lab {p.lab.project} | {p.action} | target {p.lab.orders.container}\n"
                f"Image {p.lab.orders.image} | network {p.lab.network}\n"
                f"Expires {p.expires.isoformat()} | checks {', '.join(p.checks)}\n"
                f"Proposal SHA-256 {digest(p)}")


def propose(lab, evidence, report, report_pin, now):
    """Eligibility is derived from the original host evidence, never from a serialized decision."""
    require(type(report) is Investigation and type(evidence) is Outage)
    evidence, report = Outage.parse(evidence), Investigation.parse(report)
    require(report_pin == digest(report) and lab == evidence.lab)
    proposal = Proposal(proposal_id=uuid4().hex, incident=evidence.incident, lab=lab,
                        report_sha256=report_pin, evidence_sha256=digest(evidence),
                        created=now, expires=min(evidence.end + MAX_AGE, lab.expires))
    return Case(proposal=proposal, evidence=evidence, investigation=report)


class Approval(Record):
    version: Literal["c4-owner-approval-v1"] = "c4-owner-approval-v1"
    proposal_sha256: Digest
    action: Action
    target: Digest
    issued: AwareDatetime
    expires: AwareDatetime

    @model_validator(mode="after")
    def check(self):
        utc(self.issued)
        utc(self.expires)
        require(timedelta(0) < self.expires - self.issued <= MAX_AGE)
        return self

    def bind(self, p):
        require((self.proposal_sha256, self.action, self.target) == (digest(p), p.action, p.lab.orders.container)
                and p.created <= self.issued < self.expires <= p.expires)


class Proof(Record):
    inspection: Inspection
    request: Workload

    def verify(self, case, since, now):
        self.inspection.bind(case.proposal.lab)
        if self.inspection.endpoint:
            require(self.inspection.endpoint.subnet == case.evidence.inspection.endpoint.subnet)
        require(self.request.lab_sha256 == digest(case.proposal.lab)
                and since < self.request.start and self.request.trace != case.evidence.request.trace
                and self.request.status == 200 and self.request.client_result == "read_ok"
                and max(self.request.access, self.request.end) <= self.inspection.start
                and self.inspection.end <= now <= case.proposal.lab.expires
                and self.inspection.state == "running" and self.inspection.readiness == "healthy"
                and self.request.body_sha256 == case.proposal.lab.fixture)
        require(not {self.request.http_ref, self.request.client_ref} & {
            case.evidence.request.http_ref, case.evidence.request.client_ref,
            case.evidence.readiness_ref, case.evidence.state_ref})


class Entry(Record):
    version: Literal["c4-journal-v1"] = "c4-journal-v1"
    backend: Literal["synthetic", "isolated_docker"]
    state: State
    at: AwareDatetime
    previous: Digest | None
    proposal: Digest
    approval: Digest | None
    incident: IncidentId
    target: Digest
    action: Action
    execution: IncidentId | None
    reason: Literal["preflight", "expired", "revoked", "lost_acknowledgement", "readiness", "http",
                    "data_integrity", "missing_evidence", "verification_timeout", "identity", "cancelled"] | None
    proof: Proof | None


class Report(Record):
    version: Literal["c4-recovery-v1"] = "c4-recovery-v1"
    backend: Literal["synthetic", "isolated_docker"] | None
    incident: IncidentId
    investigation: Literal["orders_process_unavailable", "inconclusive", "rejected"]
    eligibility: Literal["eligible_lab_only", "denied"]
    proposal: IncidentId | None
    target_ref: EvidenceId | None
    action: Action | None
    state: State | Literal["denied"]
    approval: Literal["none", "approved", "revoked", "expired"]
    claimed: bool
    dispatch: Literal["none", "uncertain", "acknowledged"]
    attempts: Literal[0, 1]
    verification: Literal["not_run", "failed", "unverified", "verified"]
    data_integrity: Literal["unknown", "unchanged", "changed"]
    citations: tuple[EvidenceId, ...]
    escalation: Literal["ineligible", "preflight", "expired", "revoked", "lost_acknowledgement",
                        "readiness", "http", "data_integrity", "missing_evidence",
                        "verification_timeout", "identity", "cancelled"] | None
    elapsed_ms: Duration

    @model_validator(mode="after")
    def check(self):
        state = self.state
        if state == "denied":
            require(self.eligibility == "denied" and self.proposal is self.target_ref is self.action is self.backend is None)
            require(self.escalation == "ineligible" and self.elapsed_ms == 0)
        else:
            require(self.investigation == FAMILY and self.eligibility == "eligible_lab_only"
                    and self.proposal and self.target_ref and self.action and self.backend)
        ack = state in ("action_acknowledged", "verifying", "recovered", "recovery_failed", "unverified")
        uncertain = state in ("dispatching", "uncertain")
        require(self.dispatch == ("acknowledged" if ack else "uncertain" if uncertain else "none"))
        require(self.attempts == int(ack or uncertain))
        if ack or uncertain or state == "claimed":
            require(self.claimed and self.approval == "approved")
        elif state not in ("expired", "rejected"):
            require(not self.claimed)
        if state == "rejected":
            require(self.approval in ("none", "approved") and (not self.claimed or self.approval == "approved"))
        if state == "recovery_failed":
            require(self.escalation in ("readiness", "http", "data_integrity"))
        if state == "unverified":
            require(self.escalation in ("missing_evidence", "verification_timeout", "identity", "cancelled"))
        if state == "uncertain":
            require(self.escalation in ("lost_acknowledgement", "cancelled"))
        if state in ("expired", "revoked"):
            require(self.escalation == state)
        if state in ("approved", "proposed", "denied", "revoked", "expired"):
            require(self.approval == {"approved": "approved", "revoked": "revoked",
                                      "expired": "expired"}.get(state, "none"))
        expected = {"recovered": "verified", "recovery_failed": "failed", "unverified": "unverified",
                    "verifying": "unverified", "action_acknowledged": "unverified"}
        require(self.verification == expected.get(state, "not_run"))
        require(self.data_integrity == ("unchanged" if state == "recovered" else
                "changed" if self.escalation == "data_integrity" else "unknown"))
        require(len(self.citations) == len(set(self.citations)) == (2 if state == "recovered" else 0))
        require(bool(self.escalation) == (state in ("denied", "rejected", "expired", "revoked", "uncertain",
                                                  "unverified", "recovery_failed")))
        return self

    @classmethod
    def denied(cls, incident, investigation):
        return cls(incident=incident, investigation=investigation, eligibility="denied", state="denied", backend=None,
                   proposal=None, target_ref=None, action=None, approval="none", claimed=False, dispatch="none",
                   attempts=0, verification="not_run", data_integrity="unknown", citations=(),
                   escalation="ineligible", elapsed_ms=0)
