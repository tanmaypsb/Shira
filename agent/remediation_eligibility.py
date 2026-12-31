"""C3 host-only readiness checks. No current incident authorizes a restart."""

from datetime import datetime, timedelta
import json
from hashlib import sha256
from typing import Literal

from pydantic import AwareDatetime, model_validator

from agent.baseline.contracts import Digest, IncidentId, Record
from agent.causal import investigator as single
from agent.causal.contracts import Bundle
from agent.operational import Report
from agent.operational_rag import Report as ContextReport

# A proposed restart requires its own evidence and policy. Neither current
# cause establishes that a restart can address the underlying problem.
MAX_AGE = timedelta(minutes=2)
_ALLOWED: frozenset[tuple[str, str, str]] = frozenset()


class Proposal(Record):
    incident_id: IncidentId
    report_sha256: Digest
    evidence_sha256: Digest
    action: Literal["restart_service"]
    target: Literal["orders", "gateway", "postgres", "inventory", "payments"]
    target_identity: Digest
    expires_at: AwareDatetime
    approval: Literal["human_required"] = "human_required"
    recovery: Literal["target_ready_and_fresh_correlated_workload"] = "target_ready_and_fresh_correlated_workload"

    @model_validator(mode="after")
    def check_expiry(self):
        if self.expires_at.utcoffset() != timedelta(0):
            raise ValueError("UTC expiry required")
        return self


class Decision(Record):
    eligible: Literal[False] = False
    reason: Literal["missing_binding", "invalid_binding", "integrity", "insufficient_evidence",
                    "failed_validation", "offline", "stale", "healthy", "inconclusive",
                    "unsupported_target", "unsupported_family"]
    proposal: Proposal


def fingerprint(record: Record) -> str:
    return sha256(record.model_dump_json().encode()).hexdigest()


def assess(proposal: Proposal, report: Report, *, trusted_report_sha256: str | None,
           view: single.View | None, now: datetime, trusted_target_identity: str | None = None) -> Decision:
    """Use an independently retained host digest and original local View, never model-supplied pins."""
    proposal = Proposal.parse(proposal)

    def deny(reason):
        return Decision(proposal=proposal, reason=reason)

    if not trusted_report_sha256:
        return deny("missing_binding")
    if type(report) not in (Report, ContextReport):
        return deny("invalid_binding")
    try:
        report = type(report).parse(report)
        if (proposal.incident_id != report.scope.incident_id
                or proposal.report_sha256 != trusted_report_sha256
                or fingerprint(report) != trusted_report_sha256):
            return deny("invalid_binding")
        if report.collection == "rejected" or report.failure == "isolation" or (
                isinstance(report, ContextReport) and report.retrieval.status in
                ("invalid_metadata", "invalid_generation", "unsafe_content", "unapproved_source", "stale_revision")):
            return deny("integrity")
        if report.collection != "ready":
            return deny("insufficient_evidence")
        if report.validation != "accepted" or not report.investigation:
            return deny("failed_validation")
        if view is None:
            return deny("missing_binding")
        view = single.View.parse(view)
        if (view.incident_id != report.scope.incident_id or fingerprint(view) != proposal.evidence_sha256
                or isinstance(view.evidence, Bundle) and
                (view.evidence.incident.start, view.evidence.incident.end) != (report.scope.start, report.scope.end)):
            return deny("invalid_binding")
        answer = report.investigation.diagnosis
        if (single.check(view, answer) or json.loads(single.prepare(view).messages[-1].content)
                != report.evidence.model_dump(mode="json")):
            return deny("integrity")
    except (ValueError, TypeError, AttributeError, OverflowError, RecursionError):
        return deny("invalid_binding")
    if report.provider != "groq" or report.investigation.wire_sends != 1:
        return deny("offline")
    if (not isinstance(now, datetime) or now.utcoffset() != timedelta(0)
            or not report.scope.end <= now < proposal.expires_at
            or proposal.expires_at - report.scope.end > MAX_AGE):
        return deny("stale")
    if answer.outcome == "healthy":
        return deny("healthy")
    if answer.causal_status != "supported":
        return deny("inconclusive")
    if proposal.target != report.subject:
        return deny("unsupported_target")
    if not trusted_target_identity:
        return deny("missing_binding")
    if proposal.target_identity != trusted_target_identity:
        return deny("invalid_binding")
    # C4 must supply a reviewed action-specific predicate before adding any entries.
    if (answer.root_cause, proposal.action, proposal.target) in _ALLOWED:
        return deny("missing_binding")
    return deny("unsupported_family")
