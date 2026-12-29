"""B6 coexistence verifier v1. Read-only compatibility for the frozen execution modules."""

from pathlib import Path
from typing import NamedTuple

from agent.causal import graph
from evaluation.baseline.runner import _directory
from evaluation.causal import benchmark as b, runner as v3
from . import live, paired, runner


class PairPins(NamedTuple):
    baseline_profile: str
    candidate_profile: str
    pair: str
    baseline_authorization: str
    baseline_report: str
    candidate_authorization: str
    candidate_report: str


def _development_journal(directory, execution, auth, cases, envelopes, receipts, journal_pin):
    """Reconstruct the original live journal contract with one verified paired namespace."""
    expected = {"development.started", "report.json", "held-out"}
    previous = finished = None
    reserved = count = 0
    for case, pair, receipt in zip(cases, envelopes, receipts, strict=True):
        expected.add(case.case_id + ".json")
        start = None
        for i, step in enumerate(receipt.result.steps):
            path = live._receipt_path(directory, case, i)
            expected.add(path.name)
            entry = b.read(path, live.AttemptReceipt)
            if entry.step != step or entry.binding != receipt.binding or step.envelope != pair[i]:
                raise ValueError("Changed attempt receipt")
            if entry.claim_sha256:
                marker = live._claim_path(directory, case, i)
                expected.add(marker.name)
                claim = b.read(marker, live.Claim, entry.claim_sha256)
                reserved += step.envelope.reservation
                count += 1
                if start is None:
                    start = claim.case_started
                if (claim.binding != receipt.binding or claim.number != i + 1
                        or claim.envelope != step.envelope or claim.previous_sha256 != previous
                        or claim.reserved != reserved or not auth.checked_at <= claim.utc < auth.expires_at
                        or start != claim.case_started or not start <= claim.started < start + graph.LIVE_SECONDS
                        or finished is not None and claim.started - finished < live.SPACING
                        or entry.finished < claim.started + (step.outcome.provider_ms or 0) / 1000
                        or not step.outcome.attempts and step.outcome.failure != "timeout"):
                    raise ValueError("Changed claim, timing or reservation")
            elif step.outcome.attempts:
                raise ValueError("Missing attempt claim")
            if start is not None and (entry.finished - start) * 1000 > receipt.result.elapsed_ms:
                raise ValueError("Missing investigation time")
            previous = b.digest(path.read_bytes())
            finished = entry.finished
    if (previous != journal_pin or count > auth.authorized_requests or reserved > auth.authorized_tokens
            or {f.name for f in directory.iterdir()} != expected
            or b.read(directory / "development.started", runner.Execution) != execution):
        raise ValueError("Unexpected execution inventory")


def verify_development(root: Path, pinned: str, profile_pin: str, authorization_pin: str,
                       report_pin: str, *, pair_pins: PairPins | None = None) -> runner.Report:
    """Verify the candidate development report before or after a complete paired evaluation.

    The historical modules are fingerprinted. The development-only path delegates unchanged.
    Coexistence requires independently supplied pins and a successful authoritative comparison
    computation. The policy verdict itself may be false.
    """
    directory = root / "runs" / "candidate"
    _directory(directory)
    held = directory / "held-out"
    if pair_pins is None:
        if held.exists() or held.is_symlink():
            raise ValueError("Paired execution requires independent pins")
        return live.verify_report(root, pinned, profile_pin, authorization_pin, report_pin)

    _directory(held)
    _directory(v3.REGISTRY)
    plan, cases, _, profile, envelopes = live._preflight(root, pinned, profile_pin)
    report, receipts = runner._verify(root, pinned, directory, report_pin, live=True)
    execution = report.execution
    if execution.profile != profile or execution.authorization_sha256 != authorization_pin:
        raise ValueError("Unapproved execution")
    auth = b.read(v3.REGISTRY / ("candidate-" + execution.authorization_id + ".authorization"),
                  live.Authorization, authorization_pin)
    live._authorize(auth, pinned, profile_pin, envelopes)
    if auth.authorization_id != execution.authorization_id:
        raise ValueError("Changed authorization ID")
    for case in cases:
        path = v3.REGISTRY / ("candidate-" + case.incident_group + ".started")
        if b.read(path, runner.Execution) != execution:
            raise ValueError("Missing execution claim")
    # The paired verifier checks the installed pair, both reports, claims, journals and
    # the exact contents of held-out. Neither verifier invokes this compatibility layer.
    paired.compare(root, pinned, *pair_pins)
    _development_journal(directory, execution, auth, cases, envelopes, receipts, report.journal_sha256)
    return report
