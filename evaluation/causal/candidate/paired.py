"""Held-out orchestration for the pinned V3 baseline and the evaluated LangGraph candidate."""

import argparse
import asyncio
from contextlib import contextmanager
from datetime import timedelta
import fcntl
import json
import os
from pathlib import Path
from typing import Literal
from uuid import uuid4

from agent.baseline.contracts import Digest, Record
from agent.causal import graph
from agent.config import groq_key
from evaluation.baseline.runner import _directory, _write_once
from evaluation.causal import benchmark as b, runner as v3
from . import live, runner

BASE_SECONDS = 4 * v3.SETTINGS.timeout_seconds + 4 * live.SPACING
CANDIDATE_SECONDS = live.MAX_SECONDS + live.SPACING


class Authorization(live.Authorization):
    version: Literal["b6-langgraph-held-out-v1"]
    split: Literal["held-out"]
    pair_sha256: Digest
    baseline_authorization_sha256: Digest
    baseline_report_sha256: Digest


class CandidateReport(runner.Report):
    execution: v3.Execution
    journal_sha256: Digest


def proposal(root, pinned):
    """Build the proposal from manifest metadata alone. No evidence, judgments or writes."""
    plan = b.load(root, pinned).draft
    baseline = v3.baseline_profile(plan)
    evaluated = runner.profile(plan, live=True)
    # The paired controller is part of the held-out configuration, not the evaluated graph.
    config = b.digest(b.encode(evaluated) + Path(__file__).read_bytes())
    candidate = evaluated.model_copy(update={"configuration_sha256": config})
    return v3.PairPlan(manifest_sha256=pinned, baseline=baseline, candidate=candidate)


def _pins(pair):
    return tuple(b.digest(b.encode(x)) for x in (pair.baseline, pair.candidate, pair))


def _limits(plan):
    # Only the ASCII system prefix differs. Both the logical and HTTP envelopes grow equally.
    extra = len(graph.PROMPTS[1].encode()) - len(graph.PROMPTS[0].encode())
    base = plan.split_budget["held-out"]
    if extra < 0 or any(plan.reservation(c) + extra > graph.CALL_RESERVATION
                        for c in plan.cases if c.split == "held-out"):
        raise ValueError("Held-out envelope exceeds the minute budget")
    return base, 2 * base + 4 * extra


@contextmanager
def _locked():
    _directory(v3.REGISTRY)
    fd = os.open(v3.REGISTRY, os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)


def _pair_path(pinned):
    return v3.REGISTRY / ("pair-" + pinned + ".json")


def _approved(root, pinned, baseline_pin, candidate_pin, pair_pin):
    pair = proposal(root, pinned)
    if _pins(pair) != (baseline_pin, candidate_pin, pair_pin):
        raise ValueError("Unapproved profiles or pair")
    return pair


def prepare(root, pinned, baseline_pin, candidate_pin, pair_pin):
    """Install the owner-approved pair once, before either architecture claims a case."""
    pair = _approved(root, pinned, baseline_pin, candidate_pin, pair_pin)
    plan = b.load(root, pinned).draft
    _limits(plan)
    with _locked():
        paths = [root / "pair-plan.json", _pair_path(pinned), root / "runs/held-out.started",
                 root / "runs/held-out.json", root / "runs/candidate/held-out"]
        for case in plan.cases:
            if case.split == "held-out":
                paths.extend(v3.REGISTRY / (a + "-" + case.incident_group + ".started")
                             for a in ("single-call", "candidate"))
                paths.extend(root / "runs" / (case.case_id + suffix) for suffix in (".started", ".json"))
        if any(p.exists() or p.is_symlink() for p in paths):
            raise ValueError("Pair already installed or execution started")
        _write_once(_pair_path(pinned), b.encode(pair))
        _write_once(root / "pair-plan.json", b.encode(pair))
    return pair


def _bound(root, pinned, baseline_pin, candidate_pin, pair_pin):
    pair = _approved(root, pinned, baseline_pin, candidate_pin, pair_pin)
    manifest = b.load(root, pinned)
    if (v3._pair(root, pinned, manifest, pair_pin) != pair
            or b.read(_pair_path(pinned), v3.PairPlan, pair_pin) != pair):
        raise ValueError("Changed pair")
    return manifest, pair


def _authorize(auth, pair, plan, *, candidate, running=False):
    base, graph_limit = _limits(plan)
    profile = pair.candidate if candidate else pair.baseline
    if (auth.split != "held-out" or auth.manifest_sha256 != pair.manifest_sha256
            or auth.pair_sha256 != b.digest(b.encode(pair)) or auth.profile_sha256 != b.digest(b.encode(profile))
            or auth.authorized_tokens != (graph_limit if candidate else base)
            or auth.available_requests < (8 if candidate else 12)
            or auth.available_tokens < (graph_limit if candidate else base + graph_limit)):
        raise ValueError("Unapproved scope or insufficient pair quota")
    if running:
        now = live._utc()
        duration = CANDIDATE_SECONDS if candidate else BASE_SECONDS
        if not auth.checked_at <= now or now + timedelta(seconds=duration) >= auth.expires_at:
            raise ValueError("Insufficient authorization window")


async def baseline(root, pinned, baseline_pin, candidate_pin, pair_pin, authorization, auth_pin):
    manifest, pair = _bound(root, pinned, baseline_pin, candidate_pin, pair_pin)
    auth = b.read(authorization, v3.Authorization, auth_pin)
    _authorize(auth, pair, manifest.draft, candidate=False, running=True)
    groq_key()
    # V3 owns its registry lock, one-use claims, exact request, pacing and report verification.
    return await v3.live(root, pinned, "held-out", authorization, auth_pin)


def _baseline_report(root, manifest, pair, auth_pin, report_pin):
    pinned = pair.manifest_sha256
    report = b.read(root / "runs/held-out.json", v3.Report, report_pin)
    ex = report.execution
    if (not report.complete or ex.split != "held-out" or ex.provider != "groq" or ex.profile != pair.baseline
            or ex.pair_sha256 != b.digest(b.encode(pair)) or ex.authorization_sha256 != auth_pin):
        raise ValueError("Incomplete or mismatched baseline")
    auth = b.read(v3.REGISTRY / (ex.authorization_id + ".authorization"), v3.Authorization, auth_pin)
    _authorize(auth, pair, manifest.draft, candidate=False)
    if auth.authorization_id != ex.authorization_id:
        raise ValueError("Wrong baseline authorization")
    report = v3.verify_report(root, pinned, report, report_pin)
    if any(row.outcome.wire_sends != 1 or v3.tokens(row.receipt.usages, "total") is None
           for row in report.rows):
        raise ValueError("Unverifiable baseline resources")
    return report


def _envelopes(manifest, root):
    cases, views = v3._preflight(root, manifest, "held-out")
    pairs = []
    for case, view in zip(cases, views):
        projected = graph.projection(view)
        pair = tuple(graph.envelope(graph.request_for(projected, i), b.wire_bytes)
                     for i in range(graph.LIVE_SETTINGS.max_attempts))
        if (pair[0].wire_sha256 != manifest.draft.wire_sha256[case.case_id]
                or pair[0].reservation != manifest.draft.reservation(case)
                or any(e.reservation > graph.CALL_RESERVATION for e in pair)
                or sum(e.reservation for e in pair) > graph.LIVE_SETTINGS.max_tokens):
            raise ValueError("Unapproved candidate envelope")
        pairs.append(pair)
    if len(cases) != 4 or sum(e.reservation for pair in pairs for e in pair) != _limits(manifest.draft)[1]:
        raise ValueError("Changed held-out reservations")
    return cases, views, pairs


def _projection(execution, rows, receipts, stopped):
    """Adapt verified attempts for V3's unchanged gate. Never persist this comparison projection."""
    projected = []
    for row, receipt in zip(rows, receipts):
        prior = tuple(v3.Attempt(request_sha256=s.envelope.request_sha256, usage=s.outcome.usage,
                                 charged=s.outcome.charged, wire_sends=s.outcome.wire_sends,
                                 wire_sha256=s.envelope.wire_sha256, elapsed_ms=s.outcome.provider_ms,
                                 security_verified=s.outcome.worker_verified)
                      for s in receipt.result.steps[:-1])
        outcome = row.score.outcome.model_copy(update={"elapsed_ms": row.elapsed_ms})
        record = v3.Receipt(binding=row.score.receipt.binding, outcome=outcome, prior_attempts=prior)
        if (record.attempts != row.attempts or record.charged != row.charged
                or record.security_verified != row.security_verified
                or v3.tokens(record.usages, "total") != row.total_tokens):
            raise ValueError("Changed comparison inputs")
        projected.append(row.score.model_copy(update={"receipt": record}))
    return v3.Report(execution=execution, rows=tuple(projected), summary=v3.summarize(projected),
                     stopped=stopped, complete=stopped is None and len(rows) == 4)


def _report(execution, rows, receipts, journal):
    stopped = runner._stop(receipts[-1].result, live=True)
    if any(runner._stop(r.result, live=True) for r in receipts[:-1]):
        raise ValueError("Ignored stop")
    projected = _projection(execution, rows, receipts, stopped)
    attempts = [s.outcome for r in receipts for s in r.result.steps if s.outcome.attempts]
    summary = projected.summary.model_copy(update={
        "estimated_input": sum(o.estimated_input for o in attempts),
        "provider": v3._timing([r.provider_ms for r in rows]),
    })
    return CandidateReport(execution=execution, rows=tuple(rows), summary=summary, stopped=stopped,
                           complete=projected.complete, journal_sha256=journal,
                           health_class=v3._rate([r.score.metrics.health_class for r in rows]),
                           reserved=sum(r.reserved for r in rows))


def _journal(directory, cases, pairs, receipts, report, auth):
    """Check the held-out namespace, the cumulative reservation and every linked dispatch."""
    files = {"held-out.started", "report.json"}
    previous = finished = None
    reserved = count = 0
    for case, pair, receipt in zip(cases, pairs, receipts):
        files.add(case.case_id + ".json")
        start = None
        for i, step in enumerate(receipt.result.steps):
            path = live._receipt_path(directory, case, i)
            files.add(path.name)
            entry = b.read(path, live.AttemptReceipt)
            if entry.binding != receipt.binding or entry.step != step or step.envelope != pair[i]:
                raise ValueError("Changed attempt receipt")
            if entry.claim_sha256:
                path_claim = live._claim_path(directory, case, i)
                files.add(path_claim.name)
                claim = b.read(path_claim, live.Claim, entry.claim_sha256)
                count += 1
                reserved += step.envelope.reservation
                if start is None:
                    start = claim.case_started
                if (claim.binding != receipt.binding or claim.number != i + 1 or claim.envelope != step.envelope
                        or claim.previous_sha256 != previous or claim.reserved != reserved
                        or not auth.checked_at <= claim.utc < auth.expires_at or start != claim.case_started
                        or not start <= claim.started < start + graph.LIVE_SECONDS
                        or finished is not None and claim.started - finished < live.SPACING
                        or entry.finished < claim.started + (step.outcome.provider_ms or 0) / 1000
                        or not step.outcome.attempts and step.outcome.failure != "timeout"):
                    raise ValueError("Changed claim, pacing or reservation")
            elif step.outcome.attempts:
                raise ValueError("Missing dispatch claim")
            if start is not None and (entry.finished - start) * 1000 > receipt.result.elapsed_ms:
                raise ValueError("Unmeasured investigation time")
            previous = b.digest(path.read_bytes())
            finished = entry.finished
    if (previous != report.journal_sha256 or count > auth.authorized_requests or reserved > auth.authorized_tokens
            or files != {p.name for p in directory.iterdir()}):
        raise ValueError("Changed journal inventory")


def _candidate_report(root, manifest, pair, auth_pin, report_pin, baseline_auth_pin, baseline_report_pin):
    directory = root / "runs/candidate/held-out"
    report = b.read(directory / "report.json", CandidateReport, report_pin)
    ex = report.execution
    if (ex.manifest_sha256 != pair.manifest_sha256 or ex.split != "held-out" or ex.provider != "groq"
            or ex.profile != pair.candidate or ex.pair_sha256 != b.digest(b.encode(pair))
            or ex.authorization_sha256 != auth_pin or b.read(directory / "held-out.started", v3.Execution) != ex):
        raise ValueError("Changed candidate identity")
    auth = b.read(v3.REGISTRY / ("candidate-" + ex.authorization_id + ".authorization"), Authorization, auth_pin)
    _authorize(auth, pair, manifest.draft, candidate=True)
    if (auth.authorization_id != ex.authorization_id or auth.baseline_authorization_sha256 != baseline_auth_pin
            or auth.baseline_report_sha256 != baseline_report_pin):
        raise ValueError("Wrong candidate authorization")
    cases, views, pairs = _envelopes(manifest, root)
    for case in cases:
        path = v3.REGISTRY / ("candidate-" + case.incident_group + ".started")
        if b.read(path, v3.Execution) != ex:
            raise ValueError("Missing candidate claim")
    rows, receipts = [], []
    for case, view, claimed in zip(cases, views, report.rows):
        receipt = b.read(directory / (case.case_id + ".json"), runner.Receipt, claimed.receipt_sha256)
        receipts.append(receipt)
        rows.append(runner._grade(root, ex, manifest.draft, case, view, receipt))
    _journal(directory, cases, pairs, receipts, report, auth)
    if report != _report(ex, rows, receipts, report.journal_sha256):
        raise ValueError("Changed candidate report")
    return report, receipts


async def candidate(root, pinned, baseline_pin, candidate_pin, pair_pin, authorization, auth_pin,
                    baseline_auth_pin, baseline_report_pin):
    manifest, pair = _bound(root, pinned, baseline_pin, candidate_pin, pair_pin)
    auth = b.read(authorization, Authorization, auth_pin)
    _authorize(auth, pair, manifest.draft, candidate=True, running=True)
    if (auth.baseline_authorization_sha256 != baseline_auth_pin
            or auth.baseline_report_sha256 != baseline_report_pin):
        raise ValueError("Wrong baseline pins")
    groq_key()
    with _locked():
        prior = _baseline_report(root, manifest, pair, baseline_auth_pin, baseline_report_pin)
        cases, views, pairs = _envelopes(manifest, root)
        directory = root / "runs/candidate/held-out"
        approval = v3.REGISTRY / ("candidate-" + auth.authorization_id + ".authorization")
        claims = [v3.REGISTRY / ("candidate-" + c.incident_group + ".started") for c in cases]
        if (prior.execution.authorization_id == auth.authorization_id
                or any(path.exists() or path.is_symlink() for path in
                       (directory, approval, v3.REGISTRY / (auth.authorization_id + ".authorization"), *claims))):
            raise ValueError("Already claimed")
        start = live._now()
        await asyncio.sleep(live.SPACING)
        if live._now() - start < live.SPACING or live._utc() + timedelta(seconds=live.MAX_SECONDS) >= auth.expires_at:
            raise TimeoutError
        _bound(root, pinned, baseline_pin, candidate_pin, pair_pin)
        raw = authorization.read_bytes()
        if b.digest(raw) != auth_pin:
            raise ValueError("Changed authorization")
        ex = v3.Execution(run_id=uuid4().hex, manifest_sha256=pinned, split="held-out", profile=pair.candidate,
                          provider="groq", authorization_id=auth.authorization_id,
                          authorization_sha256=auth_pin, pair_sha256=pair_pin)
        _write_once(approval, raw)
        for path in claims:
            _write_once(path, b.encode(ex))
        directory.parent.mkdir(mode=0o700, exist_ok=True)
        _directory(directory.parent)
        directory.mkdir(mode=0o700)
        _write_once(directory / "held-out.started", b.encode(ex))
        dispatch = live.Dispatch(directory, auth)
        rows, receipts = [], []
        for case, view, envelopes in zip(cases, views, pairs):
            await dispatch.pace(float("inf"))
            dispatch.binding = v3.binding(ex, case, manifest.draft)
            dispatch.envelopes = envelopes
            result = await graph._investigate(view, None, b.wire_bytes, dispatch=dispatch)
            receipt = runner.Receipt(binding=dispatch.binding, result=result)
            _write_once(directory / (case.case_id + ".json"), b.encode(receipt))
            dispatch.last = dispatch.now()
            receipts.append(receipt)
            rows.append(runner._grade(root, ex, manifest.draft, case, view, receipt))
            if runner._stop(result, live=True):
                break
        report = _report(ex, rows, receipts, dispatch.previous)
        _write_once(directory / "report.json", b.encode(report))
        return _candidate_report(root, manifest, pair, auth_pin, b.digest(b.encode(report)),
                                 baseline_auth_pin, baseline_report_pin)[0]


def compare(root, pinned, baseline_pin, candidate_pin, pair_pin, baseline_auth_pin, baseline_report_pin,
            candidate_auth_pin, candidate_report_pin):
    manifest, pair = _bound(root, pinned, baseline_pin, candidate_pin, pair_pin)
    first = _baseline_report(root, manifest, pair, baseline_auth_pin, baseline_report_pin)
    second, receipts = _candidate_report(root, manifest, pair, candidate_auth_pin, candidate_report_pin,
                                         baseline_auth_pin, baseline_report_pin)
    if first.execution.run_id == second.execution.run_id or not second.complete:
        raise ValueError("Duplicate or incomplete execution")
    projected = _projection(second.execution, second.rows, receipts, second.stopped)
    decision = v3._decision(first, projected, manifest.draft.configuration.comparison)
    if decision["candidate_medians"] != second.resource_medians():
        raise ValueError("Inconsistent comparison measurements")
    return decision


def main():
    parser = argparse.ArgumentParser(description="Pinned held-out comparison")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("propose")
    for action in ("prepare", "baseline", "candidate", "compare"):
        command = commands.add_parser(action)
        for key in ("baseline-profile", "candidate-profile", "pair"):
            command.add_argument("--" + key + "-sha256", required=True)
        if action in ("baseline", "candidate"):
            command.add_argument("--authorization", type=Path, required=True)
            command.add_argument("--authorization-sha256", required=True)
        if action in ("candidate", "compare"):
            command.add_argument("--baseline-authorization-sha256", required=True)
            command.add_argument("--baseline-report-sha256", required=True)
        if action == "compare":
            command.add_argument("--candidate-authorization-sha256", required=True)
            command.add_argument("--candidate-report-sha256", required=True)
    args = parser.parse_args()
    root, pinned = args.root, args.manifest_sha256
    try:
        if args.action == "propose":
            pair = proposal(root, pinned)
            base, graph_limit = _limits(b.load(root, pinned).draft)
            print(json.dumps(dict(zip(("baseline_profile", "candidate_profile", "pair"), _pins(pair)))))
            print("reserved_tokens", base, graph_limit, base + graph_limit)
            return
        common = root, pinned, args.baseline_profile_sha256, args.candidate_profile_sha256, args.pair_sha256
        if args.action == "prepare":
            prepare(*common)
            print("pair_sha256", args.pair_sha256)
            return
        if args.action == "baseline":
            report = asyncio.run(baseline(*common, args.authorization, args.authorization_sha256))
        elif args.action == "candidate":
            report = asyncio.run(candidate(*common, args.authorization, args.authorization_sha256,
                                           args.baseline_authorization_sha256, args.baseline_report_sha256))
        else:
            decision = compare(*common, args.baseline_authorization_sha256, args.baseline_report_sha256,
                               args.candidate_authorization_sha256, args.candidate_report_sha256)
            print(json.dumps({k: v for k, v in decision.items() if k != "pairs"}))
            return
        print(report.model_dump_json(exclude={"rows"}))
        print("report_sha256", b.digest(b.encode(report)))
    except (Exception, KeyboardInterrupt, asyncio.CancelledError):
        raise SystemExit("Comparison blocked. Preserve all claims and receipts. Do not retry.") from None


if __name__ == "__main__":
    main()
