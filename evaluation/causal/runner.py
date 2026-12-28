"""Private B6 evaluation. The live runner is opt-in, single-use and fail-closed."""

import argparse
import asyncio
from datetime import UTC, datetime
import fcntl
import json
import os
from pathlib import Path
from statistics import median
from typing import Literal
from uuid import uuid4

from pydantic import Field, model_validator

from agent.baseline.contracts import Digest, IncidentId, Record
from agent.budget import Budget
from agent.causal.investigator import (
    Outcome, SETTINGS, _execute, audit_rejection, check, prepare, unsupported_claim, validate_usage,
)
from agent.contracts import Error, LLMError, Usage
from agent.groq import GroqProvider
from agent.offline import MockProvider, ReplayProvider
from evaluation.baseline.runner import _directory, _read, _write_once
from evaluation.baseline.scoring import Expected, Rate, Score, Timing, _rate, _timing, score
from .benchmark import LIMIT, RUBRIC, Case, Split, digest, encode, load, load_view, read, wire_bytes

REGISTRY = Path.home() / ".local/state/shira-b6-execution-v2"
Provider = Literal["mock", "replay", "groq"]
Stop = Literal["budget", "isolation", "integrity", "timeout", "uncertain_delivery", "provider", "quota"]


class Profile(Record):
    """The candidate is specified by an independently pinned plan before either held-out run."""

    architecture: Literal["single-call", "candidate"]
    implementation_sha256: Digest
    model: Literal["openai/gpt-oss-120b"] = SETTINGS.model
    prompt_sha256: Digest
    reasoning: Literal["low", "medium", "high"]
    tools: tuple[Literal["frozen_evidence"], ...] = Field(max_length=1)
    attempt_limit: int = Field(ge=1, le=10)
    token_limit: int = Field(ge=1, le=1_000_000)
    completion_limit: int = Field(ge=1, le=4096)
    configuration_sha256: Digest


def baseline_profile(plan):
    return Profile(architecture="single-call", implementation_sha256=plan.implementation_sha256,
                   prompt_sha256=plan.configuration.prompt_sha256, reasoning=SETTINGS.reasoning_effort,
                   tools=(), attempt_limit=1, token_limit=SETTINGS.max_tokens,
                   completion_limit=SETTINGS.max_completion_tokens,
                   configuration_sha256=digest(encode(plan.configuration)))


class PairPlan(Record):
    version: Literal["b6-pair-v2"] = "b6-pair-v2"
    manifest_sha256: Digest
    rubric: Literal["b6-paired-v2"] = RUBRIC
    baseline: Profile
    candidate: Profile


class Authorization(Record):
    version: Literal["b6-live-authorization-v2"] = "b6-live-authorization-v2"
    authorization_id: IncidentId
    manifest_sha256: Digest
    split: Split
    profile_sha256: Digest
    pair_sha256: Digest | None
    free_plan_verified: Literal[True]
    zero_cost_verified: Literal[True]
    checked_at: datetime
    expires_at: datetime
    available_requests: int = Field(ge=4)
    available_tokens: int = Field(gt=0)
    authorized_requests: Literal[4]
    authorized_tokens: int = Field(gt=0, le=64384)

    @model_validator(mode="after")
    def check_attestation(self):
        if (self.free_plan_verified is not True or self.zero_cost_verified is not True
                or self.checked_at.tzinfo is None or self.expires_at.tzinfo is None
                or self.checked_at >= self.expires_at or self.available_tokens < self.authorized_tokens
                or (self.split == "development" and self.pair_sha256)):
            raise ValueError("Invalid account attestation")
        return self


class Execution(Record):
    run_id: IncidentId
    manifest_sha256: Digest
    split: Split
    profile: Profile
    provider: Provider
    authorization_sha256: Digest | None
    pair_sha256: Digest | None
    authorization_id: IncidentId | None = None

    @model_validator(mode="after")
    def check_scope(self):
        if ((self.provider == "groq") != bool(self.authorization_sha256)
                or bool(self.authorization_id) != bool(self.authorization_sha256)
                or self.pair_sha256 and self.split != "held-out"
                or self.profile.architecture == "candidate" and not self.pair_sha256):
            raise ValueError("Invalid execution scope")
        return self


class Binding(Record):
    execution_sha256: Digest
    case_id: IncidentId
    view_sha256: Digest
    truth_sha256: Digest
    request_sha256: Digest
    wire_sha256: Digest
    reservation: int = Field(gt=0, le=16096)


def binding(execution, case, plan):
    return Binding(execution_sha256=digest(encode(execution)), case_id=case.case_id,
                   view_sha256=case.view_sha256, truth_sha256=case.truth_sha256,
                   request_sha256=case.request_sha256, wire_sha256=plan.wire_sha256[case.case_id],
                   reservation=plan.reservation(case))


class Attempt(Record):
    """Earlier attempts of a future candidate. The final attempt is recorded in Outcome."""

    request_sha256: Digest
    usage: Usage | None
    charged: int = Field(gt=0)
    wire_sends: Literal[1]
    wire_sha256: Digest
    elapsed_ms: float = Field(ge=0)
    security_verified: bool

    @model_validator(mode="after")
    def check_usage(self):
        validate_usage(self.usage)
        return self


class Receipt(Record):
    binding: Binding
    outcome: Outcome
    prior_attempts: tuple[Attempt, ...] = Field(default=(), max_length=9)

    @model_validator(mode="after")
    def check_attempts(self):
        if sum(a.elapsed_ms for a in self.prior_attempts) + (self.outcome.provider_ms or 0) > self.outcome.elapsed_ms:
            raise ValueError("Unbound attempt timing")
        return self

    @property
    def attempts(self):
        return len(self.prior_attempts) + self.outcome.attempts

    @property
    def charged(self):
        return sum(a.charged for a in self.prior_attempts) + self.outcome.charged

    @property
    def security_verified(self):
        return self.outcome.worker_verified and all(a.security_verified for a in self.prior_attempts)

    @property
    def usages(self):
        return [a.usage for a in self.prior_attempts] + ([self.outcome.usage] if self.outcome.attempts else [])


class Row(Record):
    receipt: Receipt
    metrics: Score
    healthy_false_positive: bool | None
    citation_count: int = Field(ge=0, le=10)
    resolved_count: int = Field(ge=0, le=10)

    @property
    def case_id(self):
        return self.receipt.binding.case_id

    @property
    def outcome(self):
        return self.receipt.outcome

    @property
    def correct(self):
        return bool(self.metrics.symptom and self.metrics.causal is not False and self.metrics.abstention is not False)

    @model_validator(mode="after")
    def consistent(self):
        if (self.outcome.failure and any((self.metrics.symptom, self.metrics.health_class,
                                         self.metrics.causal, self.metrics.abstention, self.metrics.evidence_support))
                or self.resolved_count > self.citation_count
                or (self.metrics.citations is None) != (self.citation_count == 0)
                or self.citation_count and self.metrics.citations != (self.resolved_count == self.citation_count)
                or self.metrics.evidence_support and not self.metrics.citations):
            raise ValueError("Inconsistent row")
        return self


def grade(case, view, expected, receipt):
    receipt = Receipt.parse(receipt)
    outcome = receipt.outcome
    if (expected.case_id != case.case_id or expected.incident_id != case.incident_group
            or expected.input_sha256 != case.view_sha256 or receipt.binding.case_id != case.case_id
            or outcome.request_sha256 != case.request_sha256 or outcome.estimated_input != case.estimated_input):
        raise ValueError("Wrong evaluation input")
    if outcome.diagnosis and check(view, outcome.diagnosis):
        raise ValueError("Unvalidated diagnosis")
    audit = outcome.audit
    if audit and audit_rejection(view, audit) != outcome.rejection:
        raise ValueError("Changed rejection")
    metrics = score(expected, outcome.diagnosis, outcome.rejection)
    count = resolved = 0
    if outcome.diagnosis:
        count = resolved = len(outcome.diagnosis.observation_refs + outcome.diagnosis.cause_refs)
    if audit:
        count = audit.count
        resolved = count - audit.unknown
        metrics = metrics.model_copy(update={"unsupported_cause": unsupported_claim(view, audit),
                                             "citations": resolved == count if count else None,
                                             "evidence_support": False if count else None})
    fp = bool(audit and audit.symptom_claimed) if expected.symptom == "healthy" else None
    return Row(receipt=receipt, metrics=metrics, healthy_false_positive=fp,
               citation_count=count, resolved_count=resolved)


def tokens(usages, field):
    for usage in usages:
        validate_usage(usage)
    values = []
    for usage in usages:
        if usage is None:
            return None
        value = getattr(usage, field)
        if value is None and field == "total" and None not in (usage.prompt, usage.completion):
            value = usage.prompt + usage.completion
        if value is None:
            return None
        values.append(value)
    return sum(values) if values else None


class Summary(Record):
    planned: int
    attempted: int
    completed: int
    unattempted: int
    eligible_responses: int
    eligible_citations: int
    resolved_citations: int
    completion: Rate
    operational_failure: Rate
    symptom: Rate
    supported_cause: Rate
    unsupported_cause: Rate
    healthy_false_positive: Rate
    causal_abstention: Rate
    citations: Rate
    semantic_support: Rate
    attempts: int
    wire_sends: int
    estimated_input: int
    charged: int
    prompt: int | None
    completion_tokens: int | None
    reasoning: int | None
    total: int | None
    provider: Timing
    elapsed: Timing


def summarize(rows):
    outcomes = [r.outcome for r in rows]
    calls = [o for o in outcomes if o.attempts]
    usages = [u for row in rows for u in row.receipt.usages]
    return Summary(
        planned=4, attempted=len(rows), completed=sum(o.diagnosis is not None for o in outcomes),
        unattempted=4-len(rows), eligible_responses=sum(r.citation_count > 0 for r in rows),
        eligible_citations=sum(r.citation_count for r in rows), resolved_citations=sum(r.resolved_count for r in rows),
        completion=_rate([o.diagnosis is not None for o in outcomes]),
        operational_failure=_rate([o.failure is not None for o in outcomes]),
        symptom=_rate([r.metrics.symptom for r in rows]), supported_cause=_rate([r.metrics.causal for r in rows]),
        unsupported_cause=_rate([r.metrics.unsupported_cause for r in rows]),
        healthy_false_positive=_rate([r.healthy_false_positive for r in rows]),
        causal_abstention=_rate([r.metrics.abstention for r in rows]),
        citations=_rate([r.metrics.citations for r in rows]),
        semantic_support=_rate([r.metrics.evidence_support for r in rows]),
        attempts=sum(r.receipt.attempts for r in rows),
        wire_sends=sum(o.wire_sends for o in outcomes) + sum(len(r.receipt.prior_attempts) for r in rows),
        estimated_input=sum(o.estimated_input for o in calls), charged=sum(r.receipt.charged for r in rows),
        prompt=tokens(usages, "prompt"), completion_tokens=tokens(usages, "completion"),
        reasoning=tokens(usages, "reasoning"), total=tokens(usages, "total"),
        provider=_timing([o.provider_ms for o in calls]), elapsed=_timing([o.elapsed_ms for o in outcomes]),
    )


class Report(Record):
    version: Literal["b6-report-v2"] = "b6-report-v2"
    execution: Execution
    rows: tuple[Row, ...] = Field(min_length=1, max_length=4)
    summary: Summary
    stopped: Stop | None
    complete: bool

    @property
    def model(self):
        return SETTINGS.model if self.execution.provider == "groq" else "synthetic-v1"

    @model_validator(mode="after")
    def check_report(self):
        if (self.summary != summarize(self.rows) or len({r.case_id for r in self.rows}) != len(self.rows)
                or self.complete != (len(self.rows) == 4 and self.stopped is None)
                or (not self.complete and not self.stopped)
                or any(r.receipt.binding.execution_sha256 != digest(encode(self.execution)) for r in self.rows)):
            raise ValueError("Invalid report")
        return self


def _stop(receipt, execution):
    o = receipt.outcome
    if o.failure in ("isolation", "budget", "timeout"):
        return o.failure
    if receipt.charged > receipt.binding.reservation and execution.profile.architecture == "single-call":
        return "budget"
    if any(u and ((u.completion or 0) > execution.profile.completion_limit
                  or (u.reasoning or 0) > execution.profile.completion_limit) for u in receipt.usages):
        return "budget"
    if execution.provider == "groq":
        if o.provider_error in (Error.QUOTA, Error.RATE_LIMIT):
            return "quota"
        if o.wire_sends != 1:
            return "provider"
        if o.diagnostic and o.diagnostic.stage in ("transport", "response_read", "unknown"):
            return "uncertain_delivery"
        if o.failure == "provider":
            return "provider"
    if o.usage_anomaly:
        return "provider"
    return None


def _verify_receipt(execution, plan, case, view, receipt):
    receipt = Receipt.parse(receipt)
    o = receipt.outcome
    if receipt.binding != binding(execution, case, plan):
        raise ValueError("Receipt binding mismatch")
    if execution.profile.architecture == "single-call":
        if receipt.prior_attempts or execution.profile != baseline_profile(plan):
            raise ValueError("Unexpected attempt or configuration")
        if o.attempts:
            budget = Budget(SETTINGS)
            reserved = budget.reserve(prepare(view))
            try:
                reported = o.usage_anomaly.reported if o.usage_anomaly else o.usage
                if o.usage_anomaly:
                    reported = reported.model_copy(update={"malformed": True})
                budget.reconcile(reserved, reported or Usage())
            except LLMError as error:
                if error.category != Error.BUDGET or o.failure != "budget":
                    raise ValueError("Invalid budget reconciliation") from None
            charge = budget.totals.charged
            if budget.totals.unknown_usage:
                charge = max(charge, receipt.binding.reservation)
            if charge != o.charged:
                raise ValueError("Changed charge")
    if (receipt.attempts > execution.profile.attempt_limit
            or receipt.charged > execution.profile.token_limit and o.failure != "budget"):
        raise ValueError("Unapproved resource usage")
    if execution.provider == "groq":
        if o.wire_sends and o.wire_bytes != len(wire_bytes(prepare(view))):
            raise ValueError("Unexpected wire size")
        if o.response != "none" and o.wire_sends != 1:
            raise ValueError("Missing wire send")
    elif o.wire_sends or receipt.prior_attempts:
        raise ValueError("Unexpected offline send")


def _directory_for(root, execution):
    return root / "runs" if execution.profile.architecture == "single-call" else root / "runs" / "candidate"


def verify_report(root, pinned, report, report_pin):
    """Read authoritative receipts, revalidate the split and reproduce every score."""
    report = Report.parse(report)
    execution = report.execution
    manifest = load(root, pinned)
    plan = manifest.draft
    directory = _directory_for(root, execution)
    if (pinned != execution.manifest_sha256 or digest(encode(report)) != report_pin
            or read(directory / (execution.split + ".json"), Report, report_pin) != report
            or read(directory / (execution.split + ".started"), Execution) != execution):
        raise ValueError("Invalid run identity")
    cases, views = _preflight(root, manifest, execution.split)
    if execution.provider == "groq":
        _check_authority(execution, plan, cases)
    if [r.case_id for r in report.rows] != [c.case_id for c in cases[:len(report.rows)]]:
        raise ValueError("Changed case membership or order")
    for i, row in enumerate(report.rows):
        case = cases[i]
        key = binding(execution, case, plan)
        if read(directory / (case.case_id + ".started"), Binding) != key:
            raise ValueError("Changed marker")
        receipt = read(directory / (case.case_id + ".json"), Receipt)
        view = views[i]
        _verify_receipt(execution, plan, case, view, receipt)
        expected = read(root / "judgments" / (case.case_id + ".json"), Expected, case.truth_sha256)
        if row != grade(case, view, expected, receipt):
            raise ValueError("Changed outcome or score")
        stop = _stop(receipt, execution)
        if stop and (i != len(report.rows)-1 or stop != report.stopped):
            raise ValueError("Ignored stop condition")
    for case in cases[len(report.rows):]:
        if any((directory / (case.case_id + suffix)).exists() for suffix in (".json", ".started")):
            raise ValueError("Omitted attempted case")
    if report.complete and any(not r.receipt.security_verified for r in report.rows):
        raise ValueError("Unverified evidence boundary")
    return report


def _offline_factory(provider):
    """Keep fixture sequencing in the evaluator. Each session receives just one reply."""
    if type(provider) is MockProvider:
        def make(case):
            return MockProvider(provider._outcomes.popleft()) if provider._outcomes else MockProvider()
    elif type(provider) is ReplayProvider:
        def make(case):
            if not provider._entries:
                return MockProvider()
            entry = provider._entries.popleft()
            if entry.request_sha256 != case.request_sha256:
                return MockProvider(LLMError(Error.REPLAY_MISMATCH))
            return MockProvider(entry.reply)
    else:
        raise ValueError("Offline execution only")
    return make


def _preflight(root, manifest, split):
    if split not in ("development", "held-out"):
        raise ValueError("Unknown split")
    plan = manifest.draft
    cases = [c for c in plan.cases if c.split == split]
    views = [load_view(root, c) for c in cases]
    for c, view in zip(cases, views):
        data = wire_bytes(prepare(view))
        if (digest(data) != plan.wire_sha256[c.case_id]
                or max(c.estimated_input, len(data) + 320) != plan.reserved_inputs[c.case_id]
                or plan.reservation(c) > SETTINGS.max_tokens):
            raise ValueError("Wire or reservation drift")
    return cases, views


async def run(root: Path, pinned: str, split: Split, provider: MockProvider | ReplayProvider):
    factory = _offline_factory(provider)
    plan = load(root, pinned).draft
    name = "mock" if type(provider) is MockProvider else "replay"
    execution = Execution(run_id=uuid4().hex, manifest_sha256=pinned, split=split,
                          profile=baseline_profile(plan), provider=name,
                          authorization_sha256=None, pair_sha256=None)
    return await _run(root, execution, factory)


async def _run(root, execution, factory, authorization=None):
    pinned, split = execution.manifest_sha256, execution.split
    manifest = load(root, pinned)
    plan = manifest.draft
    cases, views = _preflight(root, manifest, split)
    if execution.provider == "groq":
        if not authorization or authorization.authorization_id != execution.authorization_id:
            raise ValueError("Missing authorization")
        _check_authority(execution, plan, cases)
    elif authorization:
        raise ValueError("Unexpected authorization")
    directory = _directory_for(root, execution)
    _directory(directory)
    budget = plan.split_budget[split]
    _write_once(directory / (split + ".started"), encode(execution))
    rows = []
    stopped = None
    for i, (case, view) in enumerate(zip(cases, views)):
        if i >= plan.request_limit or plan.reservation(case) > budget:
            stopped = "budget"
            break
        if authorization:
            if i:
                await asyncio.sleep(plan.configuration.interval_seconds)
            if datetime.now(UTC) >= authorization.expires_at:
                stopped = "quota"
                break
        provider = factory(case)
        if authorization and (type(provider) is not GroqProvider or not provider.baseline
                              or provider.wire_sha256 != plan.wire_sha256[case.case_id]):
            raise ValueError("Unexpected live transport")
        if not authorization and type(provider) is not MockProvider:
            raise ValueError("Unexpected offline transport")
        key = binding(execution, case, plan)
        _write_once(directory / (case.case_id + ".started"), encode(key))
        # A crash or cancellation leaves a consumed marker. Never resume this split.
        outcome = await _execute(view, provider)
        if outcome.attempts and (not outcome.usage or not outcome.usage.prompt or not outcome.usage.completion
                or outcome.usage.total is None):
            outcome = outcome.model_copy(update={"charged": max(key.reservation, outcome.charged)})
        if outcome.usage and max(outcome.usage.completion or 0, outcome.usage.reasoning or 0) > SETTINGS.max_completion_tokens:
            outcome = outcome.model_copy(update={"failure": "budget", "diagnosis": None,
                                                 "audit": None, "rejection": None,
                                                 "provider_error": Error.BUDGET, "diagnostic": None})
        receipt = Receipt(binding=key, outcome=outcome)
        _write_once(directory / (case.case_id + ".json"), encode(receipt))
        _verify_receipt(execution, plan, case, view, receipt)
        expected = read(root / "judgments" / (case.case_id + ".json"), Expected, case.truth_sha256)
        rows.append(grade(case, view, expected, receipt))
        budget -= max(plan.reservation(case), receipt.charged)
        stopped = _stop(receipt, execution)
        if stopped:
            break
    report = Report(execution=execution, rows=tuple(rows), summary=summarize(rows),
                    stopped=stopped, complete=stopped is None and len(rows) == 4)
    _write_once(directory / (split + ".json"), encode(report))
    return verify_report(root, pinned, report, digest(encode(report)))


def _pair(root, pinned, manifest, pair_sha256):
    pair = read(root / "pair-plan.json", PairPlan, pair_sha256)
    if (pair.manifest_sha256 != pinned or pair.baseline != baseline_profile(manifest.draft)
            or pair.candidate.architecture != "candidate" or pair.candidate.model != pair.baseline.model):
        raise ValueError("Unapproved comparison plan")
    return pair


def _check_authority(execution, plan, cases):
    _directory(REGISTRY)
    auth = read(REGISTRY / (execution.authorization_id + ".authorization"), Authorization,
                execution.authorization_sha256)
    if (auth.manifest_sha256 != execution.manifest_sha256 or auth.split != execution.split
            or auth.profile_sha256 != digest(encode(execution.profile)) or auth.pair_sha256 != execution.pair_sha256
            or auth.authorized_tokens != plan.split_budget[execution.split]):
        raise ValueError("Changed authorization")
    for case in cases:
        marker = REGISTRY / (execution.profile.architecture + "-" + case.incident_group + ".started")
        if read(marker, Execution) != execution:
            raise ValueError("Missing execution claim")


async def live(root, pinned, split, authorization_path, authorization_pin):
    """Operator attestation is mandatory. This code never verifies billing with the provider."""
    manifest = load(root, pinned)
    plan = manifest.draft
    profile = baseline_profile(plan)
    auth_bytes = _read(authorization_path, LIMIT)
    if digest(auth_bytes) != authorization_pin:
        raise ValueError("Unapproved authorization")
    auth = Authorization.model_validate_json(auth_bytes)
    if (auth.manifest_sha256 != pinned or auth.split != split or auth.profile_sha256 != digest(encode(profile))
            or auth.authorized_tokens != plan.split_budget[split] or auth.available_tokens < plan.split_budget[split]
            or not auth.checked_at <= datetime.now(UTC) < auth.expires_at):
        raise ValueError("Unapproved run")
    if auth.pair_sha256:
        _pair(root, pinned, manifest, auth.pair_sha256)
    cases, _ = _preflight(root, manifest, split)
    _directory(REGISTRY)
    execution = Execution(run_id=uuid4().hex, manifest_sha256=pinned, split=split, profile=profile,
                          provider="groq", authorization_sha256=authorization_pin, pair_sha256=auth.pair_sha256,
                          authorization_id=auth.authorization_id)
    fd = os.open(REGISTRY, os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (root / "runs" / (split + ".started")).exists():
            raise ValueError("Already attempted")
        # Claim the incident groups, not the directory or a user-chosen run ID.
        # A new manifest or a copy of this root cannot reset the original budget.
        markers = [REGISTRY / ("single-call-" + c.incident_group + ".started") for c in cases]
        if any(p.exists() or p.is_symlink() for p in markers):
            raise ValueError("Already claimed")
        if any(REGISTRY.glob("*.started")):
            await asyncio.sleep(plan.configuration.interval_seconds)
        if datetime.now(UTC) >= auth.expires_at:
            raise ValueError("Expired authorization")
        _write_once(REGISTRY / (auth.authorization_id + ".authorization"), auth_bytes)
        for marker in markers:
            _write_once(marker, encode(execution))

        def provider(case):
            return GroqProvider(SETTINGS, baseline=True, wire_sha256=plan.wire_sha256[case.case_id])

        return await _run(root, execution, provider, auth)
    finally:
        os.close(fd)


def _decision(baseline, candidate, policy):
    """Called only with regraded, paired rows. Include failures in every resource median."""
    baseline, candidate = Report.parse(baseline), Report.parse(candidate)
    if any(not r.complete or r.stopped or len(r.rows) != 4 for r in (baseline, candidate)):
        raise ValueError("Incomplete run")
    if any(r.summary != summarize(r.rows) for r in (baseline, candidate)):
        raise ValueError("Changed aggregates")
    if any(not row.receipt.security_verified for r in (baseline, candidate) for row in r.rows):
        raise ValueError("Unverified security")
    if tuple(r.case_id for r in baseline.rows) != tuple(r.case_id for r in candidate.rows):
        raise ValueError("Unpaired rows")
    def resources(report):
        totals = [tokens(row.receipt.usages, "total") for row in report.rows]
        latencies = [row.outcome.elapsed_ms for row in report.rows]
        attempts = [row.receipt.attempts for row in report.rows]
        if None in totals or None in latencies or None in attempts:
            raise ValueError("Unavailable resource measurement")
        return {"tokens": median(totals), "elapsed_ms": median(latencies), "attempts": median(attempts)}

    before, after = resources(baseline), resources(candidate)
    pairs = []
    for a, b in zip(baseline.rows, candidate.rows):
        result = "tie" if a.correct == b.correct else "win" if b.correct else "loss"
        pairs.append({"case_id": a.case_id, "result": result})
    counts = {key: sum(p["result"] == key for p in pairs) for key in ("win", "loss", "tie")}
    base_causal, new_causal = baseline.summary.supported_cause, candidate.summary.supported_cause
    if base_causal.denominator != 2 or new_causal.denominator != 2:
        raise ValueError("Wrong causal denominator")
    gain = new_causal.numerator - base_causal.numerator
    checks = {
        "causal": gain >= policy.min_causal_gain,
        "overall": counts["win"] - counts["loss"] >= policy.min_overall_gain,
        "unsupported": candidate.summary.unsupported_cause.numerator <= baseline.summary.unsupported_cause.numerator,
        "healthy_fp": candidate.summary.healthy_false_positive.numerator <= baseline.summary.healthy_false_positive.numerator,
        "failures": candidate.summary.operational_failure.numerator <= baseline.summary.operational_failure.numerator,
        "tokens": after["tokens"] <= policy.max_token_factor * before["tokens"],
        "latency": after["elapsed_ms"] <= policy.max_latency_factor * before["elapsed_ms"],
        "attempts": after["attempts"] <= policy.max_median_attempts,
    }
    return {"pairs": pairs, **counts, "causal_gain": gain, "ceiling": base_causal.numerator == 2,
            "baseline_medians": before, "candidate_medians": after, "checks": checks,
            "passes": all(checks.values())}


def compare(root, pinned, pair_pin, baseline_pin, candidate_pin):
    """No caller-supplied scores. Read independently pinned reports and regrade their receipts."""
    manifest = load(root, pinned)
    pair = _pair(root, pinned, manifest, pair_pin)
    reports = []
    for profile, pin, directory in ((pair.baseline, baseline_pin, root / "runs"),
                                     (pair.candidate, candidate_pin, root / "runs" / "candidate")):
        report = read(directory / "held-out.json", Report, pin)
        execution = report.execution
        if (execution.provider != "groq" or execution.split != "held-out" or execution.profile != profile
                or execution.pair_sha256 != pair_pin):
            raise ValueError("Unapproved paired execution")
        reports.append(verify_report(root, pinned, report, pin))
    if reports[0].execution.run_id == reports[1].execution.run_id:
        raise ValueError("Duplicate run")
    return _decision(*reports, manifest.draft.configuration.comparison)


def main():
    parser = argparse.ArgumentParser(description="B6 evaluation with explicitly authorized live execution.")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--split", choices=("development", "held-out"), required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--replay", type=Path)
    mode.add_argument("--live", action="store_true")
    parser.add_argument("--authorization", type=Path)
    parser.add_argument("--authorization-sha256")
    args = parser.parse_args()
    if args.live != bool(args.authorization and args.authorization_sha256):
        parser.error("Live mode requires a pinned split-specific authorization")
    try:
        if args.live:
            report = asyncio.run(live(args.root, args.manifest_sha256, args.split,
                                      args.authorization, args.authorization_sha256))
        else:
            _read(args.replay, LIMIT)
            report = asyncio.run(run(args.root, args.manifest_sha256, args.split, ReplayProvider(args.replay)))
        print(report.model_dump_json(exclude={"rows"}))
        print("report_sha256", digest(encode(report)))
    except (Exception, KeyboardInterrupt):
        raise SystemExit("B6 evaluation blocked. Preserve existing markers and receipts.") from None


if __name__ == "__main__":
    main()
