"""Single-use, development-only Groq execution for the separately pinned LangGraph profile."""

import argparse
import asyncio
from datetime import UTC, datetime, timedelta
import fcntl
import os
from pathlib import Path
import time
from typing import Literal
from uuid import uuid4

from pydantic import Field, model_validator

from agent.baseline.contracts import Digest, IncidentId, Record
from agent.causal import graph
from agent.config import groq_key
from agent.contracts import Error, LLMError
from agent.groq import GroqProvider
from evaluation.baseline.runner import _directory, _write_once
from evaluation.causal import benchmark as b, runner as v3
from . import runner

SPACING = 65
MAX_REQUESTS = 8
MAX_SECONDS = 4 * graph.LIVE_SECONDS + 3 * SPACING


class Authorization(Record):
    version: Literal["b6-langgraph-authorization-v1"]
    authorization_id: IncidentId
    manifest_sha256: Digest
    profile_sha256: Digest
    split: Literal["development"]
    free_plan_verified: Literal[True]
    zero_cost_verified: Literal[True]
    checked_at: datetime
    expires_at: datetime
    available_requests: int = Field(ge=MAX_REQUESTS)
    available_tokens: int = Field(gt=0)
    authorized_requests: Literal[8]
    authorized_tokens: int = Field(gt=0, le=64_000)

    @model_validator(mode="after")
    def attested(self):
        if (self.free_plan_verified is not True or self.zero_cost_verified is not True
                or self.checked_at.utcoffset() is None or self.expires_at.utcoffset() is None
                or self.expires_at <= self.checked_at or self.available_tokens < self.authorized_tokens):
            raise ValueError("Invalid account attestation")
        return self


class Claim(Record):
    binding: v3.Binding
    number: int = Field(ge=1, le=2)
    envelope: graph.Envelope
    reserved: int = Field(gt=0, le=64_000)
    previous_sha256: Digest | None
    started: float = Field(ge=0)
    case_started: float = Field(ge=0)
    utc: datetime


class AttemptReceipt(Record):
    binding: v3.Binding
    claim_sha256: Digest | None
    step: graph.Step
    finished: float = Field(ge=0)


def _now():
    return time.monotonic()


def _utc():
    return datetime.now(UTC)


def _preflight(root, pinned, profile_pin):
    plan, cases, views = runner._inputs(root, pinned)
    profile = runner.profile(plan, live=True)
    if b.digest(b.encode(profile)) != profile_pin or plan.configuration.interval_seconds != SPACING:
        raise ValueError("Unapproved profile or pacing")
    if profile.attempt_limit * len(cases) != MAX_REQUESTS:
        raise ValueError("Wrong request limit")
    envelopes = []
    for case, view in zip(cases, views):
        projected = graph.projection(view)
        items = tuple(graph.envelope(graph.request_for(projected, i), b.wire_bytes)
                      for i in range(profile.attempt_limit))
        if (items[0].wire_sha256 != plan.wire_sha256[case.case_id]
                or items[0].reservation != plan.reservation(case)
                or any(e.reservation > graph.CALL_RESERVATION for e in items)
                or sum(e.reservation for e in items) > profile.token_limit):
            raise ValueError("Unapproved request envelope")
        envelopes.append(items)
    return plan, cases, views, profile, envelopes


def _authorize(auth, pinned, profile_pin, envelopes):
    total = sum(e.reservation for pair in envelopes for e in pair)
    if (auth.manifest_sha256 != pinned or auth.profile_sha256 != profile_pin
            or auth.authorized_tokens != total or auth.authorized_requests != MAX_REQUESTS):
        raise ValueError("Authorization mismatch")


def _claim_path(directory, case, index):
    return directory / f"{case.case_id}.{index + 1}.started"


def _receipt_path(directory, case, index):
    return directory / f"{case.case_id}.{index + 1}.json"


class Dispatch:
    """Host-only journal and pacing state shared by every case under the registry lock."""

    now = staticmethod(_now)

    def __init__(self, directory, auth):
        self.directory = directory
        self.auth = auth
        self.count = 0
        self.reserved = 0
        self.last = None
        self.previous = None
        self.pending = None
        self.binding = None
        self.envelopes = ()

    async def pace(self, deadline):
        if self.last is None:
            return
        target = self.last + SPACING
        wait = target - self.now()
        if wait > 0:
            if target >= deadline or _utc() + timedelta(seconds=wait) >= self.auth.expires_at:
                raise TimeoutError
            await asyncio.sleep(wait)
        if self.now() < target:
            raise TimeoutError

    def provider(self, item, index):
        if item != self.envelopes[index] or self.pending is not None:
            raise ValueError("Unexpected request")
        return GroqProvider(graph.LIVE_SETTINGS, baseline=True, wire_sha256=item.wire_sha256)

    def begin(self, item, index, started, deadline):
        if (self.pending is not None or item != self.envelopes[index]
                or self.count >= self.auth.authorized_requests
                or self.reserved + item.reservation > self.auth.authorized_tokens):
            raise LLMError(Error.BUDGET)
        now = self.now()
        utc = _utc()
        if (now >= deadline or not self.auth.checked_at <= utc < self.auth.expires_at
                or self.last is not None and now - self.last < SPACING):
            raise TimeoutError
        claim = Claim(binding=self.binding, number=index + 1, envelope=item,
                      reserved=self.reserved + item.reservation, previous_sha256=self.previous,
                      case_started=started, started=now, utc=utc)
        data = b.encode(claim)
        _write_once(_claim_path(self.directory, self.binding, index), data)
        self.pending = b.digest(data)
        self.count += 1
        self.reserved = claim.reserved
        if self.now() >= deadline or _utc() >= self.auth.expires_at:
            raise TimeoutError

    def finish(self, step):
        if step.outcome.attempts and not self.pending:
            raise ValueError("Attempt without a claim")
        receipt = AttemptReceipt(binding=self.binding, claim_sha256=self.pending, step=step, finished=self.now())
        data = b.encode(receipt)
        _write_once(_receipt_path(self.directory, self.binding, step.number - 1), data)
        self.last = self.now()
        self.previous = b.digest(data)
        self.pending = None


def _verify_journal(directory, execution, auth, cases, envelopes, receipts, journal_pin):
    paths = {"development.started", "report.json"}
    previous = finished = None
    reserved = count = 0
    for case, pair, receipt in zip(cases, envelopes, receipts):
        paths.add(case.case_id + ".json")
        start = None
        for i, step in enumerate(receipt.result.steps):
            path = _receipt_path(directory, case, i)
            paths.add(path.name)
            item = b.read(path, AttemptReceipt)
            if item.step != step or item.binding != receipt.binding or step.envelope != pair[i]:
                raise ValueError("Changed attempt receipt")
            if item.claim_sha256:
                marker = _claim_path(directory, case, i)
                paths.add(marker.name)
                claim = b.read(marker, Claim, item.claim_sha256)
                reserved += step.envelope.reservation
                count += 1
                if start is None:
                    start = claim.case_started
                if (claim.binding != receipt.binding or claim.number != i + 1
                        or claim.envelope != step.envelope or claim.previous_sha256 != previous
                        or claim.reserved != reserved or not auth.checked_at <= claim.utc < auth.expires_at
                        or start != claim.case_started or not start <= claim.started < start + graph.LIVE_SECONDS
                        or finished is not None and claim.started - finished < SPACING
                        or item.finished < claim.started + (step.outcome.provider_ms or 0) / 1000
                        or not step.outcome.attempts and step.outcome.failure != "timeout"):
                    raise ValueError("Changed claim, timing or reservation")
            elif step.outcome.attempts:
                raise ValueError("Missing attempt claim")
            if start is not None and (item.finished - start) * 1000 > receipt.result.elapsed_ms:
                raise ValueError("Missing investigation time")
            previous = b.digest(path.read_bytes())
            finished = item.finished
    if (previous != journal_pin or count > auth.authorized_requests or reserved > auth.authorized_tokens
            or {f.name for f in directory.iterdir()} != paths
            or b.read(directory / "development.started", runner.Execution) != execution):
        raise ValueError("Unexpected execution inventory")


def verify_report(root, pinned, profile_pin, authorization_pin, report_pin):
    plan, cases, _, profile, envelopes = _preflight(root, pinned, profile_pin)
    directory = root / "runs" / "candidate"
    _directory(directory)
    _directory(v3.REGISTRY)
    report, receipts = runner._verify(root, pinned, directory, report_pin, live=True)
    execution = report.execution
    if execution.profile != profile or execution.authorization_sha256 != authorization_pin:
        raise ValueError("Unapproved execution")
    auth = b.read(v3.REGISTRY / ("candidate-" + execution.authorization_id + ".authorization"),
                  Authorization, authorization_pin)
    _authorize(auth, pinned, profile_pin, envelopes)
    if auth.authorization_id != execution.authorization_id:
        raise ValueError("Changed authorization ID")
    for case in cases:
        path = v3.REGISTRY / ("candidate-" + case.incident_group + ".started")
        if b.read(path, runner.Execution) != execution:
            raise ValueError("Missing candidate claim")
    _verify_journal(directory, execution, auth, cases, envelopes, receipts, report.journal_sha256)
    return report


async def live(root, pinned, profile_pin, authorization_path, authorization_pin):
    plan, cases, views, profile, envelopes = _preflight(root, pinned, profile_pin)
    auth = b.read(authorization_path, Authorization, authorization_pin)
    _authorize(auth, pinned, profile_pin, envelopes)
    _directory(v3.REGISTRY)
    _directory(root / "runs")
    groq_key()  # Check availability before consuming the one-use authorization.
    directory = root / "runs" / "candidate"
    execution = runner.Execution(version="b6-langgraph-live-v1", run_id=uuid4().hex, manifest_sha256=pinned,
                                 profile=profile, provider="groq", authorization_sha256=authorization_pin,
                                 authorization_id=auth.authorization_id)
    fd = os.open(v3.REGISTRY, os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        claims = [v3.REGISTRY / ("candidate-" + c.incident_group + ".started") for c in cases]
        approval = v3.REGISTRY / ("candidate-" + auth.authorization_id + ".authorization")
        baseline_approval = v3.REGISTRY / (auth.authorization_id + ".authorization")
        if any(p.exists() or p.is_symlink() for p in (directory, approval, baseline_approval, *claims)):
            raise ValueError("Already claimed")
        prior = any(v3.REGISTRY.glob("*.started"))
        now = _utc()
        window = MAX_SECONDS + (SPACING if prior else 0)
        if not auth.checked_at <= now or now + timedelta(seconds=window) >= auth.expires_at:
            raise ValueError("Insufficient authorization window")
        if prior:
            start = _now()
            await asyncio.sleep(SPACING)
            if _now() - start < SPACING:
                raise TimeoutError
        if _utc() + timedelta(seconds=MAX_SECONDS) >= auth.expires_at:
            raise ValueError("Insufficient remaining window")
        raw = authorization_path.read_bytes()
        if b.digest(raw) != authorization_pin:
            raise ValueError("Changed authorization")
        _write_once(approval, raw)
        for path in claims:
            _write_once(path, b.encode(execution))
        directory.mkdir(mode=0o700)
        _write_once(directory / "development.started", b.encode(execution))
        dispatch = Dispatch(directory, auth)
        rows, receipts = [], []
        for case, view, pair in zip(cases, views, envelopes):
            await dispatch.pace(float("inf"))
            dispatch.binding = v3.binding(execution, case, plan)
            dispatch.envelopes = pair
            result = await graph._investigate(view, None, b.wire_bytes, dispatch=dispatch)
            receipt = runner.Receipt(binding=dispatch.binding, result=result)
            _write_once(directory / (case.case_id + ".json"), b.encode(receipt))
            dispatch.last = dispatch.now()
            receipts.append(receipt)
            rows.append(runner._grade(root, execution, plan, case, view, receipt))
            if runner._stop(result, live=True):
                break
        report = runner._report(execution, rows, receipts, dispatch.previous)
        _write_once(directory / "report.json", b.encode(report))
        return verify_report(root, pinned, profile_pin, authorization_pin, b.digest(b.encode(report)))
    finally:
        os.close(fd)


def main():
    parser = argparse.ArgumentParser(description="Guarded LangGraph development evaluation")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--profile-sha256", required=True)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("preflight")
    execute = actions.add_parser("live")
    execute.add_argument("--authorization", type=Path, required=True)
    execute.add_argument("--authorization-sha256", required=True)
    verify = actions.add_parser("verify")
    verify.add_argument("--authorization-sha256", required=True)
    verify.add_argument("--report-sha256", required=True)
    args = parser.parse_args()
    common = args.root, args.manifest_sha256, args.profile_sha256
    try:
        if args.action == "preflight":
            _, cases, _, profile, envelopes = _preflight(*common)
            print("implementation_sha256", profile.implementation_sha256)
            for case, pair in zip(cases, envelopes):
                print(case.kind, *(s.reservation for s in pair))
            print("maximum_reservation", sum(e.reservation for pair in envelopes for e in pair))
            return
        if args.action == "live":
            report = asyncio.run(live(*common, args.authorization, args.authorization_sha256))
        else:
            report = verify_report(*common, args.authorization_sha256, args.report_sha256)
        print(report.model_dump_json(exclude={"rows"}))
        print("report_sha256", b.digest(b.encode(report)))
    except (Exception, KeyboardInterrupt, asyncio.CancelledError):
        raise SystemExit("Candidate blocked. Preserve all claims and receipts. Do not retry.") from None


if __name__ == "__main__":
    main()
