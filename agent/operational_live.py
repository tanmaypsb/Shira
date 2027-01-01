"""Explicit C5 acceptance in owner-pinned isolated labs. No recovery authority."""

import argparse
import asyncio
from datetime import timedelta
from hashlib import sha256
from pathlib import Path
import sys
from time import monotonic
from typing import Literal
from uuid import uuid4

from pydantic import AwareDatetime, Field, model_validator

from agent import operational, operational_rag
from agent.baseline.contracts import Digest, IncidentId, Record
from agent.budget import estimate
from agent.causal import investigator as single
from agent.contracts import Error, LLMError, Usage
from agent.groq import GroqProvider
from agent.offline import fingerprint
from agent.operational_context import Pin
from agent.recovery import investigator as outage
from agent.recovery.controller import Journal, now
from agent.recovery.docker import _Docker
from agent.recovery.evidence import FAMILY, Outage, Workload, digest, require, utc
from agent.recovery.storage import Ledger, _private, _publish, _read, _record, _sync, _write
from agent.recovery.workflow import Workflow

CASES = ("healthy", "context", "outage")
LIMITS = (7288, 7593, 6356)
PIN = Pin(generation="f08c9d550bf948fdbeb378994c5a71a0",
          manifest="6c1c3456e2a93e630f90fac4aa3922461f6e7c03209e538974cc539d7d0ec8a1")
SPACING = timedelta(seconds=65)


class Plan(Record):
    version: Literal["c5-acceptance-v1"] = "c5-acceptance-v1"
    session: IncidentId
    lab: Digest
    expires: AwareDatetime
    model: Literal["openai/gpt-oss-120b"] = single.SETTINGS.model
    reasoning: Literal["medium"] = single.SETTINGS.reasoning_effort
    completion: Literal[4096] = single.SETTINGS.max_completion_tokens
    attempts: Literal[3] = 3
    spacing: Literal[65] = 65
    reservations: tuple[int, int, int] = LIMITS
    total: Literal[21237] = sum(LIMITS)
    billing: Literal["owner_attested_free_only"] = "owner_attested_free_only"
    generation: Pin = PIN
    scenarios: tuple[str, str, str] = CASES
    retries: Literal[0] = 0
    timeout_seconds: Literal[30] = 30

    @model_validator(mode="after")
    def check(self):
        utc(self.expires)
        require(self.reservations == LIMITS and self.generation == PIN and self.scenarios == CASES)
        return self


class Continuation(Record):
    """One unused outage slot from an expired, cleaned, healthy-only run."""
    version: Literal["c5-outage-continuation-v1"] = "c5-outage-continuation-v1"
    session: IncidentId
    lab: Digest
    expires: AwareDatetime
    source: IncidentId
    source_plan: Digest
    source_receipt: Digest
    source_cleanup: Digest
    scenario: Literal["outage"] = "outage"
    model: Literal["openai/gpt-oss-120b"] = single.SETTINGS.model
    reasoning: Literal["medium"] = single.SETTINGS.reasoning_effort
    completion: Literal[4096] = 4096
    attempts: Literal[1] = 1
    total: Literal[6356] = 6356
    spacing: Literal[65] = 65
    retries: Literal[0] = 0
    timeout_seconds: Literal[30] = 30
    billing: Literal["owner_attested_free_only"] = "owner_attested_free_only"


class Claim(Record):
    plan: Digest
    scenario: Literal["healthy", "context", "outage"]
    at: AwareDatetime
    evidence: Digest
    previous: Digest | None


class Receipt(Record):
    claim: Digest
    ended: AwareDatetime
    request: Digest | None
    attempts: Literal[0, 1]
    sends: Literal[0, 1]
    estimated_input: int = Field(ge=0, le=3904)
    reserved: int = Field(ge=0, le=8000)
    charged: int = Field(ge=0)
    usage: Usage | None
    provider_ms: float = Field(ge=0)
    outcome: Literal["accepted", "inconclusive", "failed", "cancelled"]
    error: Error | None
    report: Digest | None
    context: Literal["reads_database"] | None = None
    retrieval_ms: float = Field(ge=0, default=0)

    @model_validator(mode="after")
    def check(self):
        utc(self.ended)
        require(self.sends <= self.attempts and bool(self.attempts) == bool(self.request)
                and bool(self.attempts) == bool(self.reserved))
        if self.outcome == "accepted":
            require(self.attempts == self.sends == 1 and self.error is None and self.report
                    and self.usage and self.usage.prompt and self.usage.completion
                    and self.usage.completion <= 4096 and self.charged == self.usage.total <= self.reserved)
            single.validate_usage(self.usage)
        return self


def _plan(ledger):
    lab = ledger.lab
    require(lab.version == "c4-isolated-lab-v3")
    return Plan(session=lab.session, lab=digest(lab), expires=lab.expires)


def _directory(ledger):
    return ledger.root / ("c5-" + ledger.lab.session)


def _continuation(ledger, source):
    """Revalidate the source in the same root lock. Never write to its records."""
    old = Ledger(ledger.root, ledger.pins, source)
    require(old.lab.session != ledger.lab.session and old.lab.engine != ledger.lab.engine
            and old.lab.orders.container != ledger.lab.orders.container)
    original = _record(_directory(old) / "plan.json", Plan)
    require(original == _plan(old) and original.expires <= ledger.lab.issued)
    journal = Journal(old.root, old.pins, source)
    journal.load()
    resources = {e.name: e.identity for e in journal.events if e.step == "created"}
    require(journal.events[-1].step == "clean" and not journal.ids
            and journal.plan.lab(resources) == old.lab
            and any(e.step == "ready" for e in journal.events)
            and journal.events[-1].at <= ledger.lab.issued
            and not any(e.step in ("stopping", "stopped") for e in journal.events))
    require({p.name for p in old.path.iterdir()} == {"lab.json"})
    for path in (old.claim, old.root / ("wire-" + old.lab.orders.container + ".json"),
                 old.root / ("investigation-" + source + ".json")):
        require(not path.exists() and not path.is_symlink())
    previous = _prior(old, 2)
    require(previous.context == "reads_database")
    fresh = _plan(ledger)
    return Continuation(session=fresh.session, lab=fresh.lab, expires=fresh.expires, source=source,
                        source_plan=digest(original), source_receipt=digest(previous),
                        source_cleanup=digest(journal.events[-1])), previous


def _slot(ledger, source):
    return ledger.root / ("c5-continuation-" + source + ".claim")


def _authorization(ledger):
    path = _directory(ledger)
    _private(path, directory=True)
    plan = _record(path / "plan.json", Plan)
    require(plan == _plan(ledger))
    require(_read(ledger.pins / (plan.session + "-c5.sha256")) == (digest(plan) + "\n").encode())
    require(not any(path.glob(".pending-*")))
    return plan


def _binding(ledger):
    path = _directory(ledger)
    _private(path, directory=True)
    if not (path / "continuation.json").exists() and not (path / "continuation.json").is_symlink():
        return _authorization(ledger), None
    plan = _record(path / "continuation.json", Continuation)
    expected, previous = _continuation(ledger, plan.source)
    require(plan == expected and _record(_slot(ledger, plan.source), Continuation) == plan)
    require(_read(ledger.pins / (plan.session + "-c5.sha256")) == (digest(plan) + "\n").encode())
    require(not any(path.glob(".pending-*")))
    return plan, previous


def authorize(ledger, source=None):
    """Only the owner's interactive terminal can retain the free-only run binding."""
    require(sys.stdin.isatty() and sys.stdout.isatty())
    with ledger.lock():
        plan = _continuation(ledger, source)[0] if source else _plan(ledger)
        require(now() < plan.expires and not _directory(ledger).exists())
        if source:
            slot = _slot(ledger, source)
            require(not slot.exists() and not slot.is_symlink())
        print(plan.model_dump_json())
        phrase = "authorize free-only C5 " + digest(plan)
        require(input("Enter " + phrase + " to bind this exact plan\n") == phrase)
        require(now() < plan.expires)
        path = _directory(ledger)
        path.mkdir(mode=0o700)
        _sync(ledger.root)
        if source:
            _write(slot, plan)
        _write(path / ("continuation.json" if source else "plan.json"), plan)
        _publish(ledger.pins / (plan.session + "-c5.sha256"), (digest(plan) + "\n").encode())
        require(_binding(ledger)[0] == plan)


def _prior(ledger, index):
    path = _directory(ledger)
    plan, previous = _binding(ledger)
    first = 2 if isinstance(plan, Continuation) else 0
    require(first <= index <= 3)
    expected = {"continuation.json" if first else "plan.json"}
    for i in range(first, index):
        name = CASES[i]
        claim = _record(path / (name + ".claim"), Claim)
        receipt = _record(path / (name + ".json"), Receipt)
        require(claim.scenario == name and claim.plan == digest(plan) and claim.previous == (
            digest(previous) if previous else None))
        require(receipt.claim == digest(claim) and receipt.outcome == "accepted"
                and ledger.lab.issued <= claim.at <= receipt.ended < plan.expires and receipt.reserved <= LIMITS[i]
                and (not previous or claim.at >= previous.ended + SPACING))
        require((receipt.context == "reads_database") == (name == "context"))
        expected.update((name + ".claim", name + ".json"))
        previous = receipt
    require({file.name for file in path.iterdir()} == expected)
    return previous


class _Provider(GroqProvider):
    """Check the complete serialized envelope before the guarded SDK can send."""
    def __init__(self, index, expires):
        super().__init__(single.SETTINGS, baseline=True)
        self.index = index
        self.expires = expires
        self.request = None
        self.reserved = self.estimated = self.elapsed = 0
        self.usage = None
        self.error = None

    async def attempt(self, request):
        require(self.request is None and now() < self.expires and not request.tools)
        wire = operational._wire_payload(request, causal=False)
        estimated = estimate(request)
        reservation = max(estimated, len(wire) + 320) + 4096
        if reservation > LIMITS[self.index]:
            self.error = Error.BUDGET
            raise LLMError(self.error)
        self.estimated, self.reserved = estimated, reservation
        self.request = fingerprint(request)
        self.wire_sha256 = sha256(wire).hexdigest()
        started = monotonic()
        try:
            reply = await super().attempt(request)
            self.usage = reply.usage
            return reply
        except LLMError as exc:
            self.usage, self.error = exc.usage, exc.category
            raise
        finally:
            self.elapsed = (monotonic() - started) * 1000


def _healthy(lab, sample):
    """The lab collector already checked the exact trace, access peer, checkout and read."""
    sample = Workload.parse(sample)
    require(sample.lab_sha256 == digest(lab) and sample.status == 200
            and sample.client_result == "read_ok" and sample.body_sha256 == lab.fixture
            and sample.end <= now() <= sample.end + timedelta(seconds=90))
    return single.View(incident_id=uuid4().hex, reference_id=sample.http_ref,
                       evidence=single.Reference(gateway_status=200, orders_status=200,
                                                 operation="postgres_read", result="read_ok", http_status=None))


async def _run(ledger, index, evidence):
    path = _directory(ledger)
    name = CASES[index]
    with ledger.lock():
        previous = _prior(ledger, index)
        plan, _ = _binding(ledger)
        at = now()
        require(ledger.lab.issued <= at < plan.expires and (not previous or at >= previous.ended + SPACING))
        if index == 2:
            evidence = Outage.parse(evidence)
            require(evidence.lab == ledger.lab and ledger.read("capture.json", Outage) == evidence
                    and evidence.end <= at < evidence.end + timedelta(minutes=2))
        else:
            view = _healthy(ledger.lab, evidence)
        provider = _Provider(index, plan.expires)
        claim = Claim(plan=digest(plan), scenario=name, at=at, evidence=digest(evidence),
                      previous=digest(previous) if previous else None)
        _write(path / (name + ".claim"), claim)
    result = None
    context = None
    state = "failed"
    error = None
    try:
        if index == 2:
            result = await outage._investigate(evidence, provider)
            result.bind(evidence)
            state = "accepted" if result.answer.cause == FAMILY else "inconclusive"
        else:
            if index == 0:
                result = await single._execute(view, provider)
            else:
                context = operational_rag._Enrichment(PIN)
                projection = single.WorkerInput.model_validate_json(
                    '{"evidence":' + single.prepare(view).messages[-1].content + '}').evidence
                result = await context.investigate(view, projection, provider)
                require(context.status == "accepted" and len(context.context) == 1)
            error = result.provider_error
            require(result.worker_verified and result.diagnosis and result.diagnosis.outcome == "healthy"
                    and result.diagnosis.observation_refs == (view.reference_id,))
            state = "accepted"
        require(result.request_sha256 == provider.request and result.wire_sends == 1)
        if not (now() < plan.expires and provider.usage and provider.usage.total
                and provider.usage.prompt and provider.usage.completion
                and provider.usage.total == result.charged <= provider.reserved
                and provider.usage.completion <= 4096):
            state = "failed"
    except asyncio.CancelledError:
        state = "cancelled"
        raise
    except Exception:
        state = "failed"
        raise
    finally:
        receipt = Receipt(claim=digest(claim), ended=now(), request=provider.request,
                          attempts=int(provider.request is not None), sends=provider.wire_sends,
                          estimated_input=provider.estimated, reserved=provider.reserved,
                          charged=result.charged if result else max(provider.reserved, (
                              provider.usage.total or 0) if provider.usage else 0), usage=provider.usage,
                          provider_ms=provider.elapsed, outcome=state, error=error or provider.error,
                          report=digest(result) if result else None,
                          context=context.context[0].summary if context and context.context else None,
                          retrieval_ms=context.elapsed if context else 0)
        with ledger.lock():
            _write(path / (name + ".json"), receipt)
        print(name, receipt.model_dump_json(), flush=True)
    require(state == "accepted")
    return result


def verify_outage(ledger, evidence, report):
    """A live label alone cannot establish eligibility. Verify the complete pinned run."""
    if report.provider != "groq":
        require(not _directory(ledger).exists() and not _directory(ledger).is_symlink())
        return
    receipt = _prior(ledger, 3)
    claim = _record(_directory(ledger) / "outage.claim", Claim)
    require(claim.evidence == digest(evidence) and receipt.report == digest(report)
            and receipt.request == report.request_sha256 and receipt.usage == report.usage
            and receipt.charged == report.charged and receipt.sends == report.wire_sends
            and evidence.end <= claim.at <= receipt.ended <= evidence.end + timedelta(minutes=2))
    report.bind(evidence)


def _pin():
    path = Path.home() / ".local/state/shira-c2-owner-pins"
    _private(path, directory=True)
    require(_read(path / "generation.id") == (PIN.generation + "\n").encode()
            and _read(path / "manifest.sha256") == (PIN.manifest + "\n").encode())


async def healthy(ledger):
    _pin()
    journal = Journal.local(ledger.lab.session)
    with journal.lock():
        require(journal.events[-1].step == "ready" and journal.plan.lab(journal.ids) == ledger.lab)
    docker = _Docker(ledger.lab)
    for index in range(2):
        with ledger.lock():
            previous = _prior(ledger, index)
        if previous:
            await asyncio.sleep(max(0, (previous.ended + SPACING - now()).total_seconds()))
        async with asyncio.timeout(30):
            inspected = await docker.inspect(ledger.lab)
            require(inspected.state == "running" and inspected.readiness == "healthy")
            sample = await docker.workload(ledger.lab)
        result = await _run(ledger, index, sample)
        print(result.model_dump_json(), flush=True)


async def stopped(ledger):
    with ledger.lock():
        prior = _prior(ledger, 2)
        require(now() >= prior.ended + SPACING)
    journal = Journal.local(ledger.lab.session)
    print("READY for the single authorized stop. Waiting for its durable record.", flush=True)
    async with asyncio.timeout(180):
        while not (journal.path / "36.json").exists():
            await asyncio.sleep(0.2)
    flow = Workflow.local(ledger.lab.session)
    evidence = await flow.collect()
    print("C1 insufficient evidence: missing Orders server span, zero attempts. C4 outage verified.", flush=True)
    result = await _run(ledger, 2, evidence)
    with ledger.lock():
        verify_outage(ledger, evidence, result)
        _write(ledger.root / ("investigation-" + ledger.lab.session + ".json"), result)
    print(result.model_dump_json(), flush=True)
    print("Investigation", digest(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--authorize", action="store_true")
    mode.add_argument("--live", choices=("healthy", "outage"))
    parser.add_argument("--continue-from")
    args = parser.parse_args()
    if args.continue_from is not None and (not args.authorize or not args.continue_from):
        parser.error("--continue-from requires --authorize")
    ledger = Ledger.local(args.session)
    if args.authorize:
        authorize(ledger, args.continue_from)
    else:
        asyncio.run(healthy(ledger) if args.live == "healthy" else stopped(ledger))


if __name__ == "__main__":
    try:
        main()
    except (Exception, KeyboardInterrupt):
        sys.exit("C5 stopped. Preserve the private records. No replacement requests.")
