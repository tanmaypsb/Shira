"""Development-only candidate scoring and verification, separate from the frozen V3 runner."""

from importlib.metadata import version
import json
from pathlib import Path
from statistics import median
from typing import Literal
from uuid import uuid4

from pydantic import Field

from agent.baseline.contracts import Digest, IncidentId, Record
from agent.budget import Budget
from agent.causal import graph
from agent.causal.investigator import audit_rejection, check
from agent.contracts import Error, LLMError, Usage
from agent.offline import MockProvider, ReplayProvider
from evaluation.baseline.runner import _directory, _write_once
from evaluation.causal import benchmark as b, runner as v3


def profile(plan, *, live=False):
    """Bind candidate source, dependencies and graph limits separately from the frozen baseline."""
    sources = (Path(graph.__file__), Path(__file__))
    if live:
        sources += (Path(__file__).with_name("live.py"),)
    implementation = b.digest(b"".join(bytes.fromhex(b.digest(f.read_bytes())) for f in sources))
    limits = graph.LIVE_SETTINGS if live else graph.SETTINGS
    prompts = b.digest(json.dumps(graph.PROMPTS[:limits.max_attempts]).encode())
    settings = {
        "version": "b6-langgraph-live-v1" if live else "b6-langgraph-offline-v1",
        "baseline": plan.implementation_sha256,
        "configuration": b.digest(b.encode(plan.configuration)), "prompts": prompts,
        "langgraph": version("langgraph"), "settings": limits.model_dump(),
        "call_reservation": graph.CALL_RESERVATION, "deadline": graph.LIVE_SECONDS if live else graph.OVERALL_SECONDS,
        "transitions": 3 * limits.max_attempts - 1, "recursion_limit": 3 * limits.max_attempts,
        "feedback": "invalid_diagnosis",
    }
    if live:
        settings.update(interval_seconds=plan.configuration.interval_seconds, split="development",
                        authorization="b6-langgraph-authorization-v1", max_requests=8)
    return v3.Profile(architecture="candidate", implementation_sha256=implementation,
                      prompt_sha256=prompts, reasoning=graph.SETTINGS.reasoning_effort, tools=(),
                      attempt_limit=limits.max_attempts, token_limit=limits.max_tokens,
                      completion_limit=limits.max_completion_tokens,
                      configuration_sha256=b.digest(json.dumps(settings, sort_keys=True).encode()))


class Execution(Record):
    version: Literal["b6-langgraph-offline-v1", "b6-langgraph-live-v1"] = "b6-langgraph-offline-v1"
    run_id: IncidentId
    manifest_sha256: Digest
    split: Literal["development"] = "development"
    profile: v3.Profile
    provider: Literal["mock", "replay", "groq"]
    authorization_id: IncidentId | None = None
    authorization_sha256: Digest | None = None


class Receipt(Record):
    binding: v3.Binding
    result: graph.Result


class Row(Record):
    receipt_sha256: Digest
    score: v3.Row
    attempts: int
    reserved: int
    charged: int
    total_tokens: int | None
    elapsed_ms: float
    provider_ms: float | None
    security_verified: bool


class Report(Record):
    execution: Execution
    rows: tuple[Row, ...] = Field(min_length=1, max_length=4)
    summary: v3.Summary
    health_class: v3.Rate
    reserved: int
    complete: bool
    stopped: v3.Stop | None
    journal_sha256: Digest | None = None

    def resource_medians(self):
        """V3 resource inputs only. A development report cannot enter the held-out comparison."""
        if not self.complete or any(not row.security_verified or row.total_tokens is None for row in self.rows):
            raise ValueError("Incomplete resource measurements")
        return {"tokens": median(row.total_tokens for row in self.rows),
                "elapsed_ms": median(row.elapsed_ms for row in self.rows),
                "attempts": median(row.attempts for row in self.rows)}


def _verify_steps(view, result, *, live=False):
    """Reconstruct each envelope, charge and routing decision before scoring the terminal claim."""
    limits = graph.LIVE_SETTINGS if live else graph.SETTINGS
    deadline = graph.LIVE_SECONDS if live else graph.OVERALL_SECONDS
    if len(result.steps) > limits.max_attempts:
        raise ValueError("Excessive attempts")
    budget = Budget(limits)
    projection = graph.projection(view)
    reserved = 0
    for index, step in enumerate(result.steps):
        request = graph.request_for(projection, index)
        item = graph.envelope(request, b.wire_bytes)
        o = step.outcome
        if (step.number != index + 1 or step.feedback != ("invalid_diagnosis" if index else None)
                or item != step.envelope or item.request_sha256 != o.request_sha256
                or item.estimated_input != o.estimated_input):
            raise ValueError("Changed candidate attempt")
        if live:
            if (o.wire_sends and o.wire_bytes != item.wire_bytes
                    or o.response != "none" and o.wire_sends != 1
                    or o.attempts and not o.wire_sends and o.failure not in ("provider", "timeout")):
                raise ValueError("Unbound live response")
        elif o.wire_sends or o.wire_bytes or o.http_status is not None or o.response == "provider":
            raise ValueError("Unexpected offline send")
        if o.diagnosis and check(view, o.diagnosis):
            raise ValueError("Invalid diagnosis")
        if o.audit and audit_rejection(view, o.audit) != o.rejection:
            raise ValueError("Changed citation audit")
        if o.attempts:
            if item.reservation > graph.CALL_RESERVATION or reserved + item.reservation > limits.max_tokens:
                raise ValueError("Unreserved attempt")
            reserved += item.reservation
            usage = o.usage or Usage()
            if o.usage_anomaly:
                usage = o.usage_anomaly.reported.model_copy(update={"malformed": True})
            before = budget.totals.charged
            amount = budget.reserve(request)
            try:
                charge = budget.reconcile(amount, usage)
            except LLMError as error:
                if error.category != Error.BUDGET or o.failure != "budget":
                    raise ValueError("Bad budget reconciliation") from None
                charge = budget.totals.charged - before
            if budget.totals.unknown_usage:
                charge = max(charge, item.reservation)
            overrun = charge > item.reservation or (usage.completion or 0) > limits.max_completion_tokens
            if o.charged != charge or overrun != (o.failure == "budget"):
                raise ValueError("Changed attempt charge")
        elif o.failure not in ("budget", "timeout", "isolation"):
            raise ValueError("Missing attempt")
        elif o.failure == "budget" and (item.reservation <= graph.CALL_RESERVATION
                                        and reserved + item.reservation <= limits.max_tokens):
            raise ValueError("Unjustified pre-send budget failure")
        if o.provider_ms is not None and o.provider_ms > limits.timeout_seconds * 1000 and not o.failure:
            raise ValueError("Unbounded provider response")
        if index + 1 < len(result.steps) and not graph.recoverable(view, o):
            raise ValueError("Unjustified reconsideration")
    if (len(result.steps) < limits.max_attempts and graph.recoverable(view, result.terminal)
            or sum(s.outcome.elapsed_ms for s in result.steps) > result.elapsed_ms
            or (result.elapsed_ms > deadline * 1000 and result.terminal.failure != "timeout")):
        raise ValueError("Inconsistent graph termination")
    return reserved


def _grade(root, execution, plan, case, view, receipt):
    if receipt.binding != v3.binding(execution, case, plan):
        raise ValueError("Changed candidate binding")
    result = receipt.result
    reserved = _verify_steps(view, result, live=execution.provider == "groq")
    expected = b.read(root / "judgments" / (case.case_id + ".json"), v3.Expected, case.truth_sha256)
    # The V3 grader accepts one outcome. Its case metadata must refer to the actual terminal request.
    last = result.steps[-1].envelope
    terminal_case = case.model_copy(update={"request_sha256": last.request_sha256,
                                            "estimated_input": last.estimated_input})
    terminal_binding = receipt.binding.model_copy(update={"request_sha256": last.request_sha256,
                                                          "wire_sha256": last.wire_sha256,
                                                          "reservation": last.reservation})
    terminal = v3.Receipt(binding=terminal_binding, outcome=result.terminal)
    score = v3.grade(terminal_case, view, expected, terminal)
    return Row(receipt_sha256=b.digest(b.encode(receipt)), score=score, attempts=result.attempts,
               reserved=reserved, charged=result.charged, elapsed_ms=result.elapsed_ms,
               total_tokens=v3.tokens([s.outcome.usage for s in result.steps if s.outcome.attempts], "total"),
               provider_ms=sum(s.outcome.provider_ms or 0 for s in result.steps) if result.attempts else None,
               security_verified=all(s.outcome.worker_verified for s in result.steps))


def _stop(result, live=False):
    outcome = result.terminal
    if live:
        if outcome.provider_error in (Error.QUOTA, Error.RATE_LIMIT):
            return "quota"
        if outcome.wire_sends and outcome.response == "none":
            return "uncertain_delivery"
        if outcome.diagnostic and outcome.diagnostic.stage in ("transport", "response_read", "unknown"):
            return "uncertain_delivery"
        if outcome.failure == "model" and outcome.provider_error != Error.STRUCTURED_OUTPUT:
            return "provider"
    if outcome.failure in ("provider", "budget", "isolation", "timeout"):
        return outcome.failure
    return None


def _report(execution, rows, receipts, journal_pin=None):
    # Preserve case-based denominators. Resource measurements include every attempt.
    summary = v3.summarize([row.score for row in rows])
    attempts = [s.outcome for receipt in receipts for s in receipt.result.steps if s.outcome.attempts]
    usages = [o.usage for o in attempts]
    summary = summary.model_copy(update={
        "attempts": len(attempts), "wire_sends": sum(o.wire_sends for o in attempts),
        "estimated_input": sum(o.estimated_input for o in attempts), "charged": sum(r.charged for r in rows),
        "prompt": v3.tokens(usages, "prompt"), "completion_tokens": v3.tokens(usages, "completion"),
        "reasoning": v3.tokens(usages, "reasoning"), "total": v3.tokens(usages, "total"),
        "provider": v3._timing([r.provider_ms for r in rows]), "elapsed": v3._timing([r.elapsed_ms for r in rows]),
    })
    live = execution.provider == "groq"
    if live != bool(journal_pin):
        raise ValueError("Missing or unexpected dispatch journal")
    stopped = _stop(receipts[-1].result, live)
    if any(_stop(r.result, live) for r in receipts[:-1]) or (len(rows) != 4 and not stopped):
        raise ValueError("Ignored stop or incomplete run")
    return Report(execution=execution, rows=tuple(rows), summary=summary, stopped=stopped,
                  journal_sha256=journal_pin,
                  health_class=v3._rate([row.score.metrics.health_class for row in rows]),
                  reserved=sum(row.reserved for row in rows), complete=not stopped and len(rows) == 4)


def _inputs(root, pinned, output=None):
    if output is not None:
        _directory(output)
        if not output.is_relative_to("/tmp") or output.is_relative_to(root) or output.is_relative_to(v3.REGISTRY):
            raise ValueError("Use a disposable private output directory under /tmp")
    manifest = b.load(root, pinned)
    cases, views = v3._preflight(root, manifest, "development")
    if len(cases) != 4:
        raise ValueError("Expected four development views")
    return manifest.draft, cases, views


def _verify(root, pinned, output, report_pin, *, live=False):
    plan, cases, views = _inputs(root, pinned, None if live else output)
    report = b.read(output / "report.json", Report, report_pin)
    execution = report.execution
    if (execution.manifest_sha256 != pinned or execution.profile != profile(plan, live=live)
            or (execution.provider == "groq") != live
            or execution.version != ("b6-langgraph-live-v1" if live else "b6-langgraph-offline-v1")
            or bool(execution.authorization_sha256) != live or bool(execution.authorization_id) != live):
        raise ValueError("Changed candidate profile")
    rows, receipts = [], []
    for case, view, claimed in zip(cases, views, report.rows):
        receipt = b.read(output / (case.case_id + ".json"), Receipt, claimed.receipt_sha256)
        receipts.append(receipt)
        rows.append(_grade(root, execution, plan, case, view, receipt))
    if not live and {p.name for p in output.iterdir()} != {"report.json", *(c.case_id + ".json" for c in cases[:len(rows)])}:
        raise ValueError("Unexpected receipt inventory")
    if report != _report(execution, rows, receipts, report.journal_sha256):
        raise ValueError("Changed candidate report")
    return report, receipts


def verify_report(root: Path, pinned: str, output: Path, report_pin: str) -> Report:
    return _verify(root, pinned, output, report_pin)[0]


async def run(root: Path, pinned: str, provider: MockProvider | ReplayProvider, output: Path) -> Report:
    if type(provider) not in (MockProvider, ReplayProvider):
        raise ValueError("Offline providers only")
    plan, cases, views = _inputs(root, pinned, output)
    if any(output.iterdir()):
        raise ValueError("Expected an empty disposable directory")
    execution = Execution(run_id=uuid4().hex, manifest_sha256=pinned, profile=profile(plan),
                          provider="mock" if type(provider) is MockProvider else "replay")
    rows, receipts = [], []
    for case, view in zip(cases, views):
        result = await graph.investigate(view, provider, wire_bytes=b.wire_bytes)
        receipt = Receipt(binding=v3.binding(execution, case, plan), result=result)
        _write_once(output / (case.case_id + ".json"), b.encode(receipt))
        receipts.append(receipt)
        rows.append(_grade(root, execution, plan, case, view, receipt))
        if _stop(result):
            break
    report = _report(execution, rows, receipts)
    _write_once(output / "report.json", b.encode(report))
    return verify_report(root, pinned, output, b.digest(b.encode(report)))
