"""B6 candidate. The graph never receives a local View or evaluator state."""

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
import hashlib
import json
import subprocess
import time
from typing import Literal, TypedDict

from langgraph.errors import NodeCancelledError
from langgraph.graph import END, START, StateGraph
from langsmith import tracing_context
from pydantic import Field

from agent.baseline.contracts import BoundaryError, Digest, Limits, Record
from agent.baseline.disclosure import _check_payload
from agent.budget import estimate
from agent.contracts import Error, LLMError, Message, ProviderDiagnostic, Reply, Request, Usage
from agent.llm import LLM
from agent.offline import MockProvider, ReplayProvider, fingerprint
from . import investigator as baseline

MAX_ATTEMPTS = 3
CALL_RESERVATION = 8_000
OVERALL_SECONDS = 95.0
TRANSITIONS = 3 * MAX_ATTEMPTS - 1  # Three investigate/validate pairs and two reconsider nodes.
RECURSION_LIMIT = TRANSITIONS + 1  # LangGraph also counts the terminal superstep.
SETTINGS = baseline.SETTINGS.model_copy(update={
    "max_attempts": MAX_ATTEMPTS, "max_tokens": MAX_ATTEMPTS * CALL_RESERVATION,
})
LIVE_SETTINGS = baseline.SETTINGS.model_copy(update={"max_attempts": 2, "max_tokens": 16_000})
LIVE_SECONDS = 135.0
FEEDBACK = (
    "B6 invalid_diagnosis. Check nulls.",
    "B6 invalid_diagnosis. Check all fields.",
)
PROMPTS = (baseline.PROMPT, *(s + baseline.PROMPT.partition(".")[2] for s in FEEDBACK))
Feedback = Literal["invalid_diagnosis"]
Phase = Literal["initial", "reconsider", "validate", "terminal"]


class Envelope(Record):
    request_sha256: Digest
    wire_sha256: Digest
    wire_bytes: int = Field(gt=0, le=12 * 1024)
    estimated_input: int = Field(gt=0, le=12_000)
    reservation: int = Field(gt=0, le=16_096)


class Step(Record):
    number: int = Field(ge=1, le=MAX_ATTEMPTS)
    feedback: Feedback | None
    envelope: Envelope
    outcome: baseline.Outcome


class Result(Record):
    steps: tuple[Step, ...] = Field(min_length=1, max_length=MAX_ATTEMPTS)
    elapsed_ms: float = Field(ge=0)

    @property
    def terminal(self):
        return self.steps[-1].outcome

    @property
    def attempts(self):
        return sum(s.outcome.attempts for s in self.steps)

    @property
    def charged(self):
        return sum(s.outcome.charged for s in self.steps)


@dataclass(frozen=True)
class Pending:
    envelope: Envelope
    started: float
    attempted: bool
    isolated: bool
    provider_ms: float | None
    usage: Usage | None
    error: Error | None
    failure: Literal["provider", "model", "validation", "budget", "isolation", "timeout"] | None
    diagnostic: ProviderDiagnostic | None
    response: Literal["none", "model", "provider"]
    wire_sends: int
    wire_bytes: int
    http_status: int | None


class State(TypedDict):
    projection: baseline.WorkerInput
    phase: Phase
    candidate: baseline.TypedAnswer | None
    feedback: Feedback | None
    steps: tuple[Step, ...]
    reserved: int
    charged: int
    deadline: float
    pending: Pending | None
    terminal: baseline.Outcome | None


def projection(view: baseline.View) -> baseline.WorkerInput:
    request = baseline.prepare(view)
    return baseline.WorkerInput.model_validate_json('{"evidence":' + request.messages[-1].content + '}')


def request_for(projected: baseline.WorkerInput, index: int) -> Request:
    evidence = json.dumps(projected.evidence.model_dump(mode="json"))
    request = Request((Message("system", PROMPTS[index]), Message("user", evidence)), baseline.Answer)
    _check_payload(request, Limits())
    return request


def envelope(request: Request, wire_bytes: Callable[[Request], bytes]) -> Envelope:
    wire = wire_bytes(request)
    estimated = estimate(request)
    return Envelope(request_sha256=fingerprint(request), wire_sha256=hashlib.sha256(wire).hexdigest(),
                    wire_bytes=len(wire), estimated_input=estimated,
                    reservation=max(estimated, len(wire) + 320) + SETTINGS.max_completion_tokens)


def recoverable(view: baseline.View, outcome: baseline.Outcome) -> bool:
    """Only repair cross-field errors on an already supported claim with known citations."""
    audit = outcome.audit
    if outcome.rejection != "invalid_diagnosis" or not audit or not audit.invalid_contract:
        return False
    usage = outcome.usage
    if not usage or not usage.prompt or not usage.completion or usage.total is None:
        return False
    if baseline.audit_rejection(view, audit.model_copy(update={"invalid_contract": False})) is not None:
        return False
    if isinstance(view.evidence, baseline.Reference):
        return not audit.causal_claim and not audit.causes and len(audit.observations) == 1
    cause, refs = baseline.support(view.evidence)
    return bool(cause and audit.causal_claim == cause and set(audit.causes) == refs
                and len(audit.causes) == 2 and len(audit.observations) == 1)


def _has_reply(provider, request):
    if type(provider) is MockProvider:
        return bool(provider._outcomes and isinstance(provider._outcomes[0], Reply))
    return bool(provider._entries and provider._entries[0].request_sha256 == fingerprint(request))


async def investigate(view: baseline.View, provider: MockProvider | ReplayProvider, *,
                      wire_bytes: Callable[[Request], bytes]) -> Result:
    """Public entry point for offline use. Only the guarded evaluator invokes the live path."""
    if type(provider) not in (MockProvider, ReplayProvider):
        raise BoundaryError("Offline providers only")
    return await _investigate(view, provider, wire_bytes)


async def _investigate(view, provider, wire_bytes, *, dispatch=None):
    """One graph and LLM session per case. The host dispatch owns all live side effects."""
    live = dispatch is not None
    settings = LIVE_SETTINGS if live else SETTINGS
    clock = dispatch.now if live else time.monotonic
    view = baseline.View.parse(view)
    started = clock()
    original = baseline.prepare(view)
    projected = projection(view)
    session = None if live else LLM(provider, settings)

    async def call(state: State):
        nonlocal session
        index = len(state["steps"])
        request = request_for(state["projection"], index)
        if (request.messages[-1] != original.messages[-1] or state["projection"] != projected
                or state["feedback"] != ("invalid_diagnosis" if index else None)):
            raise BoundaryError("Evidence changed")
        item = envelope(request, wire_bytes)
        if live:
            # A new adapter for each envelope prevents stale exchange metadata.
            adapter = dispatch.provider(item, index)
            if session is None:
                session = LLM(adapter, settings)
            else:
                session.provider = adapter
        before = session.budget.totals
        if before.attempts != index or before.charged != state["charged"]:
            raise BoundaryError("Budget drift")
        start = clock()
        isolated = False
        sent = None
        candidate = error = failure = diagnostic = None
        has_reply = not live and _has_reply(provider, request)
        try:
            if (index >= settings.max_attempts or item.reservation > CALL_RESERVATION
                    or state["reserved"] + item.reservation > settings.max_tokens
                    or state["charged"] + item.reservation > settings.max_tokens):
                raise LLMError(Error.BUDGET)
            if live:
                await dispatch.pace(state["deadline"])
            if clock() >= state["deadline"]:
                raise TimeoutError
            # The worker verifies the unchanged projection. Only fixed host instructions differ.
            baseline._isolated(original, time.monotonic() + (state["deadline"] - clock()))
            isolated = True
            if live:
                dispatch.begin(item, index, started, state["deadline"])
            sent = clock()
            remaining = state["deadline"] - sent
            if remaining <= 0:
                raise TimeoutError
            async with asyncio.timeout(min(remaining, settings.timeout_seconds)):
                completion = await session.complete(baseline.transport_request(request))
            candidate = completion.content
        except LLMError as exc:
            error, diagnostic = exc.category, exc.diagnostic
            if live:
                has_reply = bool(session.provider._exchange and session.provider._exchange.reply)
            if error in (Error.TIMEOUT, Error.BUDGET):
                failure = "timeout" if error == Error.TIMEOUT else "budget"
            elif live and error == Error.STRUCTURED_OUTPUT:
                failure = "model"
            elif has_reply and error in (Error.VALIDATION, Error.MALFORMED, Error.TOKEN_LIMIT):
                if error == Error.VALIDATION:
                    failure = "validation"
                elif error == Error.TOKEN_LIMIT or diagnostic and diagnostic.stage == "completion_normalization":
                    failure = "model"
                else:
                    failure = "provider"
            else:
                failure = "provider"
                if error in (Error.VALIDATION, Error.TOKEN_LIMIT, Error.STRUCTURED_OUTPUT):
                    error, diagnostic = Error.MALFORMED, None
        except (TimeoutError, subprocess.TimeoutExpired):
            failure = "timeout"
        except (OSError, subprocess.SubprocessError, ValueError):
            failure = "isolation"
        after = session.budget.totals
        attempted = after.attempts > before.attempts
        if attempted and after.attempts != index + 1:
            raise BoundaryError("Unexpected attempt count")
        provider_ms = (clock() - sent) * 1000 if attempted else None
        exchange = session.provider._exchange if live else None
        status = exchange.http_status if exchange else None
        if live:
            has_reply = bool(exchange and exchange.reply is not None)
        response = "model" if attempted and has_reply else "provider" if status is not None else "none"
        usage = session.last_usage if response != "none" else None
        if live and exchange and exchange.usage.malformed:
            usage = exchange.usage
        pending = Pending(item, start, attempted, isolated, provider_ms, usage, error, failure, diagnostic,
                          response, session.provider.wire_sends if live else 0,
                          session.provider.wire_bytes if live else 0, status)
        return {"pending": pending, "candidate": candidate, "phase": "validate",
                "charged": after.charged, "reserved": state["reserved"] + (item.reservation if attempted else 0)}

    def validate(state: State):
        item = state["pending"]
        failure, error, diagnostic = item.failure, item.error, item.diagnostic
        answer = rejection = audit = None
        usage = item.usage
        anomaly = baseline._usage_anomaly(usage)
        charge = state["charged"] - sum(s.outcome.charged for s in state["steps"])
        if item.attempted and (not usage or not usage.prompt or not usage.completion or usage.total is None):
            charge = max(charge, item.envelope.reservation)
        if anomaly:
            usage, error, diagnostic, failure = None, Error.MALFORMED, None, "provider"
            charge = max(charge, item.envelope.reservation)
        if item.attempted and (charge > item.envelope.reservation or usage and (
                (usage.completion or 0) > SETTINGS.max_completion_tokens)):
            failure, error, diagnostic = "budget", Error.BUDGET, None
        if not failure and (clock() >= state["deadline"] or item.provider_ms > settings.timeout_seconds * 1000):
            failure, error, diagnostic = "timeout", None, None
        if not failure:
            answer, rejection, audit = baseline.assess(view, state["candidate"])
            if rejection:
                failure = "validation"
        outcome = baseline.Outcome(
            request_sha256=item.envelope.request_sha256, diagnosis=answer, failure=failure,
            rejection=rejection, audit=audit, provider_error=error if item.attempted else None,
            diagnostic=diagnostic, attempts=int(item.attempted), wire_sends=item.wire_sends,
            wire_bytes=item.wire_bytes, response=item.response, http_status=item.http_status,
            estimated_input=item.envelope.estimated_input,
            charged=charge, usage=usage, usage_anomaly=anomaly, worker_verified=item.isolated,
            provider_ms=item.provider_ms, elapsed_ms=(clock() - item.started) * 1000,
        )
        steps = state["steps"] + (Step(number=len(state["steps"]) + 1, feedback=state["feedback"],
                                       envelope=item.envelope, outcome=outcome),)
        if live:
            dispatch.finish(steps[-1])
        retry = len(steps) < settings.max_attempts and recoverable(view, outcome)
        return {"steps": steps, "pending": None, "candidate": None,
                "phase": "reconsider" if retry else "terminal", "terminal": None if retry else outcome}

    def reconsider(state: State):
        return {"feedback": "invalid_diagnosis", "phase": "reconsider"}

    graph = StateGraph(State)
    graph.add_node("investigate", call)
    graph.add_node("validate", validate)
    graph.add_node("reconsider", reconsider)
    graph.add_edge(START, "investigate")
    graph.add_edge("investigate", "validate")
    graph.add_conditional_edges("validate", lambda s: s["phase"], {"reconsider": "reconsider", "terminal": END})
    graph.add_edge("reconsider", "investigate")
    initial = State(projection=projected, phase="initial", candidate=None, feedback=None, steps=(),
                    reserved=0, charged=0, deadline=started + (LIVE_SECONDS if live else OVERALL_SECONDS),
                    pending=None, terminal=None)
    try:
        with tracing_context(enabled=False, parent=False):
            final = await graph.compile().ainvoke(initial, config={"recursion_limit": 3 * settings.max_attempts})
    except NodeCancelledError:
        raise asyncio.CancelledError from None
    if final["terminal"] is None:
        raise BoundaryError("Missing terminal outcome")
    return Result(steps=final["steps"], elapsed_ms=(clock() - started) * 1000)
