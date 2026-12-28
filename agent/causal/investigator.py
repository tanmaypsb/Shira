"""B6 single-call adapter. Only projected evidence crosses the restricted worker boundary."""

import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Literal

from pydantic import ConfigDict, Field, model_validator

from agent.baseline.contracts import BoundaryError, Diagnosis, Digest, EvidenceId, IncidentId, Limits, Record
from agent.baseline.disclosure import _check_payload
from agent.budget import estimate
from agent.config import Settings
from agent.contracts import Error, LLMError, Message, ProviderDiagnostic, Reply, Request, Usage
from agent.offline import MockProvider, ReplayProvider, fingerprint
from .contracts import (
    Bundle, CausalDiagnosis, Cause, ErrorStatus, Group, HealthyStatus, Reference, Result, Source,
    disclose, support, validate,
)

SETTINGS = Settings(max_attempts=1, max_retries=0, max_completion_tokens=4096, max_tokens=16_096)
PROMPT = (
    "B6 baseline v1. Assess only the observed GET /orders workload. Use service orders. "
    "For a reference with both HTTP 200 responses and a successful read, use healthy, "
    "cite the reference ID, set causal_status to not_applicable, leave observable, http_status, "
    "root_cause and uncertainty null, and leave cause_refs and missing empty. "
    "For an HTTP 500 use diagnosed, http_error and 500. Cite only the response ID for the symptom. "
    "Use supported and cite the matching orders_event and mcp_trace IDs for the same operation "
    "and group: checkout connection_error supports database_connection_failure, serialization "
    "exception after read_ok supports application_exception. Operations have no HTTP status. "
    "Without this corroboration use inconclusive, null root_cause, empty cause_refs, "
    "missing [corroboration] and uncertainty unverified_cause. Use only supplied IDs."
)


class View(Record):
    incident_id: IncidentId
    evidence: Bundle | Reference
    reference_id: EvidenceId | None

    @model_validator(mode="after")
    def check_scope(self):
        if isinstance(self.evidence, Bundle):
            if self.reference_id is not None or self.evidence.incident.incident_id != self.incident_id:
                raise ValueError("Wrong incident")
        elif not self.reference_id:
            raise ValueError("Missing reference citation")
        return self


class Answer(Diagnosis):
    service: Literal["orders"]
    outcome: Literal["healthy", "diagnosed"]
    observable: Literal["http_error"] | None
    http_status: ErrorStatus | None
    root_cause: Cause | None


class ProjectedFact(Record):
    id: EvidenceId
    group: Group
    source: Source
    operation: Literal["orders_http", "postgres_checkout", "postgres_read", "orders_serialization"]
    result: Result
    http_status: ErrorStatus | None
    offset_us: int = Field(ge=0, le=60_000_000)


class ProjectedFault(Record):
    version: Literal["b6-evidence-v1"]
    service: Literal["orders"]
    method: Literal["GET"]
    route: Literal["/orders"]
    facts: tuple[ProjectedFact, ...] = Field(min_length=1, max_length=16)


class ProjectedReference(Record):
    id: EvidenceId
    service: Literal["orders"]
    method: Literal["GET"]
    route: Literal["/orders"]
    version: Literal["b6-reference-v1"]
    gateway_status: HealthyStatus
    orders_status: HealthyStatus
    operation: Literal["postgres_read"]
    result: Literal["read_ok"]
    http_status: None


class WorkerInput(Record):
    evidence: ProjectedFault | ProjectedReference


# Decode the wire fields before host-side cross-field and causal validation.
class TypedAnswer(Answer):
    model_config = ConfigDict(title="Answer")

    @model_validator(mode="after")
    def check_claims(self):
        # The strict Answer is reconstructed before any diagnosis can be accepted.
        return self


def prepare(view: View) -> Request:
    view = View.parse(view)
    if isinstance(view.evidence, Bundle):
        user = disclose(view.evidence).messages[-1]
    else:
        reference = json.loads(view.evidence.projection().messages[0].content)
        user = Message("user", json.dumps({"id": view.reference_id, "service": "orders",
                                            "method": "GET", "route": "/orders", **reference}))
    request = Request((Message("system", PROMPT), user), Answer)
    _check_payload(request, Limits())
    return request


def transport_request(request: Request) -> Request:
    typed = Request(request.messages, TypedAnswer)
    if request.payload() != typed.payload():
        raise BoundaryError("Response schema drift")
    return typed


def check(view: View, answer: Answer) -> str | None:
    view, answer = View.parse(view), Answer.parse(answer)
    if isinstance(view.evidence, Reference):
        if set(answer.observation_refs + answer.cause_refs) != {view.reference_id}:
            return "invalid_citation"
        return None if answer.outcome == "healthy" else "unsupported_observation"
    ids = {fact.evidence_id for fact in view.evidence.facts}
    if not set(answer.observation_refs + answer.cause_refs) <= ids:
        return "invalid_citation"
    if answer.outcome != "diagnosed":
        return "unsupported_observation"
    try:
        validate(view.evidence, CausalDiagnosis.parse(answer.model_dump()))
    except BoundaryError as error:
        if str(error) in ("unsupported_observation", "unsupported_cause", "invalid_citation"):
            return str(error)
        return "invalid_diagnosis"
    return None


def worker():
    """Only the already projected evidence enters this networkless process."""
    if (os.path.exists("/app/evaluation") or os.path.exists("/var/run/docker.sock")
            or any(k in os.environ for k in ("GROQ_API_KEY", "LANGSMITH_API_KEY", "DOCKER_HOST"))):
        raise BoundaryError("Unsafe worker environment")
    with open("/proc/net/dev", encoding="ascii") as interfaces:
        if any(line.split(":")[0].strip() != "lo" for line in interfaces.readlines()[2:]):
            raise BoundaryError("Worker network available")
    data = WorkerInput.model_validate_json(sys.stdin.buffer.read(65537))
    user = Message("user", json.dumps(data.evidence.model_dump(mode="json")))
    request = Request((Message("system", PROMPT), user), Answer)
    _check_payload(request, Limits())
    print(json.dumps(request.payload(), allow_nan=False))


def _isolated(request, deadline):
    from agent.baseline.investigator import _command

    command = _command()[:-1]
    for name in ("contracts.py", "investigator.py"):
        path = Path(__file__).parent / name
        if path.resolve() != path:
            raise BoundaryError("Unsafe worker path")
        command[1:1] = ["--ro-bind", str(path), "/app/agent/causal/" + name]
    command.append("import sys;sys.path[:0]=['/app','/packages'];"
                   "from agent.causal.investigator import worker;worker()")
    data = WorkerInput.model_validate_json(
        '{"evidence":' + request.messages[-1].content + '}'
    ).model_dump_json().encode()
    if len(data) > 65536 or deadline <= time.monotonic():
        raise BoundaryError("Invalid worker input")
    result = subprocess.run(command, input=data, env={}, stderr=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            timeout=min(5, deadline - time.monotonic()), check=True)
    if len(result.stdout) > 65536 or json.loads(result.stdout) != request.payload():
        raise BoundaryError("Worker mismatch")


class CitationAudit(Record):
    """Retain only known citation IDs and counts, never a rejected answer or invented IDs."""

    observations: tuple[EvidenceId, ...] = Field(max_length=8)
    causes: tuple[EvidenceId, ...] = Field(max_length=2)
    unknown: int = Field(ge=0, le=10)
    symptom_claimed: bool
    causal_claim: Cause | None
    invalid_contract: bool

    @property
    def count(self):
        return len(self.observations) + len(self.causes) + self.unknown

    @model_validator(mode="after")
    def bounds(self):
        if self.count > 10:
            raise ValueError("Too many citations")
        return self


def _ids(view):
    return ({view.reference_id} if isinstance(view.evidence, Reference)
            else {f.evidence_id for f in view.evidence.facts})


def _audit(view, typed, invalid):
    known = _ids(view)
    obs = tuple(r for r in typed.observation_refs if r in known)
    causes = tuple(r for r in typed.cause_refs if r in known)
    return CitationAudit(observations=obs, causes=causes, symptom_claimed=typed.outcome == "diagnosed",
                         causal_claim=typed.root_cause, invalid_contract=invalid,
                         unknown=len(typed.observation_refs + typed.cause_refs) - len(obs + causes))


def audit_rejection(view, audit):
    """Recheck the retained, bounded rejection facts against the same evidence."""
    if not set(audit.observations + audit.causes) <= _ids(view):
        raise BoundaryError("Invalid citation audit")
    if audit.unknown:
        return "invalid_citation"
    if audit.invalid_contract:
        return "invalid_diagnosis"
    if isinstance(view.evidence, Reference):
        return "unsupported_observation" if audit.symptom_claimed else None
    responses = {f.evidence_id for f in view.evidence.facts if f.result == "response"}
    if not audit.symptom_claimed or set(audit.observations) != responses:
        return "unsupported_observation"
    cause, refs = support(view.evidence)
    if audit.causal_claim and (audit.causal_claim != cause or set(audit.causes) != refs):
        return "unsupported_cause"
    return None


def unsupported_claim(view, audit):
    if not audit or not audit.causal_claim:
        return False
    if isinstance(view.evidence, Reference):
        return True
    cause, refs = support(view.evidence)
    return audit.causal_claim != cause or set(audit.causes) != refs


def assess(view, typed):
    try:
        candidate = Answer.parse(typed.model_dump())
    except BoundaryError:
        candidate = None
    rejection = check(view, candidate) if candidate else "invalid_diagnosis"
    if not rejection:
        return candidate, None, None
    audit = _audit(view, typed, rejection == "invalid_diagnosis")
    reason = audit_rejection(view, audit)
    if reason is None:
        raise BoundaryError("Inconsistent rejection")
    return None, reason, audit


def _validate_counts(usage: Usage) -> None:
    counts = (usage.prompt, usage.completion, usage.reasoning, usage.total)
    if usage.malformed or any(type(n) is not int or n < 0 for n in counts if n is not None):
        raise ValueError("Invalid token measurement")


def validate_usage(usage: Usage | None) -> None:
    """Validate individual attempts before aggregation, including partially reported counts."""
    if usage is None:
        return
    _validate_counts(usage)
    prompt, completion, reasoning, total = usage.prompt, usage.completion, usage.reasoning, usage.total
    if completion is not None and reasoning is not None and reasoning > completion:
        raise ValueError("Reasoning exceeds completion")
    if total is not None:
        if (prompt or 0) + max(completion or 0, reasoning or 0) > total:
            raise ValueError("Total below known token usage")
        if prompt is not None and completion is not None and prompt + completion != total:
            raise ValueError("Inconsistent token total")


class UsageAnomaly(Record):
    """Quarantine known counts for charging and audit, outside all comparative measurements."""
    kind: Literal["malformed", "contradictory"]
    reported: Usage

    @model_validator(mode="after")
    def check_anomaly(self):
        _validate_counts(self.reported)
        if self.kind == "contradictory":
            try:
                validate_usage(self.reported)
            except ValueError:
                return self
            raise ValueError("Missing token contradiction")
        return self


def _usage_anomaly(usage):
    if usage is None:
        return None
    try:
        validate_usage(usage)
    except ValueError:
        # The adapter already removes invalid raw values. Retain every well-typed component.
        reported = Usage.model_validate(usage.model_dump())
        return UsageAnomaly(kind="malformed" if usage.malformed else "contradictory", reported=reported)
    return None


class Outcome(Record):
    request_sha256: Digest
    diagnosis: Answer | None
    failure: Literal["provider", "model", "validation", "budget", "isolation", "timeout"] | None
    rejection: Literal["invalid_citation", "unsupported_observation", "unsupported_cause", "invalid_diagnosis"] | None
    audit: CitationAudit | None
    provider_error: Error | None
    diagnostic: ProviderDiagnostic | None
    attempts: int = Field(ge=0, le=1)
    wire_sends: int = Field(ge=0, le=1)
    wire_bytes: int = Field(ge=0, le=12 * 1024)
    response: Literal["none", "provider", "model"]
    http_status: int | None = Field(ge=100, le=599)
    estimated_input: int = Field(gt=0, le=12000)
    charged: int = Field(ge=0)
    usage: Usage | None
    usage_anomaly: UsageAnomaly | None = None
    provider_ms: float | None = Field(ge=0)
    elapsed_ms: float = Field(ge=0)
    worker_verified: bool

    @model_validator(mode="after")
    def check_result(self):
        validate_usage(self.usage)
        if ((self.diagnosis is None) == (self.failure is None)
                or (self.audit is None) != (self.rejection is None)
                or (self.rejection is not None and self.failure != "validation")
                or bool(self.attempts) != (self.provider_ms is not None)
                or self.wire_sends > self.attempts or bool(self.wire_sends) != bool(self.wire_bytes)
                or (self.attempts and not self.worker_verified)
                or bool(self.attempts) != bool(self.charged)
                or (not self.attempts and (self.response != "none" or self.provider_error or self.diagnostic))
                or (self.provider_ms is not None and self.provider_ms > self.elapsed_ms)
                or (self.provider_error and not self.failure)
                or (self.diagnostic and self.diagnostic.category != self.provider_error)):
            raise ValueError("Inconsistent investigation")
        if ((self.response == "provider" and self.http_status is None)
                or (self.http_status is not None and (not self.wire_sends or self.response == "none"))
                or (self.wire_sends and self.response != "none" and self.http_status is None)
                or (self.response == "model" and self.http_status not in (None, 200))
                or (self.response == "none" and (self.usage or self.usage_anomaly))
                or (self.diagnostic and self.diagnostic.http_status is not None and self.wire_sends
                    and self.diagnostic.http_status != self.http_status)):
            raise ValueError("Inconsistent response receipt")
        if self.usage_anomaly and (self.usage is not None or self.failure not in ("provider", "budget")):
            raise ValueError("Unquarantined token anomaly")
        if (self.diagnosis or self.failure == "validation") and self.response != "model":
            raise ValueError("Missing model response")
        if self.failure == "validation" and (self.diagnostic or
                self.provider_error != (None if self.audit else Error.VALIDATION)):
            raise ValueError("Invalid validation failure")
        if self.failure == "model":
            if self.provider_error == Error.STRUCTURED_OUTPUT:
                if self.response != "provider" or self.http_status != 400:
                    raise ValueError("Missing structured generation rejection")
            elif self.response != "model" or self.provider_error not in (Error.MALFORMED, Error.TOKEN_LIMIT):
                raise ValueError("Invalid model failure")
        if self.failure == "provider" and not self.provider_error:
            raise ValueError("Missing provider failure category")
        if (self.failure == "provider" and self.response == "model" and not self.usage_anomaly
                and self.provider_error != Error.MALFORMED):
            raise ValueError("Unexpected model reply for provider failure")
        if self.failure == "provider" and not self.usage_anomaly and self.provider_error in (
                Error.VALIDATION, Error.TOKEN_LIMIT, Error.STRUCTURED_OUTPUT, Error.BUDGET, Error.TIMEOUT):
            raise ValueError("Inconsistent provider failure")
        if self.failure == "timeout" and self.provider_error not in (None, Error.TIMEOUT):
            raise ValueError("Inconsistent timeout")
        if self.diagnostic:
            stage = self.diagnostic.stage
            if (stage == "transport" and self.response != "none"
                    or stage == "completion_normalization" and self.response != "model"
                    or stage == "http_error" and (self.response != "provider" or self.http_status in (None, 200))
                    or stage in ("response_read", "response_guard", "response_validation") and self.response != "provider"
                    or self.diagnostic.retryable != self.provider_error.retryable):
                raise ValueError("Inconsistent provider diagnostic")
        if self.failure == "isolation" and self.provider_error:
            raise ValueError("Unexpected provider failure")
        if self.failure == "budget" and self.provider_error not in (None, Error.BUDGET):
            raise ValueError("Inconsistent budget failure")
        return self


async def investigate(view: View, provider: MockProvider | ReplayProvider) -> Outcome:
    if type(provider) not in (MockProvider, ReplayProvider):
        raise BoundaryError("Offline providers only")
    return await _execute(view, provider)


async def _execute(view, provider):
    """The guarded runner owns live provider construction, authorization and markers."""
    from agent.llm import LLM

    started = time.monotonic()
    deadline = started + SETTINGS.timeout_seconds
    request = prepare(view)
    session = LLM(provider, SETTINGS)
    answer = failure = rejection = error = diagnostic = provider_ms = audit = None
    verified = False
    # Synthetic replies have no HTTP exchange. A queued exception is not a model response.
    synthetic_reply = (isinstance(provider, MockProvider) and bool(provider._outcomes)
                       and isinstance(provider._outcomes[0], Reply))
    if isinstance(provider, ReplayProvider):
        synthetic_reply = bool(provider._entries and provider._entries[0].request_sha256 == fingerprint(request))
    try:
        _isolated(request, deadline)
        verified = True
        sent = time.monotonic()
        if sent >= deadline:
            raise TimeoutError
        try:
            async with asyncio.timeout(deadline - sent):
                completion = await session.complete(transport_request(request))
        finally:
            if session.budget.totals.attempts:
                provider_ms = (time.monotonic() - sent) * 1000
        if time.monotonic() >= deadline:
            raise TimeoutError
        answer, rejection, audit = assess(view, completion.content)
        if rejection:
            failure = "validation"
    except LLMError as exc:
        error, diagnostic = exc.category, exc.diagnostic
        failure = {Error.BUDGET: "budget", Error.VALIDATION: "validation", Error.TOKEN_LIMIT: "model",
                   Error.STRUCTURED_OUTPUT: "model", Error.TIMEOUT: "timeout"}.get(error, "provider")
        if error == Error.MALFORMED and diagnostic and diagnostic.stage == "completion_normalization":
            failure = "model"
    except (TimeoutError, subprocess.TimeoutExpired):
        failure = "timeout"
    except (OSError, subprocess.SubprocessError, ValueError, BoundaryError):
        failure = "isolation"
    totals = session.budget.totals
    exchange = getattr(provider, "_exchange", None)
    status = exchange.http_status if exchange else None
    response = "none"
    if totals.attempts and (synthetic_reply or exchange and exchange.reply is not None):
        response = "model"
    elif status is not None:
        response = "provider"
    usage = session.last_usage if response != "none" else None
    anomaly = _usage_anomaly(usage)
    if anomaly:
        answer = rejection = audit = usage = None
        if failure != "budget":
            failure = "provider"
            error = error or Error.MALFORMED
    elif failure in ("model", "validation") and response == "none":
        failure = "provider"
        error = Error.MALFORMED
    return Outcome(request_sha256=fingerprint(request), diagnosis=answer, failure=failure, rejection=rejection,
                   audit=audit, provider_error=error, diagnostic=diagnostic, attempts=totals.attempts,
                   wire_sends=getattr(provider, "wire_sends", 0), wire_bytes=getattr(provider, "wire_bytes", 0),
                   estimated_input=estimate(request), charged=totals.charged, worker_verified=verified,
                   usage=usage, usage_anomaly=anomaly, response=response, http_status=status,
                   provider_ms=provider_ms, elapsed_ms=(time.monotonic() - started) * 1000)
