"""C1 manual read-only investigation of one recent Gateway → Orders GET /orders request."""

import argparse
import asyncio
import json
from datetime import timedelta
from time import monotonic
from typing import Literal

from opentelemetry import metrics
from pydantic import Field, model_validator

from agent.baseline.contracts import BoundaryError, Incident, Record
from agent.causal import investigator as single
from agent.budget import Budget, estimate
from agent.causal.contracts import Bundle, _ALLOWED, _OPERATIONS, support
from agent.contracts import Error, LLMError, Message, Reply, Request, Usage
from agent.groq import GroqProvider, _options
from agent.offline import MockProvider, ReplayProvider, fingerprint
from agent.operational_evidence import COLLECTION_SECONDS, Collection, Manual, Read, collect
from evaluation.capture.contracts import CaptureError

_duration = metrics.get_meter("shira.agent").create_histogram("shira.incident.duration", unit="s")


def _check_projection(evidence, answer, window):
    """Check the claims still visible in a report. Full provenance stays in the host View."""
    if isinstance(evidence, single.ProjectedReference):
        if answer.observation_refs != (evidence.id,):
            raise ValueError("Invalid reference citation")
        return
    facts = evidence.facts
    if (len({f.id for f in facts}) != len(facts) or len({f.group for f in facts}) != 1
            or len({(f.source, f.result) for f in facts}) != len(facts)
            or any(f.result not in _ALLOWED[f.source] or f.operation != _OPERATIONS[f.result]
                   or (f.http_status == 500) != (f.result == "response")
                   or f.offset_us >= window // timedelta(microseconds=1) for f in facts)):
        raise ValueError("Invalid operational facts")
    responses = [f for f in facts if f.result == "response"]
    if len(responses) != 1 or answer.observation_refs != (responses[0].id,):
        raise ValueError("Unsupported symptom citation")
    if any(f.offset_us >= responses[0].offset_us for f in facts if f.result != "response"):
        raise ValueError("Operation after response")
    results = {f.result for f in facts}
    if "connection_error" in results and results & {"read_ok", "exception"}:
        raise ValueError("Conflicting operation results")
    spans = {f.result: f.offset_us for f in facts if f.source == "mcp_trace"}
    if any(f.source == "orders_event" and f.result in spans and f.offset_us < spans[f.result] for f in facts):
        raise ValueError("Event precedes its operation")
    if "read_ok" in spans and any(f.result == "exception" and f.offset_us <= spans["read_ok"] for f in facts):
        raise ValueError("Serialization precedes read")
    if answer.causal_status == "supported":
        result = {"database_connection_failure": "connection_error", "application_exception": "exception"}[
            answer.root_cause]
        refs = {f.id for f in facts if f.result == result}
        if (refs != set(answer.cause_refs) or result == "exception" and "read_ok" not in results):
            raise ValueError("Unsupported causal citations")


def _wire_payload(request, *, causal=True):
    """Reconstruct the pinned Groq SDK envelope locally, without contacting the provider."""
    settings = single.SETTINGS
    body = {"messages": request.payload()["messages"], "model": settings.model,
            "include_reasoning": False, "max_completion_tokens": settings.max_completion_tokens,
            "n": 1, "reasoning_effort": settings.reasoning_effort,
            **_options(single.transport_request(request) if causal else request),
            "service_tier": "on_demand", "stop": None, "stream": False, "temperature": 0.7}
    return json.dumps(body, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def _wire_size(request):
    return len(_wire_payload(request))


class Report(Record):
    """The in-memory host report contains only typed state, never an MCP payload or rejected reply."""

    version: Literal["c1-operational-v1"] = "c1-operational-v1"
    scope: Incident
    subject: Literal["orders"] = "orders"
    provider: Literal["mock", "replay", "groq"]
    reads: tuple[Read, ...] = Field(max_length=8)
    search_count: int | None = Field(ge=0, le=10)
    evidence_gap: Literal["http_chain", "unsupported_status", "read", "checkout", "orders_access"] | None
    collection: Literal["ready", "insufficient", "unavailable", "rejected", "timeout"]
    observed_status: Literal[200, 500] | None
    validation: Literal["accepted", "rejected", "not_run"]
    failure: Literal["collection", "insufficient_evidence", "provider", "model", "validation",
                     "budget", "isolation", "timeout"] | None
    investigation: single.Outcome | None
    evidence: single.ProjectedFault | single.ProjectedReference | None
    collection_ms: float = Field(ge=0)
    elapsed_ms: float = Field(ge=0)

    @model_validator(mode="after")
    def check_result(self):
        if (self.scope.service, self.scope.method, self.scope.route, self.scope.alert,
                self.scope.observed_status) != ("gateway", "GET", "/orders", "review", None):
            raise ValueError("Invalid operational scope")
        if self.scope.end - self.scope.start > timedelta(seconds=60):
            raise ValueError("Excessive scope")
        reads = {r.source: r.status for r in self.reads}
        if self.collection_ms > self.elapsed_ms or len(reads) != len(self.reads):
            raise ValueError("Invalid measurements")
        if ("trace_lookup" in reads and (self.search_count != 1 or reads.get("trace_search") != "observed")
                or self.collection == "ready" and reads.get("trace_lookup") not in ("observed", "insufficient")
                or self.collection == "ready" and reads.get("trace_lookup") == "insufficient"
                and (self.observed_status == 200 or isinstance(self.evidence, single.ProjectedFault)
                     and len(self.evidence.facts) > 1)
                or self.observed_status == 500 and reads.get("orders_logs") != "observed"
                or self.evidence_gap and self.collection != "insufficient"):
            raise ValueError("Inconsistent discovery")
        if (self.collection == "ready") != (self.observed_status is not None):
            raise ValueError("Inconsistent observation")
        if (self.evidence is not None) != (self.validation == "accepted"):
            raise ValueError("Inconsistent citation inventory")
        if self.investigation:
            outcome = self.investigation
            if self.collection != "ready" or self.failure != outcome.failure:
                raise ValueError("Inconsistent investigation")
            if outcome.diagnosis and ((outcome.diagnosis.outcome == "healthy") != (self.observed_status == 200)):
                raise ValueError("Contradictory response")
            if (self.provider != "groq" and outcome.wire_sends
                    or self.provider == "groq" and outcome.response != "none" and outcome.wire_sends != 1
                    or outcome.wire_bytes + 320 > 12_000):
                raise ValueError("Inconsistent provider exchange")
            if outcome.diagnosis and self.evidence is not None:
                if (isinstance(self.evidence, single.ProjectedReference) != (self.observed_status == 200)
                        or not outcome.worker_verified):
                    raise ValueError("Inconsistent projected evidence")
                request = self._request()
                if fingerprint(request) != outcome.request_sha256:
                    raise ValueError("Changed projection")
                if outcome.wire_sends and outcome.wire_bytes != _wire_size(request):
                    raise ValueError("Inconsistent wire size")
                _check_projection(self.evidence, outcome.diagnosis, self.scope.end - self.scope.start)
                budget = Budget(single.SETTINGS)
                reserved = budget.reserve(request)
                budget.reconcile(reserved, outcome.usage or Usage())
                if outcome.estimated_input != estimate(request) or outcome.charged != budget.totals.charged:
                    raise ValueError("Inconsistent investigation accounting")
        elif self.failure not in ("collection", "insufficient_evidence", "timeout", "provider", "isolation", "budget"):
            raise ValueError("Invalid pre-dispatch failure")
        if self.collection != "ready" and self.failure != {
                "insufficient": "insufficient_evidence", "timeout": "timeout",
                "unavailable": "collection", "rejected": "collection"}[self.collection]:
            raise ValueError("Inconsistent collection failure")
        validation = "accepted" if not self.failure else "rejected" if self.failure == "validation" else "not_run"
        if self.validation != validation:
            raise ValueError("Inconsistent validation")
        return self

    def _request(self):
        user = Message("user", json.dumps(self.evidence.model_dump(mode="json")))
        return Request((Message("system", single.PROMPT), user), single.Answer)


def _mock(view):
    """Exercise the same one-call path with a deterministic synthetic answer from approved facts."""
    if isinstance(view.evidence, Bundle):
        cause, refs = support(view.evidence)
        answer = single.Answer(
            service="orders", outcome="diagnosed", observable="http_error", http_status=500,
            causal_status="supported" if cause else "inconclusive", root_cause=cause,
            observation_refs=tuple(f.evidence_id for f in view.evidence.facts if f.result == "response"),
            cause_refs=tuple(sorted(refs)), missing=() if cause else ("corroboration",),
            uncertainty=None if cause else "unverified_cause")
    else:
        answer = single.Answer(service="orders", outcome="healthy", observable=None, http_status=None,
                               causal_status="not_applicable", root_cause=None, observation_refs=(view.reference_id,),
                               cause_refs=(), missing=(), uncertainty=None)
    return MockProvider(Reply(finish="stop", text=answer.model_dump_json()))


async def investigate(trigger: Manual, provider: MockProvider | ReplayProvider | Literal["mock", "live"]) -> Report:
    """One fresh scope, one bounded collection, and at most one independently validated response."""
    return await _run(trigger, provider)


async def _run(trigger, provider, *, enrichment=None):
    trigger = Manual.parse(trigger)
    if type(provider) is MockProvider or (type(provider) is str and provider == "mock"):
        mode = "mock"
    elif type(provider) is ReplayProvider:
        mode = "replay"
    elif type(provider) is str and provider == "live":
        mode = "groq"
    else:
        raise BoundaryError("Unsupported provider")
    started = monotonic()
    collection = Collection.begin(trigger)
    result = observation = projection = None
    failure = "collection"
    try:
        deadline = started + COLLECTION_SECONDS
        task = asyncio.create_task(asyncio.to_thread(collect, collection, deadline))
        try:
            view = await asyncio.shield(task)
        except asyncio.CancelledError:
            collection.cancelled.set()
            await asyncio.gather(task, return_exceptions=True)
            raise
        if monotonic() >= deadline:
            raise TimeoutError
        if view is None:
            if any(v in ("observed", "insufficient", "empty") for v in collection.reads.values()):
                status, failure = "insufficient", "insufficient_evidence"
            else:
                status = "unavailable"
        else:
            view = single.View.parse(view)
            if view.incident_id != collection.scope.incident_id:
                raise BoundaryError("Wrong incident")
            if isinstance(view.evidence, Bundle):
                incident = view.evidence.incident
                if (incident.start, incident.end) != (collection.scope.start, collection.scope.end):
                    raise BoundaryError("Wrong evidence interval")
            status = "ready"
            observation = 500 if isinstance(view.evidence, Bundle) else view.evidence.orders_status
    except TimeoutError:
        status, failure = "timeout", "timeout"
    except (OSError, EOFError):
        status = "unavailable"
    except (CaptureError, ValueError, TypeError, KeyError, AttributeError, OverflowError, RecursionError):
        status = "rejected"
    collected = monotonic()
    if status == "ready":
        try:
            # The report resolves citations locally using the same allowlisted facts
            # that the investigator will project and independently verify.
            data = single.prepare(view).messages[-1].content
            projection = single.WorkerInput.model_validate_json('{"evidence":' + data + '}').evidence
            if enrichment is not None:
                result = await enrichment.investigate(view, projection, _mock(view) if type(provider) is str else provider)
            elif mode == "groq":
                # Only an explicit host authorization can construct a fresh live adapter.
                result = await single._execute(view, GroqProvider(single.SETTINGS, baseline=True))
            else:
                result = await single.investigate(view, _mock(view) if type(provider) is str else provider)
            failure = result.failure
        except LLMError as exc:
            failure = "budget" if exc.category == Error.BUDGET else "provider"
        except (OSError, ValueError, TypeError, OverflowError, RecursionError):
            failure = "isolation"
    validation = "accepted" if not failure else "rejected" if failure == "validation" else "not_run"
    elapsed = monotonic() - started
    report_type = Report if enrichment is None else enrichment.report
    report = report_type(scope=collection.scope, provider=mode, collection=status, observed_status=observation,
                    reads=tuple(Read(source=k, status=v) for k, v in collection.reads.items()),
                    search_count=collection.search_count,
                    evidence_gap=collection.gap if status == "insufficient" else None,
                    validation=validation, failure=failure, investigation=result,
                    evidence=projection if validation == "accepted" else None,
                    collection_ms=(collected - started) * 1000, elapsed_ms=elapsed * 1000)
    _duration.record(elapsed, {"provider": mode, "collection": status, "outcome": failure or "accepted"})
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--lookback-seconds", type=int, required=True, choices=range(1, 46), metavar="1..45")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--mock", action="store_true", help="Use a synthetic answer with read-only local MCP evidence")
    mode.add_argument("--live", action="store_true", help="Authorize one Groq request with approved evidence")
    args = parser.parse_args()
    report = asyncio.run(investigate(Manual(lookback_seconds=args.lookback_seconds), "live" if args.live else "mock"))
    print(report.model_dump_json())
    return int(report.failure is not None)


if __name__ == "__main__":
    raise SystemExit(main())
