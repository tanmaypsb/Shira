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
from agent.causal.contracts import Bundle, support
from agent.contracts import Error, LLMError, Message, Reply, Request
from agent.groq import GroqProvider
from agent.offline import MockProvider, ReplayProvider, fingerprint
from agent.operational_evidence import COLLECTION_SECONDS, Collection, Manual, Read, collect
from evaluation.capture.contracts import CaptureError

_duration = metrics.get_meter("shira.agent").create_histogram("shira.incident.duration", unit="s")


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
                or self.collection == "ready" and "trace_lookup" not in reads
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
            if self.provider != "groq" and outcome.wire_sends:
                raise ValueError("Unexpected wire send")
            if outcome.diagnosis and self.evidence is not None:
                if (isinstance(self.evidence, single.ProjectedReference) != (self.observed_status == 200)
                        or not outcome.worker_verified):
                    raise ValueError("Inconsistent projected evidence")
                if fingerprint(self._request()) != outcome.request_sha256:
                    raise ValueError("Changed projection")
                ids = ({self.evidence.id} if isinstance(self.evidence, single.ProjectedReference)
                       else {fact.id for fact in self.evidence.facts})
                if not set(outcome.diagnosis.observation_refs + outcome.diagnosis.cause_refs) <= ids:
                    raise ValueError("Unresolved citation")
        elif self.failure not in ("collection", "insufficient_evidence", "timeout", "provider", "isolation", "budget"):
            raise ValueError("Invalid pre-dispatch failure")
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
