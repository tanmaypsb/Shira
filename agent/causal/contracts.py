"""B6 v1. One Orders request, with distinct HTTP and operation observations."""

from datetime import timedelta
from hashlib import sha256
import json
from secrets import token_hex
from typing import Annotated, Literal

from pydantic import BeforeValidator, Field, model_validator

from agent.baseline.contracts import (
    BoundaryError, Diagnosis, Digest, EvidenceId, Incident, IncidentId, Limits, Record, Window,
)
from agent.baseline.disclosure import _check_payload
from agent.contracts import Message, Request

Cause = Literal["database_connection_failure", "application_exception"]


def _integer_status(value):
    # Literal equality alone accepts 500.0 as 500.
    if type(value) is not int:
        raise ValueError("Expected an integer HTTP status")
    return value


ErrorStatus = Annotated[Literal[500], BeforeValidator(_integer_status)]
HealthyStatus = Annotated[Literal[200], BeforeValidator(_integer_status)]
Group = Annotated[str, Field(pattern=r"^g_[a-f0-9]{16}$", max_length=18)]
Source = Literal["orders_access", "orders_event", "mcp_trace"]
Result = Literal["response", "connection_error", "read_ok", "exception"]
_ALLOWED = {
    "orders_access": {"response"},
    "orders_event": {"connection_error", "exception"},
    "mcp_trace": {"connection_error", "read_ok", "exception"},
}
_OPERATIONS = {
    "response": "orders_http", "connection_error": "postgres_checkout",
    "read_ok": "postgres_read", "exception": "orders_serialization",
}


class Fact(Window):
    incident_id: IncidentId
    evidence_id: EvidenceId
    group: Group
    source: Source
    result: Result
    http_status: ErrorStatus | None
    # Raw source bytes and individual record identity are local only.
    source_sha256: Digest
    provenance: Digest

    @model_validator(mode="after")
    def check_fact(self):
        if (self.result not in _ALLOWED[self.source]
                or (self.http_status is not None) != (self.result == "response")):
            raise ValueError("Invalid observation type")
        return self


class Bundle(Record):
    version: Literal["b6-evidence-v1"] = "b6-evidence-v1"
    incident: Incident
    facts: tuple[Fact, ...] = Field(min_length=1, max_length=16)

    @model_validator(mode="after")
    def check_scope(self):
        i = self.incident
        if ((i.service, i.method, i.route, i.alert, i.observed_status)
                != ("orders", "GET", "/orders", "http_error", 500)
                or (i.end - i.start).total_seconds() > 60):
            raise ValueError("Invalid causal scope")
        seen = set()
        ids, origins, groups = set(), set(), set()
        hashes = {}
        backends = {}
        for f in self.facts:
            if (f.incident_id != i.incident_id or not i.start <= f.start < f.end <= i.end
                    or f.evidence_id in ids or f.provenance in origins or (f.source, f.result) in seen):
                raise ValueError("Invalid causal provenance")
            ids.add(f.evidence_id)
            origins.add(f.provenance)
            groups.add(f.group)
            seen.add((f.source, f.result))
            # One Docker stream can contain both an access line and a structured event.
            backend = "tempo" if f.source == "mcp_trace" else "docker"
            if (hashes.setdefault(f.source_sha256, backend) != backend
                    or backends.setdefault(backend, f.source_sha256) != f.source_sha256):
                raise ValueError("Reused source")
        kinds = {f.result for f in self.facts}
        if (len(groups) != 1 or "response" not in kinds
                or ("connection_error" in kinds and kinds & {"read_ok", "exception"})):
            raise ValueError("Inconsistent request")
        response = next(f for f in self.facts if f.result == "response")
        spans = {f.result: f for f in self.facts if f.source == "mcp_trace"}
        for f in self.facts:
            if f is not response and f.end > response.start:
                raise ValueError("Observation after response")
            if f.source == "orders_event" and f.result in spans:
                span = spans[f.result]
                if not span.start <= f.start < f.end <= span.end:
                    raise ValueError("Uncorrelated event")
        if ("read_ok" in spans and any(f.start < spans["read_ok"].end
                                      for f in self.facts if f.result == "exception")):
            raise ValueError("Invalid operation order")
        return self

    def fingerprint(self):
        return sha256(self.model_dump_json().encode()).hexdigest()


class CausalDiagnosis(Diagnosis):
    """The two cause citations identify distinct records from the same operation."""

    service: Literal["orders"]
    outcome: Literal["diagnosed"]
    observable: Literal["http_error"]
    http_status: ErrorStatus
    root_cause: Cause | None

    @model_validator(mode="after")
    def check_symptom(self):
        if self.causal_status == "inconclusive" and (
                self.missing != ("corroboration",) or self.uncertainty != "unverified_cause"):
            raise ValueError("Invalid uncertainty")
        return self


class Reference(Record):
    """Healthy engineering check. It has no diagnosis schema or intervention fields."""
    version: Literal["b6-reference-v1"] = "b6-reference-v1"
    gateway_status: HealthyStatus
    orders_status: HealthyStatus
    operation: Literal["postgres_read"]
    result: Literal["read_ok"]
    http_status: None

    def projection(self):
        message = Message("user", Reference.parse(self).model_dump_json())
        request = Request((message,))
        _check_payload(request, Limits())
        return request


def support(bundle: Bundle) -> tuple[Cause | None, frozenset[str]]:
    """Only the evidence determines support. The evaluator's intervention is never an input."""
    bundle = Bundle.parse(bundle)
    for result, cause in (("connection_error", "database_connection_failure"), ("exception", "application_exception")):
        matches = [f for f in bundle.facts if f.result == result]
        if ({f.source for f in matches} == {"orders_event", "mcp_trace"}
                and (result != "exception" or any(f.result == "read_ok" for f in bundle.facts))):
            return cause, frozenset(f.evidence_id for f in matches)
    return None, frozenset()


def validate(bundle: Bundle, diagnosis: CausalDiagnosis) -> CausalDiagnosis:
    bundle, diagnosis = Bundle.parse(bundle), CausalDiagnosis.parse(diagnosis)
    facts = {f.evidence_id: f for f in bundle.facts}
    if any(ref not in facts for ref in diagnosis.observation_refs + diagnosis.cause_refs):
        raise BoundaryError("invalid_citation")
    if any(facts[ref].result != "response" for ref in diagnosis.observation_refs):
        raise BoundaryError("unsupported_observation")
    if diagnosis.causal_status == "supported":
        cause, references = support(bundle)
        if diagnosis.root_cause != cause or set(diagnosis.cause_refs) != references:
            raise BoundaryError("unsupported_cause")
    return diagnosis


_PROMPT = (
    "B6 diagnosis v1. Diagnose the observed Orders HTTP 500 using only the supplied evidence. "
    "Cite the access response for the symptom. For a supported cause cite both matching "
    "orders_event and mcp_trace IDs. Connection error supports database_connection_failure. "
    "Exception supports application_exception only after a successful read in the same group. "
    "Otherwise use inconclusive, null root_cause, empty cause_refs, missing corroboration "
    "and unverified_cause. Operation results have no HTTP status."
)


def disclose(bundle: Bundle, limits: Limits = Limits()) -> Request:
    """Project only fixed values. Keep the exact validated bundle for citation checks."""
    bundle, limits = Bundle.parse(bundle), Limits.parse(limits)
    if len(bundle.facts) > limits.max_evidence:
        raise BoundaryError("Evidence limit exceeded")
    for source in _ALLOWED:
        if sum(f.source == source for f in bundle.facts) > limits.max_facts_per_source:
            raise BoundaryError("Source limit exceeded")
    projection = {
        "version": bundle.version, "service": "orders", "method": "GET", "route": "/orders",
        "facts": [
            {"id": f.evidence_id, "group": f.group, "source": f.source, "operation": _OPERATIONS[f.result],
             "result": f.result,
             "http_status": f.http_status, "offset_us": (f.start - bundle.incident.start) // timedelta(microseconds=1)}
            for f in bundle.facts
        ],
    }
    request = Request((Message("system", _PROMPT), Message("user", json.dumps(projection))), CausalDiagnosis)
    _check_payload(request, limits)
    return request


def new_id():
    return "ev_" + token_hex(8)
