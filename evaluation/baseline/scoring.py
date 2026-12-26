"""Versioned, evaluator-only scoring. No provider, retrieval or label lookup here."""

from decimal import Decimal
from statistics import median
from typing import Annotated, Literal

from pydantic import Field, model_validator

from agent.baseline.contracts import Cause, Diagnosis, Digest, IncidentId, Record, Status
from agent.baseline.investigator import Investigation, Rejection

VERSION = "shira-baseline-v1"
Symptom = Literal["healthy", "http_error", "latency", "health_failure", "inconclusive"]
Eligibility = Literal["eligible", "missing", "quarantined", "invalid_capture", "invalid_truth"]
Price = Annotated[Decimal, Field(ge=0, le=1_000_000, decimal_places=6, allow_inf_nan=False)]


class Case(Record):
    case_id: IncidentId
    incident_id: IncidentId
    input_sha256: Digest
    truth_sha256: Digest
    input_kind: Literal["capture", "synthetic_missing", "mcp"] = "capture"


class Expected(Record):
    version: Literal[1] = 1
    case_id: IncidentId
    incident_id: IncidentId
    input_sha256: Digest
    symptom: Symptom
    http_status: Status | None = None
    cause: Cause | None = None
    causal_basis: Literal["none", "independent", "synthetic_test_only"] = "none"

    @model_validator(mode="after")
    def check_truth(self):
        if (self.symptom == "http_error") != (self.http_status is not None):
            raise ValueError("Status required only for HTTP errors")
        if self.http_status is not None and self.http_status < 400:
            raise ValueError("Expected error status")
        if (self.cause is None) != (self.causal_basis == "none"):
            raise ValueError("Missing causal basis")
        if self.cause and self.symptom not in ("http_error", "latency"):
            raise ValueError("Invalid causal target")
        if self.cause and (self.cause == "database_latency") != (self.symptom == "latency"):
            raise ValueError("Incompatible cause")
        if self.cause and self.http_status is not None and self.http_status < 500:
            raise ValueError("Incompatible status")
        return self


class Pricing(Record):
    """An operator attests a reviewed pricing document for this exact model."""

    model: Literal["openai/gpt-oss-120b"]
    verified_source_sha256: Digest
    input_usd_per_million: Price
    output_usd_per_million: Price


class Plan(Record):
    version: Literal[1] = 1
    run_id: IncidentId
    kind: Literal["synthetic", "capture", "pilot"]
    cases: tuple[Case, ...] = Field(min_length=1, max_length=64)

    @model_validator(mode="after")
    def unique_cases(self):
        for ids in ([c.case_id for c in self.cases], [c.incident_id for c in self.cases]):
            if len(ids) != len(set(ids)):
                raise ValueError("Duplicate case")
        allowed = {"synthetic": {"capture", "synthetic_missing"}, "capture": {"capture"}, "pilot": {"mcp"}}
        if any(c.input_kind not in allowed[self.kind] for c in self.cases):
            raise ValueError("Input outside evaluation scope")
        return self


class Score(Record):
    symptom: bool | None
    health_class: bool | None
    causal: bool | None
    synthetic_causal: bool | None
    abstention: bool | None
    unsupported_cause: bool
    citations: bool | None
    evidence_support: bool | None


def score(expected: Expected, diagnosis: Diagnosis | None, rejection: Rejection | None = None) -> Score:
    """Score validated claims only. A rejected or missing diagnosis never earns credit."""
    expected = Expected.parse(expected)
    if diagnosis is not None:
        diagnosis = Diagnosis.parse(diagnosis)
        if rejection:
            raise ValueError("Rejected diagnosis cannot score")
    outcome = diagnosis.outcome if diagnosis else None
    observed = (diagnosis.observable or outcome) if diagnosis else None
    symptom = expected.symptom
    answerable = symptom != "inconclusive"
    correct = bool(diagnosis and observed == symptom
                   and (symptom != "http_error" or diagnosis.http_status == expected.http_status))
    cause_correct = bool(correct and diagnosis and diagnosis.causal_status == "supported"
                         and diagnosis.root_cause == expected.cause)
    abstention = None
    if not answerable:
        abstention = outcome == "inconclusive"
    elif symptom != "healthy" and expected.cause is None:
        abstention = bool(correct and diagnosis and diagnosis.causal_status == "inconclusive")
    # A valid but incorrect diagnosis can still cite real, structurally supported evidence.
    has_claim = outcome in ("healthy", "diagnosed")
    citations = True if has_claim else None
    support = citations
    if rejection in ("invalid_citation", "unsupported_cause", "unsupported_observation"):
        citations = rejection != "invalid_citation"
        support = False
    return Score(
        symptom=correct if answerable else None,
        health_class=(outcome == ("healthy" if symptom == "healthy" else "diagnosed")) if answerable else None,
        causal=cause_correct if expected.causal_basis == "independent" else None,
        synthetic_causal=cause_correct if expected.causal_basis == "synthetic_test_only" else None,
        abstention=abstention, unsupported_cause=rejection == "unsupported_cause",
        citations=citations, evidence_support=support,
    )


class Result(Record):
    case: Case
    eligibility: Eligibility
    execution: Investigation | None
    score: Score | None
    error: Literal["execution_failed", "timeout", "invalid_result", "invalid_truth"] | None = None
    detection_ms: None = None

    @model_validator(mode="after")
    def validate_result(self):
        if self.eligibility == "eligible":
            if self.score is None or (self.execution is None) == (self.error is None):
                raise ValueError("Missing execution or score")
            if self.error and any(self.score.model_dump().values()):
                raise ValueError("Execution failure cannot earn credit")
        elif self.score is not None or (self.eligibility != "invalid_truth" and (self.execution or self.error)):
            raise ValueError("Invalid exclusion")
        if self.execution and self.execution.incident_id != self.case.incident_id:
            raise ValueError("Mismatched execution")
        return self


class Rate(Record):
    numerator: int = Field(ge=0)
    denominator: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_counts(self):
        if self.numerator > self.denominator:
            raise ValueError("Invalid rate")
        return self

    def display(self):
        return f"{self.numerator}/{self.denominator}" if self.denominator else "unavailable (n=0)"


class Timing(Record):
    samples: int = Field(ge=0)
    mean_ms: float | None
    median_ms: float | None


class Summary(Record):
    planned: int
    attempted: int
    eligible: int
    ineligible: int
    completed: int
    operational_failures: int
    timeouts: int
    completion: Rate
    failure_rate: Rate
    symptom: Rate
    health_class: Rate
    causal: Rate
    synthetic_causal: Rate
    abstention: Rate
    unsupported_cause: Rate
    citations: Rate
    evidence_support: Rate
    elapsed: Timing
    collection: Timing
    provider: Timing
    evidence_attempts: int | None
    evidence_successes: int | None
    provider_attempts: int | None
    estimated_input: int | None
    reported_input: int | None
    reported_output: int | None
    reported_total: int | None
    estimated_cost_usd: Decimal | None
    detection_ms: None = None


def _rate(values):
    applicable = [v for v in values if v is not None]
    return Rate(numerator=sum(applicable), denominator=len(applicable))


def _timing(values):
    available = [v for v in values if v is not None]
    return Timing(samples=len(available), mean_ms=sum(available)/len(available) if available else None,
                  median_ms=median(available) if available else None)


def _total(values):
    return sum(values) if values and all(v is not None for v in values) else None


def summarize(results: tuple[Result, ...], *, pricing: Pricing | None = None) -> Summary:
    rows = tuple(Result.parse(row) for row in results)
    attempted = [r for r in rows if r.eligibility in ("eligible", "invalid_truth")]
    scores = [r.score for r in rows if r.score is not None]
    measurements = [r.execution.measurements for r in attempted if r.execution]
    calls = [m for m in measurements if m.provider_attempts]
    completed = sum(bool(r.execution and r.execution.diagnosis and not r.error) for r in attempted)
    failures = len(attempted) - completed
    timeouts = sum(bool(r.error == "timeout" or (r.execution and r.execution.measurements.timed_out))
                   for r in attempted)

    known = len(measurements) == len(attempted)

    def usage(field):
        if not known:
            return None
        values = []
        for m in calls:
            u = m.usage
            if not u or u.malformed or (u.completion is not None and (u.reasoning or 0) > u.completion):
                return None
            if None not in (u.prompt, u.completion, u.total) and u.prompt + u.completion != u.total:
                return None
            values.append(getattr(u, field))
        return _total(values)

    prompt, output, total = (usage(key) for key in ("prompt", "completion", "total"))
    cost = None
    if pricing and prompt is not None and output is not None:
        price = Pricing.parse(pricing)
        cost = (price.input_usd_per_million * prompt + price.output_usd_per_million * output) / 1_000_000
    metrics = {name: _rate([getattr(s, name) for s in scores]) for name in Score.model_fields}
    return Summary(
        planned=len(rows), attempted=len(attempted), eligible=len(scores), ineligible=len(rows)-len(scores),
        completed=completed, operational_failures=failures, timeouts=timeouts,
        completion=Rate(numerator=completed, denominator=len(attempted)),
        failure_rate=Rate(numerator=failures, denominator=len(attempted)),
        elapsed=_timing([m.elapsed_ms for m in measurements]),
        collection=_timing([m.collection_ms for m in measurements]),
        provider=_timing([m.provider_ms for m in measurements]),
        evidence_attempts=sum(m.attempted_calls for m in measurements) if known else None,
        evidence_successes=sum(m.successful_calls for m in measurements) if known else None,
        provider_attempts=sum(m.provider_attempts for m in measurements) if known else None,
        estimated_input=_total([m.estimated_input for m in calls]) if known else None,
        reported_input=prompt, reported_output=output, reported_total=total, estimated_cost_usd=cost, **metrics,
    )
