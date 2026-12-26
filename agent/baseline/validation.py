"""Validate constrained claims against the authorized evidence for this incident."""

from .authorization import ReviewedRag, authorize
from .contracts import (
    BoundaryError, Diagnosis, Evidence, Health, Incident, Limits, Log, Metric, SLOW_MS, Span,
)

_CAUSAL_SIGNALS = {
    "database_connection_failure": ("db_connect_error", "connection_error"),
    "downstream_timeout": ("deadline_exceeded", "timeout"),
    "application_exception": ("uncaught_exception", "exception"),
    "database_latency": ("slow_query", "slow_operation"),
}


def _service_response(fact: Log | Span) -> bool:
    # A child span reports the dependency's response, which the handler can translate or recover from.
    return isinstance(fact, Log) or fact.dependency is None


def _supports_observation(incident: Incident, diagnosis: Diagnosis, item: Evidence) -> bool:
    for fact in item.facts:
        if diagnosis.observable == "http_error" and isinstance(fact, (Log, Span)):
            if _service_response(fact) and fact.status == diagnosis.http_status:
                return True
        if diagnosis.observable == "latency":
            if isinstance(fact, Span) and fact.duration_ms > SLOW_MS:
                return True
            if (not incident.route and isinstance(fact, Metric)
                    and fact.name == "average_request_duration" and fact.value > SLOW_MS):
                return True
        if diagnosis.observable == "health_failure" and isinstance(fact, Health) and not fact.healthy:
            return True
    return False


def _healthy(incident: Incident, cited: list[Evidence], records: tuple[Evidence, ...]) -> bool:
    if incident.observed_status is not None and incident.observed_status >= 400:
        return False
    if any(item.operation == "direct_health" for item in records):
        # B2 counts the entire isolated workload. Its health probe is instantaneous,
        # and the complete access log supplies positive status evidence instead of a rate.
        return ({r.operation for r in cited} >= {"direct_health", "direct_metrics", "docker_access_log"}
                and all(f.status == 200 for r in records for f in r.facts if isinstance(f, (Health, Log, Span)))
                and all(0 < f.duration_ms <= SLOW_MS for r in records for f in r.facts if isinstance(f, Span))
                and all(0 < f.value <= SLOW_MS for r in records for f in r.facts
                        if isinstance(f, Metric) and f.name == "average_request_duration"))
    checks = set()
    for item in cited:
        if len(item.facts) != 1:
            return False
        fact = item.facts[0]
        if (isinstance(fact, (Span, Log)) and _service_response(fact) and item.route == incident.route
                and fact.status is not None and 200 <= fact.status < 300):
            if isinstance(fact, Span) and fact.duration_ms > SLOW_MS:
                return False
            checks.add("route")
            continue
        if item.start != incident.start or item.end != incident.end:
            return False
        if isinstance(fact, Health) and fact.healthy:
            checks.add("health")
        elif isinstance(fact, Metric) and (
            (fact.name == "request_count" and fact.value >= 3)
            or (fact.name == "http_5xx_rate" and fact.value == 0)
            or (fact.name == "average_request_duration" and 0 < fact.value <= SLOW_MS)
        ):
            checks.add(fact.name)
        else:
            return False
    for item in records:
        if item.status in ("unavailable", "rejected", "failed"):
            return False
        for fact in item.facts:
            if isinstance(fact, Health) and not fact.healthy:
                return False
            if isinstance(fact, (Log, Span)) and (fact.event or (fact.status is not None and fact.status >= 400)):
                return False
            if isinstance(fact, Span) and fact.duration_ms > SLOW_MS:
                return False
            if isinstance(fact, Metric) and (
                (fact.name == "http_5xx_rate" and fact.value > 0)
                or (fact.name == "average_request_duration" and not 0 < fact.value <= SLOW_MS)
                or (fact.name == "request_count" and fact.value < 3)
                or (fact.name == "request_rate" and fact.value == 0
                    and item.start == incident.start and item.end == incident.end)
            ):
                return False
    required = {"health", "request_count", "http_5xx_rate", "average_request_duration"}
    if incident.route:
        required.add("route")
    return required <= checks


def _causal(diagnosis: Diagnosis, cited: list[Evidence], observations: list[Evidence]) -> bool:
    if {item.source for item in cited} != {"logs", "traces"}:
        return False
    if cited[0].provenance == cited[1].provenance:
        return False
    if max(item.start for item in cited) >= min(item.end for item in cited):
        return False
    if diagnosis.root_cause == "database_latency":
        if diagnosis.observable != "latency":
            return False
    elif diagnosis.observable != "http_error" or diagnosis.http_status < 500:
        return False
    # Require one identifiable request in each source. A status or duration alone is insufficient.
    if any(len(item.facts) != 1 for item in cited):
        return False
    log = next(item.facts[0] for item in cited if item.source == "logs")
    span = next(item.facts[0] for item in cited if item.source == "traces")
    if (log.event, span.event) != _CAUSAL_SIGNALS[diagnosis.root_cause]:
        return False
    if diagnosis.root_cause in ("database_connection_failure", "database_latency") and span.dependency != "database":
        return False
    if log.correlation != span.correlation or log.status != span.status:
        return False
    if diagnosis.http_status is not None and log.status != diagnosis.http_status:
        return False
    return any(item.evidence_id in diagnosis.cause_refs for item in observations)


def validate_diagnosis(incident: Incident, evidence: tuple[Evidence, ...], diagnosis: Diagnosis, *,
                       limits: Limits = Limits(), reviews: ReviewedRag | None = None) -> Diagnosis:
    """Use the exact disclosed bundle. Reject unsupported claims rather than repairing them."""
    incident = Incident.parse(incident)
    records = authorize(incident, evidence, limits=limits, reviews=reviews)
    diagnosis = Diagnosis.parse(diagnosis)
    if incident.service != diagnosis.service:
        raise BoundaryError("Diagnosis service mismatch")
    by_id = {item.evidence_id: item for item in records if item.status == "observed"}
    if any(ref not in by_id for ref in diagnosis.observation_refs + diagnosis.cause_refs):
        raise BoundaryError("Unknown or unavailable citation")
    observations = [by_id[ref] for ref in diagnosis.observation_refs]
    causes = [by_id[ref] for ref in diagnosis.cause_refs]
    if diagnosis.outcome == "healthy" and not _healthy(incident, observations, records):
        raise BoundaryError("Insufficient health evidence")
    if diagnosis.outcome == "diagnosed":
        if (diagnosis.observable == "http_error" and incident.observed_status is not None
                and incident.observed_status >= 400 and incident.observed_status != diagnosis.http_status):
            raise BoundaryError("Status contradicts incident")
        if not all(_supports_observation(incident, diagnosis, item) for item in observations):
            raise BoundaryError("Unsupported observation")
        if diagnosis.root_cause and not _causal(diagnosis, causes, observations):
            raise BoundaryError("Unsupported causal assertion")
    return diagnosis
