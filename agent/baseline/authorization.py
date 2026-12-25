"""Deny-by-default evidence policy. Only trusted application code configures reviews."""

from collections import Counter
from hashlib import sha256
import json
from types import MappingProxyType

from rag.policy import CorpusPolicy

from .contracts import BoundaryError, Evidence, Incident, Limits, Rag, Span

_OPERATIONS = {
    "health": {"check_service_health"},
    "metrics": {"query_shira_metrics"},
    "logs": {"query_shira_logs"},
    "traces": {"search_traces", "get_trace_by_id"},
    "rag": {"approved_retrieval"},
}

# The existing approved_payloads corpus fingerprint, independent of vector storage.
_CORPUS_HASH = "5743f26c568a9684d846233168a42a3d5a254d93e4244ed1814a0228a7b82c7c"


def authorize_operation(source: str, operation: str) -> None:
    if type(source) is not str or type(operation) is not str or operation not in _OPERATIONS.get(source, ()):
        raise BoundaryError("Evidence operation denied")


def _approved_source(policy: CorpusPolicy, meta: dict) -> bool:
    if meta["source_type"] != "code" or meta["revision"] != policy.snapshot:
        return False
    source = next((s for s in policy.sources if s.path == meta["path"]), None)
    if (source is None or not source.path.startswith("apps/") or source.blob_id != meta["blob_id"] or source.symbols
            or source.path.split("/")[1] != meta["service"]):
        return False
    start, end = meta["line_start"], meta["line_end"]
    if type(start) is not int or type(end) is not int or not 1 <= start <= end:
        return False
    return not source.ranges or any(lo <= start <= end <= hi for lo, hi in source.ranges)


class ReviewedRag:
    """Bind separately reviewed summaries to exact Stage 1 payloads. Never trust a hit as an approval."""

    def __init__(self, payloads: dict, reviews: tuple[Rag, ...]):
        try:
            # Match rag.corpus.corpus_fingerprint without loading the RAG tokenizer or parser.
            if type(payloads) is not dict or len(payloads) != 125 or type(reviews) is not tuple:
                raise ValueError
            canonical = json.dumps(payloads, sort_keys=True, separators=(",", ":"), allow_nan=False)
            if sha256(canonical.encode()).hexdigest() != _CORPUS_HASH:
                raise ValueError
            policy = CorpusPolicy()
            approved = {}
            for item in reviews:
                review = Rag.parse(item)
                doc = payloads[review.chunk_id]
                meta = doc["metadata"]
                text = doc["text"]
                if (review.chunk_id in approved or doc["chunk_id"] != review.chunk_id
                        or not _approved_source(policy, meta)
                        or meta["content_sha256"] != review.content_sha256
                        or sha256(text.encode()).hexdigest() != review.content_sha256
                        or not policy.permits_text(text)):
                    raise ValueError
                approved[review.chunk_id] = (meta["service"], review)
            self._approved = MappingProxyType(approved)
            return
        except (KeyError, ValueError, TypeError, AttributeError, OverflowError, RecursionError):
            pass
        raise BoundaryError("RAG approval rejected")

    def permits(self, service: str, fact: Rag) -> bool:
        return getattr(self, "_approved", {}).get(fact.chunk_id) == (service, fact)


def authorize(incident: Incident, evidence: tuple[Evidence, ...], *,
              limits: Limits = Limits(), reviews: ReviewedRag | None = None) -> tuple[Evidence, ...]:
    """Revalidate at each boundary, including instances made by unchecked model_copy."""
    incident = Incident.parse(incident)
    limits = Limits.parse(limits)
    if type(evidence) is not tuple or len(evidence) > limits.max_evidence:
        raise BoundaryError("Invalid evidence bundle")
    if reviews is not None and type(reviews) is not ReviewedRag:
        raise BoundaryError("Invalid review policy")
    records = tuple(Evidence.parse(item) for item in evidence)
    ids = set()
    counts = Counter()
    for record in records:
        authorize_operation(record.source, record.operation)
        if (record.evidence_id in ids or record.incident_id != incident.incident_id
                or record.service != incident.service
                or not incident.start <= record.start < record.end <= incident.end):
            raise BoundaryError("Evidence outside incident scope")
        ids.add(record.evidence_id)
        counts[record.source] += len(record.facts)
        if counts[record.source] > limits.max_facts_per_source:
            raise BoundaryError("Evidence limit exceeded")
        if record.source in ("logs", "traces") and (record.route, record.method) != (incident.route, incident.method):
            raise BoundaryError("Evidence route mismatch")
        for fact in record.facts:
            if isinstance(fact, Rag) and (reviews is None or not reviews.permits(record.service, fact)):
                raise BoundaryError("Unapproved RAG disclosure")
            if isinstance(fact, Span):
                if record.operation == "search_traces" and (
                    fact.status is not None or fact.event or fact.dependency or fact.correlation
                ):
                    raise BoundaryError("Unsupported trace summary fields")
                if fact.dependency and fact.dependency != "database":
                    if (record.service != "gateway" or not record.route
                            or record.route.split("/")[1] != fact.dependency):
                        raise BoundaryError("Unapproved service relationship")
                if fact.dependency == "database" and record.service == "gateway":
                    raise BoundaryError("Unapproved service relationship")
    return records
