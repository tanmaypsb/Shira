"""Evaluator-only B6 scoring. The expected cause comes from verified intervention records."""

from typing import Literal

from agent.baseline.contracts import BoundaryError, Digest, IncidentId, Record
from agent.causal.contracts import Bundle, Cause, CausalDiagnosis, validate
from evaluation.baseline.scoring import Expected, Score, score


class Truth(Record):
    version: Literal["b6-truth-v1"] = "b6-truth-v1"
    incident_id: IncidentId
    evidence_sha256: Digest
    cause: Cause


class Result(Record):
    version: Literal["b6-score-v1"] = "b6-score-v1"
    metrics: Score
    rejection: Literal["invalid_citation", "unsupported_cause", "unsupported_observation"] | None


def evaluate(truth: Truth, bundle: Bundle, diagnosis: CausalDiagnosis | None) -> Result:
    truth, bundle = Truth.parse(truth), Bundle.parse(bundle)
    if truth.incident_id != bundle.incident.incident_id or truth.evidence_sha256 != bundle.fingerprint():
        raise BoundaryError("Wrong evaluation input")
    expected = Expected(case_id=truth.incident_id, incident_id=truth.incident_id,
                        input_sha256=truth.evidence_sha256, symptom="http_error", http_status=500,
                        cause=truth.cause, causal_basis="independent")
    rejection = None
    if diagnosis is not None:
        diagnosis = CausalDiagnosis.parse(diagnosis)
        try:
            validate(bundle, diagnosis)
        except BoundaryError as exc:
            rejection = str(exc)
            diagnosis = None
    return Result(metrics=score(expected, diagnosis, rejection), rejection=rejection)
