"""Engineering fixtures only. No recorded incident, benchmark split or provider interaction."""

from hashlib import sha256
import json
import os
from pathlib import Path
from uuid import UUID

from agent.baseline.investigator import _demo
from agent.contracts import Error, LLMError, Reply
from agent.offline import MockProvider
from evaluation.capture.contracts import Manifest
from .scoring import Case, Expected, Plan


def _id(label):
    return UUID(bytes=sha256(label.encode()).digest()[:16], version=4).hex


def _write(path: Path, raw: bytes):
    with open(path, "xb", opener=lambda name, flags: os.open(name, flags, 0o600)) as stream:
        stream.write(raw)


def _provider():
    # Deliberately scripted replies. This list is independent of the judgment loader.
    _, _, reply = _demo()
    def changed(**fields):
        return Reply(finish="stop", text=json.dumps({**json.loads(reply.text), **fields}))

    healthy = changed(outcome="healthy", observable=None, http_status=None, causal_status="not_applicable",
                      observation_refs=[f"ev_{n:016x}" for n in (1, 2, 3)], missing=[], uncertainty=None)
    abstention = changed(outcome="inconclusive", observable=None, http_status=None, observation_refs=[],
                         missing=["traffic"], uncertainty="insufficient")
    return MockProvider(
        healthy, reply, changed(observable="latency", http_status=None, observation_refs=["ev_0000000000000007"]),
        # The fourth synthetic case has two supported symptoms. The scripted answer
        # selects the secondary HTTP symptom instead of the independently chosen target.
        reply,
        changed(causal_status="supported", root_cause="application_exception",
                cause_refs=["ev_0000000000000003", "ev_0000000000000007"], uncertainty=None, missing=[]),
        changed(observation_refs=["ev_ffffffffffffffff"]), LLMError(Error.TEMPORARY), LLMError(Error.TIMEOUT),
        abstention,
    )


def engineering(root: Path):
    """Create a private synthetic dataset in a new evaluator directory."""
    for name in ("private", "exports", "judgments", "inputs", "reports"):
        (root / name).mkdir(mode=0o700)
    cases = []
    # Workload inputs and expected outcomes are independent, fixed engineering fixtures.
    workloads = ((200, 20), (500, 20), (200, 500), (500, 500), (500, 20), (500, 20),
                 (500, 20), (500, 20), None, (500, 20), (200, 20), (200, 20))
    labels = ("healthy", "http_error", "latency", "latency", "http_error", "http_error",
              "http_error", "http_error", "inconclusive", "http_error", "healthy", "healthy")
    for index, (workload, symptom) in enumerate(zip(workloads, labels, strict=True)):
        case_id, incident_id = _id(f"case/{index}"), _id(f"incident/{index}")
        _, export, _ = _demo()
        payload = json.loads(export.data)
        payload["incident"]["incident_id"] = incident_id
        if workload:
            status, duration = workload
            for row in payload["observations"]:
                if row["backend"] in ("docker_access_log", "tempo_lookup"):
                    row["statuses"] = [status]*row["count"]
                if row["backend"] in ("direct_metrics", "tempo_lookup"):
                    row["durations_ms"] = [float(duration)]
        raw = json.dumps(payload if workload else payload["incident"]).encode()
        digest = sha256(raw).hexdigest()
        truth = Expected(case_id=case_id, incident_id=incident_id, input_sha256=digest, symptom=symptom,
                         http_status=500 if symptom == "http_error" else None)
        judgment = truth.model_dump_json().encode()
        _write(root / "judgments" / (case_id + ".json"), judgment)
        cases.append(Case(case_id=case_id, incident_id=incident_id, input_sha256=digest,
                          truth_sha256=sha256(judgment).hexdigest(),
                          input_kind="capture" if workload else "synthetic_missing"))
        if not workload:
            _write(root / "inputs" / (incident_id + ".json"), raw)
        elif index != 10:
            directory = root / "private" / incident_id
            directory.mkdir(mode=0o700)
            manifest = Manifest(incident_id=incident_id, project="b2"+incident_id, engine_id="synthetic",
                                state="quarantined" if index == 9 else "complete", creation_started=True,
                                cleaned=True, recovered=True, export_sha256=None if index == 9 else digest)
            _write(directory / "manifest.json", manifest.model_dump_json().encode())
            if index != 9:
                _write(root / "exports" / (incident_id + ".json"), raw if index != 11 else b"{}")
    return Plan(run_id=_id("run"), kind="synthetic", cases=tuple(cases)), _provider()
