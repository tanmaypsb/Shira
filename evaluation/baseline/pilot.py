"""B5 evaluator for one frozen, ordered set of isolated MCP handoffs."""

import argparse
import asyncio
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from typing import Literal
from uuid import uuid4

from pydantic import Field, model_validator

from agent.baseline.collection import MAX_CALLS, PilotInput, pilot_view
from agent.baseline.contracts import Diagnosis, Digest, IncidentId, Limits, Record, SLOW_MS
from agent.baseline.investigator import DEADLINE, EXPERIMENT_PIN, PILOT_SETTINGS, PILOT_VERSION, investigate
from agent.baseline.worker import PROMPT_SHA256, PROMPT_VERSION, prepare
from agent.budget import Budget
from agent.groq import GroqProvider
from agent.offline import fingerprint
from evaluation.capture.contracts import Truth
from . import runner, scoring
from .smoke import read_handoff


SCHEDULE = (
    ("healthy", "complete"), ("http_500", "complete"), ("latency", "complete"),
    ("healthy", "complete"), ("latency", "complete"), ("http_500", "complete"),
    ("healthy", "complete"), ("latency", "complete"), ("http_500", "complete"),
    ("healthy", "health"), ("http_500", "metrics"), ("latency", "metrics"),
)
COUNT = len(SCHEDULE)
INTERVAL = 65
SCHEMA_SHA256 = sha256(json.dumps(Diagnosis.model_json_schema(), sort_keys=True,
                                  separators=(",", ":")).encode()).hexdigest()
CONFIG = runner.Configuration(settings=PILOT_SETTINGS, deadline_seconds=DEADLINE,
                              max_evidence_calls=MAX_CALLS, limits=Limits())
STOP_POLICY = "pause-on-scope-budget-timeout-quota-auth-request-or-uncertain-delivery-v1"


class Entry(Record):
    case: scoring.Case
    view: Literal["complete", "health", "metrics"]
    request_sha256: Digest
    export_sha256: Digest
    truth_source_sha256: Digest
    reservation: int = Field(gt=4096, le=16096)


class Manifest(Record):
    version: Literal["baseline-pilot-v1"] = PILOT_VERSION
    scoring_version: Literal["shira-baseline-v1"] = scoring.VERSION
    split: Literal["held_out"] = "held_out"
    run_id: IncidentId
    revision: str = Field(pattern="^[0-9a-f]{40}$")
    implementation_sha256: Digest
    configuration: runner.Configuration
    prompt_version: Literal["baseline-v2"] = PROMPT_VERSION
    prompt_sha256: Digest = PROMPT_SHA256
    schema_sha256: Digest = SCHEMA_SHA256
    provider: Literal["groq"] = "groq"
    temperature: Literal[0.7] = 0.7
    strict: Literal[True] = True
    include_reasoning: Literal[False] = False
    interval_seconds: Literal[65] = INTERVAL
    stop_policy: str = STOP_POLICY
    request_limit: Literal[12] = COUNT
    token_limit: int
    entries: tuple[Entry, ...] = Field(min_length=COUNT, max_length=COUNT)

    @model_validator(mode="after")
    def validate_plan(self):
        if (self.configuration != CONFIG or self.prompt_sha256 != PROMPT_SHA256 or self.stop_policy != STOP_POLICY
                or self.schema_sha256 != SCHEMA_SHA256 or self.token_limit != sum(e.reservation for e in self.entries)
                or tuple(e.view for e in self.entries) != tuple(view for _, view in SCHEDULE)
                or len({e.request_sha256 for e in self.entries}) != COUNT):
            raise ValueError("Invalid frozen configuration")
        self.plan()
        return self

    def plan(self):
        return scoring.Plan(run_id=self.run_id, kind="pilot", cases=tuple(e.case for e in self.entries))

    def configuration_sha256(self):
        fields = self.model_dump(mode="json", exclude={"entries", "run_id", "revision", "implementation_sha256",
                                                       "token_limit", "split"})
        return sha256(json.dumps(fields, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _input(root, incident_id, view):
    if incident_id == EXPERIMENT_PIN.incident_id or any(root.glob("*" + incident_id + ".lock")):
        raise ValueError("Smoke case excluded")
    incident, capture, records = read_handoff(root, incident_id)
    # The full capture has passed from_mcp. Only the frozen view can enter the provider.
    visible = pilot_view(records, view)
    request = prepare(incident, visible)
    reservation = Budget(PILOT_SETTINGS).reserve(request)
    source = PilotInput(capture, view, fingerprint(request), reservation)
    return incident, source, records


def _export_sha(root, incident_id):
    return sha256(runner._read(root / "exports" / (incident_id + ".json"), 256*1024)).hexdigest()


def _freeze_entry(root, incident_id, scenario, view):
    incident, source, records = _input(root, incident_id, view)
    raw = runner._read(root / "private" / incident_id / "truth.json", 4096)
    truth = Truth.model_validate_json(raw, strict=True)
    if truth.incident_id != incident.incident_id or truth.scenario != scenario:
        raise ValueError("Mismatched capture order")
    status = records[4].facts[0].status
    slow = [row.facts[0].duration_ms > SLOW_MS for row in records[5:]]
    if (status != (500 if scenario == "http_500" else 200) or any(v != (scenario == "latency") for v in slow)
            or records[0].facts[0].status != 200
            or (records[3].facts[0].value > SLOW_MS) != (scenario == "latency")):
        raise ValueError("Workload does not support the planned symptom")
    symptom = {"healthy": "healthy", "http_500": "http_error", "latency": "latency"}[scenario]
    if view != "complete":
        symptom = "inconclusive"
    expected = scoring.Expected(case_id=uuid4().hex, incident_id=incident_id, input_sha256=source.capture.sha256,
                                symptom=symptom, http_status=500 if symptom == "http_error" else None)
    data = expected.model_dump_json().encode()
    runner._write_once(root / "judgments" / (expected.case_id + ".json"), data)
    case = scoring.Case(case_id=expected.case_id, incident_id=incident_id, input_kind="mcp",
                        input_sha256=source.capture.sha256, truth_sha256=sha256(data).hexdigest())
    return Entry(case=case, view=view, request_sha256=source.request_sha256, reservation=source.reservation,
                 export_sha256=_export_sha(root, incident_id), truth_source_sha256=sha256(raw).hexdigest())


def freeze(root: Path, ids: list[str]):
    """Evaluator-only preparation. This function never constructs a provider."""
    runner._directory(root)
    if (len(ids) != COUNT or len(set(ids)) != COUNT or
            any(not isinstance(i, str) or len(i) != 32 or not all(c in "0123456789abcdef" for c in i) for i in ids) or
            set(ids) != {p.stem for p in (root / "exports").glob("*.json")}):
        raise ValueError("Expected exactly the fresh capture set")
    for name in ("judgments", "markers", "receipts", "reports"):
        (root / name).mkdir(mode=0o700)
    entries = tuple(_freeze_entry(root, i, *spec) for i, spec in zip(ids, SCHEDULE, strict=True))
    revision, digest = runner._revision()
    plan = Manifest(run_id=uuid4().hex, revision=revision, implementation_sha256=digest,
                    configuration=CONFIG, entries=entries, token_limit=sum(e.reservation for e in entries))
    raw = plan.model_dump_json().encode()
    runner._write_once(root / "pilot.json", raw)
    return sha256(raw).hexdigest(), plan


def _checked_input(root, entry):
    incident, source, _ = _input(root, entry.case.incident_id, entry.view)
    if (source.capture.sha256 != entry.case.input_sha256 or source.request_sha256 != entry.request_sha256
            or source.reservation != entry.reservation or _export_sha(root, incident.incident_id) != entry.export_sha256):
        raise ValueError("Frozen input changed")
    return incident, source


def _grade(root, entry, result):
    # No truth is opened during live preflight or before execution has ended.
    try:
        expected = runner._judgment(root, entry.case, "pilot")
        raw = runner._read(root / "private" / entry.case.incident_id / "truth.json", 4096)
        if sha256(raw).hexdigest() != entry.truth_source_sha256:
            raise ValueError("Changed source truth")
    except Exception:
        return scoring.Result(case=entry.case, eligibility="invalid_truth", execution=result, score=None,
                              error="invalid_truth")
    grade = scoring.score(expected, result.diagnosis, result.rejection)
    return scoring.Result(case=entry.case, eligibility="eligible", execution=result, score=grade)


class Receipt(Record):
    manifest_sha256: Digest
    reservation: int = Field(gt=4096, le=16096)
    wire_sends: int = Field(ge=0, le=1)
    wire_bytes: int = Field(ge=0, le=12*1024)
    result: scoring.Result

    @model_validator(mode="after")
    def validate_counts(self):
        execution = self.result.execution
        if not execution or self.wire_sends > execution.measurements.provider_attempts or (
                bool(self.wire_sends) != bool(self.wire_bytes)):
            raise ValueError("Inconsistent receipt")
        if execution.measurements.provider_attempts and (
                execution.measurements.estimated_input + 4096 != self.reservation):
            raise ValueError("Inconsistent charge")
        return self


def _stop(receipt):
    result = receipt.result
    execution = result.execution
    if result.error or execution.measurements.timed_out or receipt.wire_sends != 1:
        return True
    if execution.failure and execution.failure.category in ("budget", "authorization", "disclosure", "collection"):
        return True
    return bool(execution.failure and execution.failure.category == "provider" and
                execution.diagnostic.category in ("authentication", "permission", "rate_limit", "quota_exhausted",
                                                  "invalid_request", "unsupported", "unknown"))


async def execute(root: Path, authorized_sha256: str, *, free_plan: bool):
    if free_plan is not True:
        raise ValueError("Free-plan confirmation required")
    raw = runner._read(root / "pilot.json", 65536)
    if sha256(raw).hexdigest() != authorized_sha256:
        raise ValueError("Unapproved manifest")
    plan = Manifest.model_validate_json(raw, strict=True)
    if runner._revision() != (plan.revision, plan.implementation_sha256):
        raise ValueError("Implementation changed")
    for name in ("markers", "receipts", "reports", "judgments"):
        runner._directory(root / name)
    # A directory lock prevents concurrent processes from skipping the pacing interval.
    fd = os.open(root, os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return await _execute(root, plan, authorized_sha256)
    finally:
        os.close(fd)


async def _execute(root, plan, digest):
    if (root / "reports" / (plan.run_id + ".json")).exists():
        raise FileExistsError("Pilot already published")
    inputs = [_checked_input(root, entry) for entry in plan.entries]
    results = []
    reserved = 0
    # Verify the entire existing prefix before any new send. A marker without a
    # receipt is an uncertain delivery and must never be retried automatically.
    for index, entry in enumerate(plan.entries):
        case = entry.case
        marker = root / "markers" / (case.incident_id + ".json")
        output = root / "receipts" / (case.incident_id + ".json")
        identity = {"manifest_sha256": digest, "case_id": case.case_id, "reservation": entry.reservation}
        if marker.exists() or output.exists():
            if len(results) != index:
                raise ValueError("Noncontiguous execution history")
            if runner._read(marker, 1024) != json.dumps(identity).encode():
                raise ValueError("Uncertain prior execution")
            receipt = Receipt.model_validate_json(runner._read(output, 65536), strict=True)
            if (receipt.manifest_sha256 != digest or receipt.result.case != case
                    or receipt.reservation != entry.reservation
                    or receipt.result.execution.request_sha256 != entry.request_sha256
                    or receipt.result.eligibility != "eligible"):
                raise ValueError("Mismatched prior execution")
            runner._verify(receipt.result.execution, *inputs[index])
            if _grade(root, entry, receipt.result.execution) != receipt.result:
                raise ValueError("Changed prior score")
            results.append(receipt.result)
            reserved += entry.reservation
    for index in range(len(results), COUNT):
        entry = plan.entries[index]
        case = entry.case
        reserved += entry.reservation
        if reserved > plan.token_limit or index >= plan.request_limit:
            raise ValueError("Pilot budget exhausted")
        if index:
            await asyncio.sleep(plan.interval_seconds)
        provider = GroqProvider(PILOT_SETTINGS, baseline=True)
        identity = {"manifest_sha256": digest, "case_id": case.case_id, "reservation": entry.reservation}
        runner._write_once(root / "markers" / (case.incident_id + ".json"), json.dumps(identity).encode())
        incident, source = inputs[index]
        result = await investigate(incident, source, provider)
        result = runner._verify(result, incident, source)
        receipt = Receipt(manifest_sha256=digest, reservation=entry.reservation, wire_sends=provider.wire_sends,
                          wire_bytes=provider.wire_bytes, result=_grade(root, entry, result))
        runner._write_once(root / "receipts" / (case.incident_id + ".json"), receipt.model_dump_json().encode())
        if _stop(receipt):
            raise ValueError("Pilot paused after recorded failure")
        results.append(receipt.result)
    rows = tuple(results)
    report = runner.Report(plan=plan.plan(), revision=plan.revision, implementation_sha256=plan.implementation_sha256,
                           configuration=CONFIG, provider="groq", model=PILOT_SETTINGS.model,
                           results=rows, summary=scoring.summarize(rows))
    runner._publish(root / "reports", report)
    return report


def main():
    parser = argparse.ArgumentParser(description="Run an explicitly authorized frozen B5 pilot")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--live", action="store_true", required=True)
    parser.add_argument("--confirm-free-plan", action="store_true", required=True)
    parser.add_argument("--authorize-manifest", required=True)
    args = parser.parse_args()
    try:
        report = asyncio.run(execute(args.root, args.authorize_manifest, free_plan=args.confirm_free_plan))
        print(runner.render(report))
    except Exception:
        print("Pilot stopped. Check private markers and receipts before any authorized resume.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
