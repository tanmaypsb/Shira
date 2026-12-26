"""One-call baseline. The trusted host mediates all external I/O for the isolated worker."""

import argparse
import asyncio
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import monotonic
from typing import Literal

from pydantic import Field, model_validator

from ..budget import estimate
from ..config import Settings
from ..contracts import Error, LLMError, Provider, ProviderDiagnostic, Reply, Usage, _unique
from ..groq import GroqProvider
from ..llm import LLM
from ..offline import MockProvider, fingerprint
from .authorization import authorize
from .collection import (CaptureInput, Collector, Ledger, MCPInput, PilotInput, Transport,
                         from_capture, from_mcp, from_pilot)
from .contracts import (BoundaryError, Diagnosis, Digest, Evidence, EvidenceId, Incident, IncidentId,
                        Limits, OperationalFailure, Record)
from .validation import _supports_observation
from .worker import prepare

SETTINGS = Settings(max_attempts=1, max_retries=0, max_completion_tokens=1024, max_tokens=13_024)
DEADLINE = 30.0
_ROOT = Path(__file__).resolve().parents[2]
_FILES = (
    "agent/__init__.py", "agent/contracts.py", "agent/config.py", "agent/budget.py", "agent/offline.py",
    "agent/baseline/__init__.py", "agent/baseline/contracts.py", "agent/baseline/authorization.py",
    "agent/baseline/disclosure.py", "agent/baseline/validation.py", "agent/baseline/worker.py",
    "rag/__init__.py", "rag/policy.py",
)
Rejection = Literal["invalid_citation", "unsupported_cause", "unsupported_observation", "invalid_diagnosis"]


class Pin(Record):
    incident_id: IncidentId
    evidence_sha256: Digest
    request_sha256: Digest


# One approved experiment, bound to the completed Smoke 4 handoff.
EXPERIMENT_VERSION = "smoke4-4096-v1"
EXPERIMENT_WIRE_SHA256 = "647e224f34db0b77efbd8708b44ebea00641b8ac4fa83d9df71ba26e43bf9360"
EXPERIMENT_PIN = Pin(
    incident_id="e78db9f28b0f46128d2226a73a89e5c9",
    evidence_sha256="e9932c95881201afa25c8fe944bfa7ea6cabe693d2dcb58f96ad5d0cbd59f7f1",
    request_sha256="9efae5fa28b03e625efbd3ec99462d9470f77ca433db9ffe73fd1182267bcabe",
)
EXPERIMENT_SETTINGS = Settings.model_validate({
    **SETTINGS.model_dump(), "max_completion_tokens": 4096, "max_tokens": 13_049,
})
PILOT_VERSION = "baseline-pilot-v1"
PILOT_SETTINGS = Settings.model_validate({
    **EXPERIMENT_SETTINGS.model_dump(), "max_tokens": Limits().max_input_estimate + 4096,
})


class ObservationDiagnostic(Record):
    category: Literal["unsupported_observation"] = "unsupported_observation"
    observable: Literal["http_error", "latency", "health_failure"]
    http_status: int | None = Field(ge=400, le=599)
    unsupported_refs: tuple[EvidenceId, ...] = Field(min_length=1, max_length=8)

    @model_validator(mode="after")
    def check_fields(self):
        if (self.observable == "http_error") != (self.http_status is not None):
            raise ValueError("Inconsistent symptom")
        if len(set(self.unsupported_refs)) != len(self.unsupported_refs):
            raise ValueError("Repeated citation")
        return self


class DiagnosticUnavailable(Record):
    category: Literal["diagnostic_unavailable"] = "diagnostic_unavailable"


def _observation_diagnostic(incident: Incident, records: tuple[Evidence, ...], diagnosis: Diagnosis):
    """Project only unsupported, observed IDs from the exact disclosed tuple after rejection."""
    claim = Diagnosis.parse(diagnosis)
    by_id = {r.evidence_id: r for r in authorize(incident, records) if r.status == "observed"}
    if claim.outcome != "diagnosed" or claim.service != incident.service:
        raise BoundaryError("Invalid diagnostic scope")
    if any(ref not in by_id for ref in claim.observation_refs + claim.cause_refs):
        raise BoundaryError("Invalid diagnostic reference")
    unsupported = tuple(by_id[ref].evidence_id for ref in claim.observation_refs
                        if not _supports_observation(incident, claim, by_id[ref]))
    return ObservationDiagnostic(observable=claim.observable, http_status=claim.http_status,
                                 unsupported_refs=unsupported)


class Measurements(Record):
    elapsed_ms: float = Field(ge=0)
    collection_ms: float | None = Field(ge=0)
    provider_ms: float | None = Field(ge=0)
    attempted_calls: int = Field(ge=0, le=16)
    successful_calls: int = Field(ge=0, le=16)
    outcomes: tuple[Literal["observed", "empty", "unavailable", "rejected", "failed"], ...]
    provider_attempts: int = Field(ge=0, le=1)
    estimated_input: int | None = Field(ge=0, le=12_000)
    usage: Usage | None
    timed_out: bool

    @model_validator(mode="after")
    def check_counts(self):
        if self.attempted_calls != len(self.outcomes) or self.successful_calls != self.outcomes.count("observed"):
            raise ValueError("Inconsistent call accounting")
        if self.provider_attempts and (self.estimated_input is None or self.provider_ms is None):
            raise ValueError("Missing provider accounting")
        return self


class Investigation(Record):
    incident_id: IncidentId | None
    diagnosis: Diagnosis | None
    failure: OperationalFailure | None
    rejection: Rejection | None
    diagnostic: ObservationDiagnostic | DiagnosticUnavailable | ProviderDiagnostic | None = None
    request_sha256: Digest | None
    measurements: Measurements
    citations: dict[EvidenceId, tuple[EvidenceId, ...]]

    @model_validator(mode="after")
    def check_outcome(self):
        if (self.failure is None) == (self.diagnosis is None):
            raise ValueError("Missing or conflicting result")
        if self.diagnosis and (not self.incident_id or not self.request_sha256 or self.measurements.timed_out
                               or self.measurements.provider_attempts != 1):
            raise ValueError("Invalid diagnosis result")
        if self.rejection and (not self.failure or self.failure.category != "validation"):
            raise ValueError("Invalid rejection")
        if isinstance(self.diagnostic, ProviderDiagnostic):
            if not self.failure or self.failure.category != "provider":
                raise ValueError("Diagnostic outside provider failure")
        elif self.diagnostic is not None and self.rejection != "unsupported_observation":
            raise ValueError("Diagnostic outside observation rejection")
        return self


def _command():
    """Bind a runtime and individual modules, never the checkout, evaluator tree or credentials."""
    if os.getuid() == 0 or sys.prefix == sys.base_prefix:
        raise BoundaryError("Untrusted execution environment")
    version = f"python{sys.version_info.major}.{sys.version_info.minor}"
    stdlib = Path(sys.base_prefix) / "lib" / version
    packages = Path(sys.prefix) / "lib" / version / "site-packages"
    args = ["/usr/bin/bwrap", "--unshare-all", "--new-session", "--die-with-parent", "--clearenv",
            "--cap-drop", "ALL", "--ro-bind", "/usr/lib", "/usr/lib", "--symlink", "usr/lib", "/lib",
            "--symlink", "usr/lib", "/lib64", "--dev", "/dev", "--proc", "/proc",
            "--ro-bind", str(Path(sys.executable).resolve()), "/python/bin/python",
            "--ro-bind", str(stdlib), "/python/lib/" + version]
    for name in ("pydantic", "pydantic_core", "typing_extensions.py", "typing_inspection", "annotated_types"):
        path = packages / name
        if path.resolve() != path:
            raise BoundaryError("Untrusted runtime path")
        args.extend(["--ro-bind", str(path), "/packages/" + name])
    for name in _FILES:
        path = _ROOT / name
        if path.resolve() != path:
            raise BoundaryError("Untrusted module path")
        args.extend(["--ro-bind", str(path), "/app/" + name])
    return args + ["--chdir", "/app", "/python/bin/python", "-IBS", "-c",
                   "import sys,runpy;sys.path[:0]=['/app','/packages'];"
                   "runpy.run_module('agent.baseline.worker',run_name='__main__')"]


async def _send(process, item):
    data = json.dumps(item, allow_nan=False, separators=(",", ":")).encode()
    if len(data) > 65535:
        raise BoundaryError("Oversized exchange")
    process.stdin.write(data + b"\n")
    await process.stdin.drain()


@asynccontextmanager
async def _worker(incident, records, expected):
    process = await asyncio.create_subprocess_exec(
        *_command(), env={}, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL, limit=128,
    )
    try:
        await _send(process, {"incident": incident.model_dump_json(),
                              "records": [record.model_dump_json() for record in records]})
        if await process.stdout.readline() != expected.encode() + b"\n":
            raise BoundaryError("Worker isolation or projection failed")
        yield process
    finally:
        process.stdin.close()
        if process.returncode is None:
            try:
                process.kill()
            except ProcessLookupError:
                pass
        await process.wait()


async def _validate(process, diagnosis):
    await _send(process, diagnosis.model_dump(mode="json"))
    process.stdin.close()
    outcome = await process.stdout.readline()
    if await process.stdout.read(1) or await process.wait():
        raise BoundaryError("Invalid worker response")
    if outcome == b"validated\n":
        return None
    if outcome not in (b"invalid_citation\n", b"unsupported_cause\n", b"unsupported_observation\n",
                       b"invalid_diagnosis\n"):
        raise BoundaryError("Invalid worker response")
    return outcome.decode().strip()


async def investigate(incident: Incident, source: CaptureInput | MCPInput | PilotInput | Transport, provider: Provider,
                      *, experiment: str | None = None) -> Investigation:
    """Trusted host entry point. A failure cannot return a diagnosis or raw provider text."""
    started = monotonic()
    ledger = Ledger()
    session = None
    incident_id = request_hash = diagnosis = rejection = diagnostic = None
    collection_ms = provider_ms = estimated = None
    timed_out = False
    stage = "authorization"
    failure = None
    settings = SETTINGS
    try:
        async with asyncio.timeout(DEADLINE):
            incident = Incident.parse(incident)
            incident_id = incident.incident_id
            if type(source) is PilotInput:
                if experiment is not None or incident_id == EXPERIMENT_PIN.incident_id:
                    raise BoundaryError("Unapproved pilot case")
                settings = PILOT_SETTINGS
            elif experiment is not None:
                if (experiment != EXPERIMENT_VERSION or type(source) is not MCPInput
                        or incident_id != EXPERIMENT_PIN.incident_id or source.sha256 != EXPERIMENT_PIN.evidence_sha256):
                    raise BoundaryError("Unapproved experiment")
                settings = EXPERIMENT_SETTINGS
            if isinstance(provider, GroqProvider):
                expected_wire = EXPERIMENT_WIRE_SHA256 if experiment else None
                if not provider.baseline or provider.settings != settings or provider.wire_sha256 != expected_wire:
                    raise BoundaryError("Unbounded provider")
            session = LLM(provider, settings)
            stage = "collection"
            collect_start = monotonic()
            try:
                if type(source) is CaptureInput:
                    records = from_capture(incident, source, ledger)
                elif type(source) is MCPInput:
                    records = from_mcp(incident, source, ledger)
                elif type(source) is PilotInput:
                    records = from_pilot(incident, source, ledger)
                else:
                    records = await Collector(incident, source, ledger).collect()
            finally:
                collection_ms = (monotonic() - collect_start) * 1000
            stage = "disclosure"
            request = prepare(incident, records)
            estimated = estimate(request)
            request_hash = fingerprint(request)
            if type(source) is PilotInput and (request_hash != source.request_sha256
                    or estimated + settings.max_completion_tokens != source.reservation):
                raise BoundaryError("Changed pilot request")
            if experiment is not None and request_hash != EXPERIMENT_PIN.request_sha256:
                raise BoundaryError("Changed experimental request")
            stage = "authorization"
            async with _worker(incident, records, request_hash) as process:
                stage = "provider"
                provider_start = monotonic()
                try:
                    response = await session.complete(request)
                finally:
                    provider_ms = (monotonic() - provider_start) * 1000
                stage = "validation"
                if response.attempts != 1 or type(response.content) is not Diagnosis:
                    raise BoundaryError("Invalid structured response")
                rejection = await _validate(process, response.content)
                if rejection:
                    if rejection == "unsupported_observation":
                        try:
                            diagnostic = _observation_diagnostic(incident, records, response.content)
                        except Exception:
                            diagnostic = DiagnosticUnavailable()
                    raise BoundaryError("Diagnosis rejected")
                diagnosis = response.content
    except TimeoutError:
        timed_out = True
        failure = stage
    except LLMError as exc:
        timed_out = exc.category == Error.TIMEOUT
        failure = {Error.BUDGET: "budget", Error.VALIDATION: "validation"}.get(exc.category, stage)
        if failure == "provider":
            diagnostic = exc.diagnostic or ProviderDiagnostic.from_error(exc, "unknown")
    except Exception:
        failure = stage
    elapsed = (monotonic() - started) * 1000
    if elapsed > DEADLINE * 1000:
        timed_out, failure, rejection = True, stage, None
    if failure:
        diagnosis = None
    attempts = session.budget.totals.attempts if session else 0
    usage = session.last_usage if session else None
    if usage and ((usage.prompt or 0) > 12000 or (usage.completion or 0) > settings.max_completion_tokens
                  or (usage.total or 0) > settings.max_tokens):
        failure, diagnosis, rejection = "budget", None, None
    if failure == "provider":
        diagnostic = diagnostic or ProviderDiagnostic(category="unknown", stage="unknown")
    elif rejection != "unsupported_observation":
        diagnostic = None
    measurements = Measurements(
        elapsed_ms=elapsed, collection_ms=collection_ms, provider_ms=provider_ms,
        attempted_calls=ledger.attempted, successful_calls=ledger.successful, outcomes=tuple(ledger.outcomes),
        provider_attempts=attempts, estimated_input=estimated, usage=usage,
        timed_out=timed_out,
    )
    return Investigation(incident_id=incident_id, diagnosis=diagnosis,
                         failure=OperationalFailure(category=failure) if failure else None,
                         rejection=rejection, diagnostic=diagnostic,
                         request_sha256=request_hash, measurements=measurements,
                         citations=ledger.citations)


def _demo():
    start = datetime(2026, 1, 1, tzinfo=UTC)
    incident = Incident(incident_id="00000000000040008000000000000001", service="gateway", method="GET",
                        route="/orders", alert="review", start=start, end=start + timedelta(seconds=30))
    rows = []
    def add(backend, service, offset, duration, statuses, durations, ref):
        rows.append(dict(backend=backend, service=service, start=start + timedelta(seconds=offset),
                         end=start + timedelta(seconds=offset + duration), evidence_id=f"ev_{len(rows)+1:016x}",
                         provenance=sha256(str(ref).encode()).hexdigest(), statuses=statuses,
                         durations_ms=durations, count=10 if backend in ("direct_metrics", "docker_access_log") else 1))

    for service in ("gateway", "orders"):
        add("direct_health", service, 0, 1, [200], [], len(rows))
        add("direct_metrics", service, 1, 20, [], [20.0], len(rows))
        add("docker_access_log", service, 0, 30, [500]*10, [], len(rows))
    for index in range(10):
        for service in ("gateway", "orders"):
            add("tempo_lookup", service, index+2, 1, [500], [20.0], index+10)
    data = json.dumps(dict(incident=incident.model_dump(mode="json"), observations=rows), default=str).encode()
    diagnosis = Diagnosis(outcome="diagnosed", service="gateway", observable="http_error", http_status=500,
                          causal_status="inconclusive", root_cause=None, observation_refs=("ev_0000000000000003",),
                          cause_refs=(), missing=("corroboration",), uncertainty="unverified_cause")
    return incident, CaptureInput(data, sha256(data).hexdigest()), Reply(finish="stop", text=diagnosis.model_dump_json())


def main():
    parser = argparse.ArgumentParser(description="Offline investigator with a synthetic provider")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--demo", action="store_true")
    group.add_argument("--offline", action="store_true", help="Read pinned input and mock reply from stdin")
    args = parser.parse_args()
    try:
        if args.demo:
            incident, capture, reply = _demo()
        else:
            raw = sys.stdin.buffer.read(320 * 1024 + 1)
            if len(raw) > 320 * 1024:
                raise BoundaryError("Oversized input")
            data = json.loads(raw, object_pairs_hook=_unique)
            if set(data) != {"incident", "capture_json", "sha256", "reply"}:
                raise BoundaryError("Invalid input")
            incident = Incident.model_validate_json(json.dumps(data["incident"]), strict=True)
            capture = CaptureInput(data["capture_json"].encode(), data["sha256"])
            reply = Reply(finish="stop", text=json.dumps(data["reply"], allow_nan=False))
        result = asyncio.run(investigate(incident, capture, MockProvider(reply)))
        print(json.dumps({"mode": "offline_mock", "result": result.model_dump(mode="json")}, allow_nan=False))
        return int(result.failure is not None)
    except Exception:
        print('{"mode":"offline_mock","failure":"invalid_input"}')
        return 1


if __name__ == "__main__":
    sys.exit(main())
