"""Sequential offline evaluator. Only the trusted host can open case and judgment files."""

import argparse
import asyncio
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import tempfile
from typing import Literal

from pydantic import Field, model_validator

from agent.baseline.collection import MAX_CALLS, MAX_REPLY, CaptureInput, Ledger, PilotInput, from_capture, from_pilot
from agent.baseline.contracts import Digest, Incident, Limits, Record
from agent.baseline.investigator import DEADLINE, SETTINGS, Investigation, investigate
from agent.baseline.validation import validate_diagnosis
from agent.baseline.worker import prepare
from agent.config import Settings
from agent.contracts import _unique
from agent.offline import MockProvider, ReplayProvider, fingerprint
from evaluation.capture.contracts import Handoff, Manifest
from .scoring import VERSION, Case, Expected, Plan, Result, Summary, score, summarize

ROOT = Path(__file__).resolve().parents[2]


class Configuration(Record):
    settings: Settings
    deadline_seconds: float = Field(gt=0, le=30)
    max_evidence_calls: int = Field(ge=1, le=16)
    limits: Limits


class Report(Record):
    version: Literal["shira-baseline-v1"] = VERSION
    plan: Plan
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    implementation_sha256: Digest
    configuration: Configuration
    provider: Literal["mock", "replay", "groq"]
    model: Literal["synthetic-v1", "openai/gpt-oss-120b"]
    results: tuple[Result, ...] = Field(max_length=64)
    summary: Summary

    @model_validator(mode="after")
    def check_integrity(self):
        if (self.provider == "groq") != (self.model == "openai/gpt-oss-120b") or (
                (self.plan.kind == "pilot") != (self.provider == "groq")):
            raise ValueError("Inconsistent provider")
        if tuple(r.case for r in self.results) != self.plan.cases or summarize(self.results) != self.summary:
            raise ValueError("Unmatched case order or totals")
        return self


def _directory(path: Path):
    if (not path.is_absolute() or path.resolve() != path or path.is_relative_to(ROOT)
            or not (path.is_relative_to(Path.home()) or path.is_relative_to("/tmp"))
            or not path.is_dir() or path.stat().st_uid != os.getuid() or path.stat().st_mode & 0o077):
        raise ValueError("Unsafe evaluator directory")


def _read(path: Path, limit: int):
    if not path.parent.exists():
        raise FileNotFoundError
    _directory(path.parent)
    if not path.exists() and not path.is_symlink():
        raise FileNotFoundError
    if path.is_symlink() or not path.is_file() or path.stat().st_uid != os.getuid() or path.stat().st_mode & 0o077:
        raise ValueError("Unsafe evaluator file")
    with path.open("rb") as stream:
        data = stream.read(limit+1)
    if not data or len(data) > limit:
        raise ValueError("Invalid artifact size")
    json.loads(data, object_pairs_hook=_unique)
    return data


async def _missing(source, operation, args):
    # Synthetic transport used only to exercise absence, without a capture or external service.
    if source == "health":
        return json.dumps({"service": args["service"], "healthy": False, "error": "unavailable"}).encode()
    return b'{"success":false}'


def _input(root: Path, case: Case):
    if case.input_kind == "synthetic_missing":
        raw = _read(root / "inputs" / (case.incident_id + ".json"), 4096)
        incident = Incident.model_validate_json(raw, strict=True)
        source = _missing
    else:
        folder = root / "private" / case.incident_id
        manifest = Manifest.model_validate_json(_read(folder / "manifest.json", 16384), strict=True)
        if manifest.incident_id != case.incident_id:
            raise ValueError("Wrong manifest")
        if manifest.state != "complete":
            return None
        if manifest.export_sha256 != case.input_sha256:
            raise ValueError("Wrong manifest digest")
        raw = _read(root / "exports" / (case.incident_id + ".json"), MAX_REPLY)
        incident = Handoff.model_validate_json(raw, strict=True).incident
        source = CaptureInput(raw, case.input_sha256)
    if sha256(raw).hexdigest() != case.input_sha256 or incident.incident_id != case.incident_id:
        raise ValueError("Input identity mismatch")
    return incident, source


def _judgment(root: Path, case: Case, kind: str):
    raw = _read(root / "judgments" / (case.case_id + ".json"), 4096)
    if sha256(raw).hexdigest() != case.truth_sha256:
        raise ValueError("Judgment digest mismatch")
    truth = Expected.model_validate_json(raw, strict=True)
    if ((truth.case_id, truth.incident_id, truth.input_sha256) != (case.case_id, case.incident_id, case.input_sha256)
            or (kind in ("capture", "pilot") and truth.causal_basis != "none")
            or (kind == "synthetic" and truth.causal_basis == "independent")):
        raise ValueError("Ineligible judgment")
    return truth


def _verify(result, incident, source):
    # Recheck the exact accepted bundle independently of the worker. No additional retrieval.
    result = Investigation.parse(result)
    if result.incident_id != incident.incident_id:
        raise ValueError("Mismatched execution")
    if result.diagnosis:
        if type(source) in (CaptureInput, PilotInput):
            ledger = Ledger()
            records = (from_pilot if type(source) is PilotInput else from_capture)(incident, source, ledger)
            if ledger.citations != result.citations:
                raise ValueError("Mismatched citation map")
        else:
            # Every synthetic absence response is a known, uncitable unavailable record.
            if result.diagnosis.outcome != "inconclusive" or result.citations:
                raise ValueError("Unsupported missing-evidence claim")
            return result
        if fingerprint(prepare(incident, records)) != result.request_sha256:
            raise ValueError("Mismatched disclosure")
        validate_diagnosis(incident, records, result.diagnosis)
    return result


async def _case(root: Path, case: Case, kind: str, provider):
    try:
        approved = _input(root, case)
        if approved is None:
            return Result(case=case, eligibility="quarantined", execution=None, score=None)
        incident, source = approved
    except FileNotFoundError:
        return Result(case=case, eligibility="missing", execution=None, score=None)
    except Exception:
        return Result(case=case, eligibility="invalid_capture", execution=None, score=None)

    execution = error = None
    try:
        async with asyncio.timeout(DEADLINE):
            result = await investigate(incident, source, provider)
    except TimeoutError:
        error = "timeout"
    except Exception:
        error = "execution_failed"
    else:
        try:
            execution = _verify(result, incident, source)
        except Exception:
            error = "invalid_result"

    # This is the first read of the evaluator judgment, after the investigation has terminated.
    try:
        expected = _judgment(root, case, kind)
    except Exception:
        return Result(case=case, eligibility="invalid_truth", execution=execution, score=None, error="invalid_truth")
    grade = score(expected, execution.diagnosis if execution else None, execution.rejection if execution else None)
    return Result(case=case, eligibility="eligible", execution=execution, score=grade, error=error)


def _revision():
    # Include dirty implementation bytes as well as the checked-out commit.
    commit = subprocess.check_output(["git", "rev-parse", "--verify", "HEAD"], cwd=ROOT, timeout=3).decode().strip()
    files = [ROOT / "agent" / name for name in ("config.py", "contracts.py", "llm.py", "budget.py", "groq.py",
                                                 "offline.py", "telemetry.py")]
    files.extend([ROOT / "rag/policy.py", ROOT / "evaluation/capture/contracts.py",
                  ROOT / "evaluation/capture/sources.py"])
    for directory in ("agent/baseline", "evaluation/baseline"):
        files.extend((ROOT / directory).glob("*.py"))
    digest = sha256()
    for path in sorted(files):
        digest.update(str(path.relative_to(ROOT)).encode() + b"\0" + sha256(path.read_bytes()).digest())
    return commit, digest.hexdigest()


def _write_once(destination: Path, data: bytes):
    directory = destination.parent
    _directory(directory)
    if len(data) > 1024*1024:
        raise ValueError("Oversized report")
    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as file:
        pending = Path(file.name)
        try:
            file.write(data)
            file.flush()
            os.fsync(file.fileno())
            os.link(pending, destination)
        finally:
            pending.unlink()
    fd = os.open(directory, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _publish(directory: Path, report: Report):
    _write_once(directory / (report.plan.run_id + ".json"), report.model_dump_json().encode())


async def evaluate(root: Path, plan: Plan, provider: MockProvider | ReplayProvider) -> Report:
    """Only offline providers are available in B4. No investigator receives a path or truth."""
    plan = Plan.parse(plan)
    if plan.kind == "pilot" or type(provider) not in (MockProvider, ReplayProvider):
        raise ValueError("Offline provider required")
    _directory(root)
    reports = root / "reports"
    _directory(reports)
    if (reports / (plan.run_id + ".json")).exists():
        raise FileExistsError("Run ID already published")
    revision, digest = _revision()
    results = []
    for case in plan.cases:
        results.append(await _case(root, case, plan.kind, provider))
    rows = tuple(results)
    config = Configuration(settings=SETTINGS, deadline_seconds=DEADLINE, max_evidence_calls=MAX_CALLS,
                           limits=Limits())
    report = Report(plan=plan, revision=revision, implementation_sha256=digest,
                    configuration=config,
                    provider=provider.name, model=provider.model, results=rows, summary=summarize(rows))
    _publish(reports, report)
    return report


def render(report: Report):
    s = report.summary
    purpose = "live pilot" if report.provider == "groq" else "engineering only"
    lines = [f"{report.plan.kind} | {report.version} | {report.provider} | {purpose}",
             f"planned {s.planned} | attempted {s.attempted} | completed {s.completed} | failures {s.operational_failures}",
             f"eligible {s.eligible} | ineligible {s.ineligible} | timeouts {s.timeouts}"]
    for name in ("completion", "failure_rate", "symptom", "health_class", "causal", "synthetic_causal",
                 "abstention", "unsupported_cause", "citations", "evidence_support"):
        lines.append(f"{name} {getattr(s, name).display()}")
    for name in ("elapsed", "collection", "provider"):
        timing = getattr(s, name)
        lines.append(f"{name} mean {timing.mean_ms:.2f} ms median {timing.median_ms:.2f} ms n={timing.samples}"
                     if timing.samples else f"{name} unavailable")
    if s.evidence_attempts is None:
        lines.append("evidence calls unavailable | provider attempts unavailable")
    else:
        lines.append(f"evidence calls {s.evidence_successes}/{s.evidence_attempts} observed | provider attempts {s.provider_attempts}")
    for name in ("estimated_input", "reported_input", "reported_output", "reported_total", "estimated_cost_usd", "detection_ms"):
        value = getattr(s, name)
        lines.append(f"{name} {value if value is not None else 'unavailable'}")
    for row in report.results:
        if row.eligibility != "eligible" or row.error or row.execution.failure:
            reason = row.error or (row.eligibility if row.eligibility != "eligible" else
                                   row.execution.rejection or ("timeout" if row.execution.measurements.timed_out
                                                               else row.execution.failure.category))
            lines.append(f"{row.case.case_id} {reason}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Offline engineering evaluation")
    parser.add_argument("--demo", action="store_true", required=True)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    from .fixtures import engineering
    with tempfile.TemporaryDirectory(dir="/tmp") as path:
        root = Path(path)
        plan, provider = engineering(root)
        report = asyncio.run(evaluate(root, plan, provider))
        print(report.model_dump_json() if args.json else render(report))


if __name__ == "__main__":
    main()
