"""One explicitly authorized compatibility probe on a pinned, completed MCP handoff."""

import argparse
import asyncio
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys

from agent.baseline.collection import Ledger, MCPInput, from_mcp
from agent.baseline.contracts import Diagnosis
from agent.baseline import investigator
from agent.baseline.investigator import EXPERIMENT_SETTINGS, EXPERIMENT_VERSION, SETTINGS, Pin, investigate
from agent.budget import Budget
from agent.baseline.worker import PROMPT_SHA256, PROMPT_VERSION, prepare
from agent.contracts import ProviderDiagnostic, Reply
from agent.groq import GroqProvider
from agent.offline import MockProvider, fingerprint
from evaluation.capture.contracts import Handoff, Manifest
from .runner import _directory, _read


def experiment_record(pin, request):
    """Bind the original content fingerprint to the versioned execution configuration."""
    if pin != investigator.EXPERIMENT_PIN or fingerprint(request) != pin.request_sha256:
        raise ValueError("Changed experiment")
    record = {"version": EXPERIMENT_VERSION, "prompt_sha256": PROMPT_SHA256,
              "pin": pin.model_dump(), "settings": EXPERIMENT_SETTINGS.model_dump(),
              "wire_sha256": investigator.EXPERIMENT_WIRE_SHA256}
    digest = sha256(json.dumps(record, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return {**record, "experiment_sha256": digest, "reservation": Budget(EXPERIMENT_SETTINGS).reserve(request)}


def read_handoff(root: Path, incident_id: str):
    """The evaluator checks custody. No judgment, scenario or raw source enters the investigator."""
    _directory(root)
    if not re.fullmatch(r"[0-9a-f]{32}", incident_id):
        raise ValueError("Invalid incident")
    folder = root / "private" / incident_id
    manifest = Manifest.model_validate_json(_read(folder / "manifest.json", 16384), strict=True)
    if manifest.state != "complete" or manifest.incident_id != incident_id or not manifest.cleaned or not manifest.recovered:
        raise ValueError("Ineligible case")
    export = _read(root / "exports" / (incident_id + ".json"), 256*1024)
    if sha256(export).hexdigest() != manifest.export_sha256:
        raise ValueError("Invalid capture")
    incident = Handoff.model_validate_json(export, strict=True).incident
    if incident.incident_id != incident_id:
        raise ValueError("Invalid incident")
    journal = json.loads(_read(folder / "journal.json", 1024*1024))
    entry, = [e for e in journal if e.get("action") == "mcp_evidence"]
    if entry["outcome"] != "observed":
        raise ValueError("Unapproved evidence")
    ref = entry["reference"]
    if type(ref) is not str or len(ref) != 64 or any(c not in "0123456789abcdef" for c in ref):
        raise ValueError("Invalid reference")
    source = MCPInput(_read(folder / ref, 256*1024), entry["sha256"])
    records = from_mcp(incident, source, Ledger())
    return incident, source, records


def load(root: Path, pin: Pin):
    incident, source, records = read_handoff(root, pin.incident_id)
    if source.sha256 != pin.evidence_sha256:
        raise ValueError("Changed evidence")
    if fingerprint(prepare(incident, records)) != pin.request_sha256:
        raise ValueError("Changed request")
    return incident, source, records


def _offline_reply(records):
    # A synthetic response used solely to test the exact authorization and validation path.
    status = records[4].facts[0].status
    if status == 500:
        claim = Diagnosis(outcome="diagnosed", service="gateway", observable="http_error", http_status=500,
                          causal_status="inconclusive", root_cause=None, observation_refs=(records[4].evidence_id,),
                          cause_refs=(), missing=("corroboration",), uncertainty="unverified_cause")
    else:
        claim = Diagnosis(outcome="inconclusive", service="gateway", observable=None, http_status=None,
                          causal_status="inconclusive", root_cause=None, observation_refs=(), cause_refs=(),
                          missing=("corroboration",), uncertainty="insufficient")
    return Reply(finish="stop", text=claim.model_dump_json())


def probe(root, pin, *, live, experiment=None):
    incident, source, records = load(root, pin)
    settings = SETTINGS
    marker = root / ("smoke-" + pin.incident_id + ".lock")
    metadata = {}
    if experiment is not None:
        if (experiment != EXPERIMENT_VERSION or marker.is_symlink() or not marker.is_file()
                or marker.stat().st_size != 0 or marker.stat().st_uid != os.getuid()
                or marker.stat().st_mode & 0o077):
            raise ValueError("Missing original smoke authorization")
        settings = EXPERIMENT_SETTINGS
        metadata = experiment_record(pin, prepare(incident, records))
        marker = root / (experiment + "-" + pin.incident_id + ".lock")
    if live:
        if records[4].facts[0].status != 500:
            raise ValueError("Expected the isolated HTTP error workload")
        provider = GroqProvider(settings, baseline=True, wire_sha256=metadata.get("wire_sha256"))
        # Consume this probe's authorization before inference, even if delivery is uncertain.
        fd = os.open(marker, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        os.close(fd)
    else:
        provider = MockProvider(_offline_reply(records))
    result = asyncio.run(investigate(incident, source, provider, experiment=experiment))
    measurements = result.measurements
    diagnosis = result.diagnosis
    passed = bool(diagnosis and result.request_sha256 == pin.request_sha256
                  and measurements.provider_attempts == 1 and not measurements.timed_out)
    if live:
        usage = measurements.usage
        passed = bool(passed and provider.wire_sends == 1 and 0 < provider.wire_bytes <= 12 * 1024
                      and diagnosis.outcome == "diagnosed" and diagnosis.observable == "http_error"
                      and diagnosis.http_status == records[4].facts[0].status
                      and diagnosis.causal_status == "inconclusive" and diagnosis.root_cause is None
                      and usage and not usage.malformed and usage.prompt and usage.completion
                      and usage.total == usage.prompt + usage.completion
                      and (usage.reasoning or 0) <= usage.completion)
    return {**metadata, "mode": "live" if live else "offline_mock", "passed": passed, "model": provider.model,
            "prompt_version": PROMPT_VERSION, "prompt_sha256": PROMPT_SHA256,
            "request_sha256": result.request_sha256, "provider_attempts": measurements.provider_attempts,
            "wire_sends": provider.wire_sends if live else 0, "wire_bytes": provider.wire_bytes if live else None,
            "estimated_input": measurements.estimated_input, "completion_limit": settings.max_completion_tokens,
            "usage": measurements.usage.model_dump() if measurements.usage else None,
            "elapsed_ms": measurements.elapsed_ms, "provider_ms": measurements.provider_ms,
            "failure": result.failure.category if result.failure else None, "rejection": result.rejection,
            "diagnostic": result.diagnostic.model_dump(exclude_none=isinstance(result.diagnostic, ProviderDiagnostic))
            if result.diagnostic else None,
            "timed_out": measurements.timed_out, "diagnosis": diagnosis.model_dump() if diagnosis else None}


def main():
    parser = argparse.ArgumentParser(description="Pinned B5 compatibility probe")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--offline", action="store_true")
    mode.add_argument("--live", action="store_true")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--incident", required=True)
    parser.add_argument("--evidence-sha256", required=True)
    parser.add_argument("--request-sha256", required=True)
    parser.add_argument("--experiment", choices=[EXPERIMENT_VERSION])
    args = parser.parse_args()
    try:
        pin = Pin(incident_id=args.incident, evidence_sha256=args.evidence_sha256, request_sha256=args.request_sha256)
        report = probe(args.root, pin, live=args.live, experiment=args.experiment)
        print(json.dumps(report, allow_nan=False))
        return int(not report["passed"])
    except Exception:
        print('{"passed":false,"failure":"probe_preflight_or_execution_failed"}')
        return 1


if __name__ == "__main__":
    sys.exit(main())
