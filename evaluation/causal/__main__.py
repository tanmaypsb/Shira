"""Explicitly authorized isolated B6 engineering checks. No provider or evaluation runner."""

import argparse
import json
from pathlib import Path
import subprocess
import time
from uuid import uuid4

from agent.baseline.contracts import Incident
from agent.baseline.investigator import _command
from agent.causal.contracts import Reference, disclose, support
from evaluation.baseline.parity import Bridge, TelemetryRuntime
from evaluation.capture import run
from evaluation.capture.contracts import CaptureError, Manifest, digest
from evaluation.capture.runtime import Lab
from .authorization import MeasuredCapture
from .evidence import _TAIL, _json, collect_logs, gateway_start, normalize, reference_trace, trace_scope
from .readiness import WORKLOAD_RESERVE, wait_variant
from .runtime import CausalRuntime, Journal, LEASE_SECONDS, Ownership, _REVERSAL
from .scoring import Truth


class Runtime(CausalRuntime):
    # The B5 scoped bridge needs only its bounded HTTP helper for Tempo.
    http = TelemetryRuntime.http


class ReferenceCapture(MeasuredCapture):
    def direct_trace(self, sample, deadline, boundary):
        deadline = min(deadline, time.monotonic() + 20)
        while True:
            try:
                started = time.monotonic()
                reply, _, _, _ = self.read("trace", deadline, trace_id=sample.trace_id)
                self.store.events[-1].update(retrieval_ms=round((time.monotonic() - started) * 1000, 3),
                                             request=sample.model_dump(mode="json"))
                body = _json(reply["body"].encode())
                peers = trace_scope(body, sample, boundary)
                if sample.status == 200:
                    reference_trace(reply["body"], sample, boundary)
                run._timeout(deadline)
                return peers, gateway_start(body, sample, boundary)
            except CaptureError as exc:
                if exc.outcome != "empty" or time.monotonic() >= deadline:
                    raise
                time.sleep(min(0.25, run._timeout(deadline)))

    def readiness(self, deadline, *, check_mcp=True):
        # Mirror B2's reference probes with a single, trace-bound access check.
        while True:
            try:
                self.read("ready", deadline)
                for service in run.SERVICES:
                    self.read("health", deadline, service=service)
                break
            except CaptureError as exc:
                if exc.outcome != "unavailable":
                    raise
                time.sleep(min(0.25, run._timeout(deadline)))
        if self.state(deadline):
            raise CaptureError("unexpected_middleware", "rejected")
        for service in ("orders", "gateway"):
            for index in range(3):
                if service == "gateway" and index == 2 and check_mcp:
                    sample = self.measured_probe(deadline)
                else:
                    sample = self.probe(service, deadline)
                if sample.status != 200:
                    raise CaptureError("reference_failure")
            run.counters(self.read("metrics", deadline, service=service)[0]["body"])
        end = sample.end + _TAIL
        peers, start = self.direct_trace(sample, deadline, end)
        collect_logs(self.runtime, self.store, sample, end, peers, deadline)
        if check_mcp:
            incident = Incident(incident_id=self.runtime.manifest.incident_id, service="gateway",
                                method="GET", route="/orders", alert="review", start=sample.start, end=end)
            with Bridge(self.runtime).open() as bridge:
                raw, _ = self.measured_lookup(bridge, incident, sample, peers, start)
            reference_trace(raw.decode(), sample, end)
        run._timeout(deadline)
        return Reference(gateway_status=sample.status, orders_status=sample.status, operation="postgres_read",
                         result="read_ok", http_status=None)


_CAUSE = {"database": "database_connection_failure", "serialization": "application_exception"}


_SEED = """INSERT INTO orders (order_id, product_name, quantity, unit_price, status, created_at)
VALUES ('00000000-0000-4000-8000-000000000001','sample',2,3.5,'created','2026-01-01T00:00:00Z')"""
_COUNT = """SELECT count(*), count(*) FILTER (WHERE
order_id='00000000-0000-4000-8000-000000000001' AND product_name='sample'
AND quantity=2 AND unit_price=3.5 AND status='created' AND created_at='2026-01-01T00:00:00Z')
FROM orders"""
_CONNECT = """
import socket
try:
    with socket.create_connection(("postgres", 5432), timeout=2):
        print("reachable")
except (ConnectionRefusedError, socket.gaierror, TimeoutError):
    print("unavailable")
"""


def _database(runtime, store, deadline, *, seed=False):
    owned, _ = runtime._owned()
    command = ("exec", owned["postgres"], "psql", "-X", "-v", "ON_ERROR_STOP=1",
               "-U", "shira", "-d", "shira", "-Atc")
    if seed:
        if runtime.journal.record.scenario != "serialization":
            raise CaptureError("unexpected_seed", "rejected")
        before = runtime._call(*command, _COUNT, timeout=run._timeout(deadline))
        store.record("dataset_check", "observed", before)
        if before != b"0|0\n":
            raise CaptureError("unexpected_existing_data", "rejected")
        runtime._call(*command, _SEED, timeout=run._timeout(deadline))
    result = runtime._call(*command, _COUNT, timeout=run._timeout(deadline))
    store.record("dataset_check", "observed", result)
    expected = b"1|1\n" if runtime.journal.record.scenario == "serialization" else b"0|0\n"
    if result != expected:
        raise CaptureError("dataset_mismatch", "rejected")


def _connectivity(runtime, store, deadline, *, available):
    owned, _ = runtime._owned()
    reply = runtime._call("exec", owned["capture"], "python", "-IBS", "-c", _CONNECT,
                          timeout=run._timeout(deadline))
    store.record("database_readiness", "observed", reply)
    if reply != (b"reachable\n" if available else b"unavailable\n"):
        raise CaptureError("database_state_mismatch")


def _impact(runtime, capture, store):
    deadline = time.monotonic() + LEASE_SECONDS
    runtime.activate(deadline)
    if runtime.journal.record.scenario == "database":
        _connectivity(runtime, store, deadline, available=False)
    else:
        wait_variant(runtime, store, deadline)
        _database(runtime, store, deadline)
    if capture.state(deadline):
        raise CaptureError("unexpected_middleware", "rejected")
    if runtime.journal.record.scenario == "serialization" and deadline - time.monotonic() < WORKLOAD_RESERVE - 5:
        raise CaptureError("insufficient_workload_budget", "unavailable")
    sample = capture.measured_probe(deadline)
    if sample.status != 500:
        raise CaptureError("impact_not_observed")
    end = sample.end + _TAIL
    run._timeout(deadline)
    if end > runtime.journal.record.lease_end:
        raise CaptureError("lease_expired")
    incident = Incident(incident_id=runtime.manifest.incident_id, service="orders", method="GET",
                        route="/orders", alert="http_error", observed_status=500, start=sample.start, end=end)
    peers, start = capture.direct_trace(sample, deadline, end)
    logs = collect_logs(runtime, store, sample, end, peers, deadline)
    return incident, sample, logs["orders"], peers, start


def _workload(runtime, store, *, healthy_only=False):
    scenario = runtime.journal.record.scenario
    capture = ReferenceCapture(runtime, store, None)
    deadline = time.monotonic() + run.READINESS_SECONDS
    runtime.prepare(deadline)
    reference = capture.readiness(deadline)
    _connectivity(runtime, store, deadline, available=True)
    _database(runtime, store, deadline, seed=scenario == "serialization")
    # The reference must successfully serialize the same row before the switch.
    if capture.probe("orders", deadline).status != 200 or capture.probe("gateway", deadline).status != 200:
        raise CaptureError("reference_failure")
    runtime.journal.update(phase="ready")
    if healthy_only:
        if scenario != "database":
            raise CaptureError("invalid_reference_scope", "rejected")
        runtime.deadline = time.monotonic() + run.READINESS_SECONDS
        capture.readiness(runtime.deadline)
        _database(runtime, store, runtime.deadline)
        _connectivity(runtime, store, runtime.deadline, available=True)
        return reference
    with Bridge(runtime).open() as bridge:
        try:
            incident, sample, logs, peers, start = _impact(runtime, capture, store)
            raw, _ = capture.measured_lookup(bridge, incident, sample, peers, start)
        finally:
            if runtime.journal.record.phase == "active":
                deadline = time.monotonic() + run.RECOVERY_SECONDS
                runtime.reverse(deadline)
                capture.readiness(deadline, check_mcp=False)
                _database(runtime, store, deadline)
                _connectivity(runtime, store, deadline, available=True)
                runtime.manifest = runtime.manifest.model_copy(update={"recovered": True})
                runtime.journal.update(phase="recovered", manifest=runtime.manifest)
                runtime.deadline = None
        bundle = normalize(incident, sample, raw, start, logs)
    if support(bundle)[0] != _CAUSE[scenario]:
        raise CaptureError("incomplete_corroboration")
    return bundle


def _verify_projection(path, bundle):
    """Execute the cloud projection with the actual restricted agent filesystem and no network."""
    command = _command()[:-1]
    module = Path(__file__).resolve().parents[2] / "agent/causal/contracts.py"
    command[1:1] = ["--ro-bind", str(module), "/app/agent/causal/contracts.py",
                    "--ro-bind", str(path), "/handoff"]
    reference = isinstance(bundle, Reference)
    command.append(
        "import json,sys;sys.path[:0]=['/app','/packages'];"
        "from agent.causal.contracts import Bundle,Reference,disclose;"
        "raw=open('/handoff','rb').read();"
        + ("request=Reference.model_validate_json(raw).projection();" if reference
           else "request=disclose(Bundle.model_validate_json(raw));")
        + "print(json.dumps(request.payload(),allow_nan=False))"
    )
    result = subprocess.run(command, env={}, stdin=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, timeout=5, check=True)
    request = bundle.projection() if reference else disclose(bundle)
    if json.loads(result.stdout) != request.payload():
        raise CaptureError("projection_mismatch", "rejected")


def execute(lab, root, scenario, *, healthy_only=False):
    if healthy_only and scenario != "database":
        raise CaptureError("invalid_reference_scope", "rejected")
    incident_id = uuid4().hex
    manifest = Manifest(incident_id=incident_id, project="b2" + incident_id, state="preparing",
                        engine_id=lab.engine_id, images=lab.images)
    with run.custody(root, incident_id, new=True) as store:
        journal = Journal(store, Ownership(base=lab.images["orders"], manifest=manifest, scenario=scenario,
                                           reference_only=healthy_only,
                                           reversal=_REVERSAL[scenario]))
        journal.update()
        probe = store.private / "probe"
        run._atomic(probe, b"probe")
        run.verify_isolation(store.private, probe)
        runtime = Runtime(lab, journal)
        try:
            bundle = _workload(runtime, store, healthy_only=healthy_only)
        finally:
            try:
                runtime.cleanup()
            finally:
                store.flush()
        if not runtime.manifest.cleaned or (not healthy_only and not runtime.manifest.recovered):
            raise CaptureError("incomplete_recovery")
        raw = bundle.model_dump_json().encode()
        candidate = store.private / "candidate"
        run._atomic(candidate, raw)
        if healthy_only:
            run.verify_isolation(store.private, candidate)
            _verify_projection(candidate, bundle)
            run._atomic(store.private / "reference.json", raw)
            journal.update(phase="reference_verified")
            return incident_id
        truth = Truth(incident_id=incident_id, evidence_sha256=bundle.fingerprint(), cause=_CAUSE[scenario])
        run._atomic(store.private / "truth.json", truth.model_dump_json().encode())
        run.verify_isolation(store.private, candidate)
        _verify_projection(candidate, bundle)
        if store.export.exists() or store.export.is_symlink():
            raise CaptureError("export_exists", "rejected")
        complete = runtime.manifest.model_copy(update={"state": "complete", "export_sha256": digest(raw)})
        # The journal is the commit point. A crash before it leaves an ineligible export.
        run._atomic(store.export, raw)
        journal.update(phase="complete", manifest=complete)
        return incident_id


def reconcile(lab, root, incident_id):
    with run.custody(root, incident_id, new=False) as store:
        record = Ownership.model_validate_json((store.private / "manifest.json").read_bytes())
        if record.manifest.incident_id != incident_id or record.phase in ("complete", "reference_verified"):
            raise CaptureError("invalid_reconciliation", "rejected")
        if store.export.exists() or store.export.is_symlink():
            candidate = store.private / "candidate"
            if (store.export.is_symlink() or not store.export.is_file() or not candidate.is_file()
                    or candidate.is_symlink() or store.export.read_bytes() != candidate.read_bytes()):
                raise CaptureError("unverified_export", "rejected")
            store.export.unlink()
        if not record.manifest.cleaned:
            Runtime(lab, Journal(store, record)).cleanup()


def main():
    parser = argparse.ArgumentParser(description="B6 private lab only. Never sends an LLM request.")
    parser.add_argument("--live", action="store_true", required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--lab", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--scenario", choices=("database", "serialization"))
    mode.add_argument("--healthy-only", action="store_true")
    mode.add_argument("--reconcile")
    args = parser.parse_args()
    try:
        lab = Lab(**json.loads(args.lab.read_bytes()))
        if args.reconcile:
            reconcile(lab, args.root, args.reconcile)
        else:
            print(execute(lab, args.root, args.scenario or "database", healthy_only=args.healthy_only))
    except (Exception, KeyboardInterrupt):
        raise SystemExit("B6 blocked or quarantined. Inspect private ownership before reconciliation.") from None


if __name__ == "__main__":
    main()
