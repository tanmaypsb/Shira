"""Evaluator-only capture. The export is a direct-source snapshot, never an LLM request."""

import argparse
from contextlib import contextmanager
from datetime import timedelta
import fcntl
import json
import os
from pathlib import Path
import re
from secrets import token_hex
from statistics import median
import subprocess
import time
from uuid import uuid4

from agent.baseline.contracts import Incident
from .contracts import (
    CAPTURE_BYTES, EVIDENCE_SECONDS, READINESS_SECONDS, RECOVERY_SECONDS, REQUESTS, RESPONSE_BYTES,
    WINDOW_SECONDS, CaptureError, CaptureRecord, Handoff, Manifest, RequestSample, Truth, digest,
    new_truth, now,
)
from .runtime import HERE, Lab, Runtime
from .sources import access_log, counters, delta, timestamp, trace

SERVICES = ("gateway", "orders")


def _atomic(path: Path, data: bytes):
    pending = path.with_name("." + token_hex(12))
    with open(pending, "xb", opener=lambda name, flags: os.open(name, flags, 0o600)) as file:
        file.write(data)
        file.flush()
        os.fsync(file.fileno())
    os.replace(pending, path)
    fd = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _private_dir(path: Path, create=False):
    if create:
        path.mkdir(mode=0o700, exist_ok=True)
    if path.is_symlink() or not path.is_dir() or path.stat().st_uid != os.getuid() or path.stat().st_mode & 0o077:
        raise CaptureError("unsafe_artifact_directory", "rejected")


@contextmanager
def custody(root: Path, incident_id: str, *, new: bool):
    """The evaluator owns the directory. Only a single export file is eligible for a read-only bind."""
    if (not root.is_absolute() or root.resolve() != root or root.is_relative_to(HERE.parents[1])
            or not (root.is_relative_to(Path.home()) or root.is_relative_to("/tmp"))
            or not re.fullmatch(r"[0-9a-f]{12}4[0-9a-f]{3}[89ab][0-9a-f]{15}", incident_id)):
        raise CaptureError("unsafe_artifact_root", "rejected")
    _private_dir(root)
    private = root / "private"
    exports = root / "exports"
    for path in (private, exports):
        _private_dir(path, create=True)
    directory = private / incident_id
    if new:
        directory.mkdir(mode=0o700)
    _private_dir(directory)
    with (directory / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield Store(directory, exports / (incident_id + ".json"))


class Store:
    def __init__(self, private, export):
        self.private, self.export = private, export
        self.total = 0
        self.events = []

    def save(self, manifest):
        _atomic(self.private / "manifest.json", Manifest.parse(manifest).model_dump_json().encode())

    def record(self, action, outcome, data=b""):
        if len(data) > RESPONSE_BYTES or self.total + len(data) > CAPTURE_BYTES:
            self.events.append({"action": action, "outcome": "rejected"})
            raise CaptureError("capture_overflow", "rejected")
        self.total += len(data)
        sha = digest(data)
        ref = digest(token_hex(16).encode() + sha.encode())
        if data:
            _atomic(self.private / ref, data)
        self.events.append({"action": action, "outcome": outcome, "reference": ref,
                            "sha256": sha, "at": now().isoformat()})
        return ref

    def flush(self):
        _atomic(self.private / "journal.json", json.dumps(self.events, allow_nan=False).encode())


def verify_isolation(private: Path, export: Path):
    """Run a real restricted reader. Fail closed if user namespaces are unavailable."""
    probe = """
import os, sys
assert open('/handoff', 'rb').read(1)
for path in sys.argv[1:]:
    try:
        with open(path, 'rb'):
            raise SystemExit(1)
    except (FileNotFoundError, PermissionError):
        pass
try:
    open('/handoff', 'ab').close()
except OSError:
    sys.exit(0)
sys.exit(1)
"""
    args = ["/usr/bin/bwrap", "--unshare-all", "--die-with-parent", "--clearenv",
            "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib", "/lib64",
            "--dev", "/dev", "--proc", "/proc", "--ro-bind", str(export), "/handoff",
            "/usr/bin/python", "-IBS", "-c", probe, str(private / "truth.json"),
            str(private / "manifest.json"), "/var/run/docker.sock", f"/run/user/{os.getuid()}/docker.sock"]
    try:
        result = subprocess.run(args, timeout=5, env={}, stdin=subprocess.DEVNULL,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if result.returncode == 0:
            return
    except (OSError, subprocess.TimeoutExpired):
        pass
    raise CaptureError("investigator_isolation_unverified", "rejected")


def _timeout(deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise CaptureError("deadline", "unavailable")
    return min(7, remaining)


class Capture:
    def __init__(self, runtime, store, truth):
        self.runtime, self.store, self.truth = runtime, store, truth
        self.baseline = {}
        self.activation_attempted = False
        self.records = []

    def read(self, action, deadline, **payload):
        try:
            data = self.runtime.request(action, payload, _timeout(deadline))
            if len(data) > RESPONSE_BYTES:
                raise CaptureError("oversized_reply", "rejected")
            result = json.loads(data)
            if result.get("outcome") == "unavailable":
                raise CaptureError("unavailable", "unavailable")
            if (set(result) != {"outcome", "status", "start_ns", "end_ns", "duration_ms", "body"}
                    or result.get("outcome") != "observed" or type(result["status"]) is not int
                    or not 100 <= result["status"] <= 599 or type(result["body"]) is not str
                    or type(result["duration_ms"]) not in (int, float)
                    or not 0 <= result["duration_ms"] <= 60000):
                raise CaptureError("invalid_reply", "rejected")
            start, end = timestamp(result["start_ns"]), timestamp(result["end_ns"])
            observed = now()
            if (not start < end or end > observed + timedelta(milliseconds=50)
                    or observed - start > timedelta(seconds=8)):
                raise CaptureError("invalid_reply_time", "rejected")
            if action in ("get", "health", "ready") and result["body"]:
                raise CaptureError("unexpected_body", "rejected")
            if action == "trace" and result["status"] == 404:
                raise CaptureError("trace_not_ready", "empty")
            if action != "get" and result["status"] != 200:
                raise CaptureError("source_error", "unavailable" if result["status"] in (502, 503, 504) else "failed")
            ref = self.store.record(action, "observed", data)
            return result, start, end, ref
        except CaptureError as exc:
            self.store.record(action, exc.outcome)
            raise
        except (KeyError, TypeError, ValueError, AttributeError, OverflowError, RecursionError):
            self.store.record(action, "rejected")
        raise CaptureError("malformed_response", "rejected")

    def state(self, deadline):
        raw = self.read("state", deadline)[0]["body"]
        try:
            result = json.loads(raw)
            if result == {"status": "disabled"}:
                return False
            if (result["status"] == "enabled" and result["fault_id"] == self.truth.fault_id
                    and result["fault_type"] == self.truth.scenario
                    and (self.truth.scenario != "latency" or result["delay_ms"] == self.truth.delay_ms)):
                return True
        except (ValueError, KeyError, TypeError):
            pass
        raise CaptureError("unknown_controller_state", "rejected")

    def probe(self, service, deadline):
        trace_id = uuid4().hex
        result, start, end, _ = self.read("get", deadline, service=service, trace_id=trace_id)
        sample = RequestSample.parse(dict(start=start, end=end, trace_id=trace_id, status=result["status"],
                                          duration_ms=result["duration_ms"]))
        self.store.events[-1]["request"] = sample.model_dump(mode="json")
        self.store.events[-1]["service"] = service
        return sample

    def lookup(self, sample, deadline, boundary):
        while True:
            try:
                reply, _, _, ref = self.read("trace", deadline, trace_id=sample.trace_id)
                times, end = trace(reply["body"], sample, boundary=boundary)
                return times, end, ref
            except CaptureError as exc:
                if exc.outcome != "empty" or time.monotonic() >= deadline:
                    raise
                time.sleep(min(0.25, _timeout(deadline)))

    def readiness(self, deadline):
        while True:
            try:
                self.read("ready", deadline)
                for service in SERVICES:
                    self.read("health", deadline, service=service)
                break
            except CaptureError as exc:
                if exc.outcome != "unavailable":
                    raise
                time.sleep(min(0.25, _timeout(deadline)))
        if self.state(deadline):
            raise CaptureError("already_active", "rejected")
        for service in ("orders", "gateway"):
            durations = []
            for _ in range(3):
                sample = self.probe(service, deadline)
                if sample.status != 200:
                    raise CaptureError("preflight_request_failed")
                durations.append(sample.duration_ms)
            self.baseline[service] = median(durations)
            counters(self.read("metrics", deadline, service=service)[0]["body"])
        self.lookup(sample, deadline, now())
        for service in SERVICES:
            data = self.runtime.logs(service, sample.start, sample.end, _timeout(deadline))
            self.store.record("preflight_logs", "observed", data)
            if access_log(data, sample.start, sample.end) != (200,):
                raise CaptureError("preflight_log_mismatch", "rejected")

    def activate(self, deadline):
        if self.truth.scenario == "healthy":
            if self.state(deadline):
                raise CaptureError("unexpected_fault", "rejected")
            return
        # Persist intent before the request. A lost acknowledgement may still mean activation.
        self.activation_attempted = True
        self.store.record("activation_intent", "observed")
        self.store.flush()
        ack = self.read("enable", deadline, fault_id=self.truth.fault_id, fault_type=self.truth.scenario)[0]
        if json.loads(ack["body"]) != {"status": "enabled", "fault_type": self.truth.scenario,
                                       "fault_id": self.truth.fault_id}:
            raise CaptureError("activation_mismatch", "rejected")
        if not self.state(deadline):
            raise CaptureError("activation_unverified")

    def recover(self):
        deadline = time.monotonic() + RECOVERY_SECONDS
        if self.state(deadline):
            if not self.activation_attempted:
                raise CaptureError("unowned_fault", "rejected")
            ack = self.read("disable", deadline)[0]
            if json.loads(ack["body"]) != {"status": "disabled", "previous_fault_id": self.truth.fault_id}:
                raise CaptureError("deactivation_mismatch", "rejected")
        if self.state(deadline):
            raise CaptureError("fault_still_active")
        for service in ("orders", "gateway"):
            self.read("health", deadline, service=service)
            samples = [self.probe(service, deadline) for _ in range(3)]
            if any(s.status != 200 for s in samples):
                raise CaptureError("recovery_status")
            # Allow a small scheduling margin and bounded relative jitter above measured preflight.
            baseline = self.baseline[service]
            tolerance = min(150, max(50, baseline * 0.5))
            if median(s.duration_ms for s in samples) > baseline + tolerance:
                raise CaptureError("recovery_latency")

    def record(self, backend, service, start, end, refs, statuses=(), durations=(), count=1):
        record = CaptureRecord.parse(dict(
            backend=backend, service=service, start=start, end=end, evidence_id="ev_" + token_hex(8),
            provenance=digest("".join(refs).encode()), statuses=statuses, durations_ms=durations, count=count,
        ))
        self.records.append(record)
        self.store.events.append({"evidence_id": record.evidence_id, "sources": refs, "backend": backend,
                                  "service": service, "provenance": record.provenance})

    def measure(self, *, before_workload=None, after_workload=None):
        deadline = time.monotonic() + WINDOW_SECONDS
        self.activate(deadline)
        start = now()
        before = {}
        for service in SERVICES:
            _, t0, t1, ref = self.read("health", deadline, service=service)
            self.record("direct_health", service, t0, t1, [ref], statuses=(200,))
            before[service] = self.read("metrics", deadline, service=service)
        if before_workload:
            before_workload(start, deadline)
        samples = [self.probe("gateway", deadline) for _ in range(REQUESTS)]
        if after_workload:
            after_workload(deadline)
        statuses = tuple(s.status for s in samples)
        if len({s.trace_id for s in samples}) != REQUESTS:
            raise CaptureError("duplicate_trace", "rejected")
        expected = 500 if self.truth.scenario == "http_500" else 200
        if statuses != (expected,) * REQUESTS:
            raise CaptureError("unexpected_workload")
        if self.truth.scenario == "latency" and median(s.duration_ms for s in samples) < self.truth.delay_ms * 0.9:
            raise CaptureError("delay_unobserved")
        for service in SERVICES:
            after = self.read("metrics", deadline, service=service)
            prior = before[service]
            mean = delta(counters(prior[0]["body"]), counters(after[0]["body"]))
            self.record("direct_metrics", service, prior[1], after[2], [prior[3], after[3]],
                        durations=(mean,), count=REQUESTS)
        end = now()
        _timeout(deadline)
        incident = Incident.parse(dict(incident_id=self.truth.incident_id, service="gateway", route="/orders",
                                       method="GET", alert="review", start=start, end=end))
        deadline = time.monotonic() + EVIDENCE_SECONDS
        for index, sample in enumerate(samples):
            boundary = samples[index + 1].start if index + 1 < len(samples) else end
            times, trace_end, ref = self.lookup(sample, deadline, boundary)
            for service in SERVICES:
                self.record("tempo_lookup", service, sample.start, trace_end, [ref],
                            statuses=(sample.status,), durations=(times[service],))
        for service in SERVICES:
            data = self.runtime.logs(service, start, end, _timeout(deadline))
            ref = self.store.record("access_logs", "observed", data)
            observed = access_log(data, start, end)
            if observed != statuses:
                raise CaptureError("access_log_mismatch", "rejected")
            self.record("docker_access_log", service, start, end, [ref], statuses=observed, count=REQUESTS)
        _timeout(deadline)
        return Handoff.parse(dict(incident=incident, observations=tuple(self.records)))


def _run(lab, store, truth, runtime_factory, isolation, *, capture_factory=Capture):
    manifest = Manifest(incident_id=truth.incident_id, project="b2" + truth.incident_id,
                        engine_id=lab.engine_id, images=lab.images, state="preparing")
    _atomic(store.private / "truth.json", truth.model_dump_json().encode())
    store.save(manifest)
    try:
        canary = store.private / "reader-probe"
        _atomic(canary, b"probe")
        isolation(store.private, canary)
        runtime = runtime_factory(lab, manifest, store.save)
    except BaseException:
        store.save(manifest.model_copy(update={"state": "quarantined", "cleaned": True}))
        raise
    capture = capture_factory(runtime, store, truth)
    ready = recovered = cleaned = False
    result = None
    try:
        deadline = time.monotonic() + READINESS_SECONDS
        runtime.start(deadline)
        capture.readiness(deadline)
        ready = True
        runtime.manifest = runtime.manifest.model_copy(update={"state": "capturing"})
        store.save(runtime.manifest)
        _atomic(store.private / "baseline.json", json.dumps(capture.baseline).encode())
        result = capture.measure()
    except CaptureError as exc:
        store.record("capture", exc.outcome)
        raise
    except BaseException:
        store.record("capture", "failed")
        raise
    finally:
        try:
            if ready:
                capture.recover()
                recovered = True
        except BaseException:
            store.record("recovery", "failed")
            raise
        finally:
            try:
                runtime.cleanup()
                cleaned = True
            except BaseException:
                store.record("cleanup", "failed")
                raise
            finally:
                store.flush()
                manifest = runtime.manifest.model_copy(update={"state": "quarantined", "cleaned": cleaned,
                                                                "recovered": recovered})
                store.save(manifest)
    data = result.model_dump_json().encode()
    if len(data) > RESPONSE_BYTES or store.export.exists():
        raise CaptureError("invalid_export", "rejected")
    candidate = store.private / "candidate.json"
    _atomic(candidate, data)
    isolation(store.private, candidate)
    # Link the already-validated file without replacing a concurrently created export.
    os.link(candidate, store.export)
    try:
        directory = os.open(store.export.parent, os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
        store.save(manifest.model_copy(update={"state": "complete", "export_sha256": digest(data)}))
    except BaseException:
        if store.export.exists() and store.export.samefile(candidate):
            store.export.unlink()
        store.save(manifest)
        raise
    return store.export


def capture(lab: Lab, root: Path, scenario: str):
    truth = new_truth(scenario)
    with custody(root, truth.incident_id, new=True) as store:
        return _run(lab, store, truth, Runtime, verify_isolation)


def reconcile(lab: Lab, root: Path, incident_id: str):
    """Crash recovery only. Never publish a recovered case or resume a partial workload."""
    with custody(root, incident_id, new=False) as store:
        manifest = Manifest.model_validate_json((store.private / "manifest.json").read_bytes())
        if manifest.incident_id != incident_id or manifest.state == "complete":
            raise CaptureError("invalid_recovery_target", "rejected")
        # An interrupted publication can leave an export before the completion journal is durable.
        if store.export.exists():
            candidate = store.private / "candidate.json"
            if (store.export.is_symlink() or candidate.is_symlink() or not candidate.is_file()
                    or not store.export.samefile(candidate)):
                raise CaptureError("foreign_export", "rejected")
            store.export.unlink()
        if manifest.cleaned or not manifest.creation_started:
            store.save(manifest.model_copy(update={"state": "quarantined", "cleaned": True}))
            return
        runtime = Runtime(lab, manifest, store.save)
        recovered = manifest.recovered
        try:
            if manifest.state == "capturing" and runtime.can_recover():
                truth = Truth.model_validate_json((store.private / "truth.json").read_bytes())
                if truth.incident_id != incident_id:
                    raise CaptureError("recovery_identity", "rejected")
                recovery = Capture(runtime, store, truth)
                recovery.baseline = json.loads((store.private / "baseline.json").read_bytes())
                recovery.activation_attempted = truth.scenario != "healthy"
                recovery.recover()
                recovered = True
        finally:
            runtime.cleanup()
            store.save(manifest.model_copy(update={"state": "quarantined", "cleaned": True,
                                                   "recovered": recovered}))


def main():
    parser = argparse.ArgumentParser(description="Explicit, isolated B2 capture or crash cleanup")
    parser.add_argument("--live", action="store_true", required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--lab", type=Path, required=True)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--scenario", choices=["healthy", "http_500", "latency"])
    choice.add_argument("--reconcile")
    args = parser.parse_args()
    try:
        lab = Lab(**json.loads(args.lab.read_bytes()))
        if args.reconcile:
            reconcile(lab, args.root, args.reconcile)
        else:
            print(capture(lab, args.root, args.scenario).name)
    except Exception:
        raise SystemExit("Capture blocked or quarantined. Inspect the evaluator manifest.") from None


if __name__ == "__main__":
    main()
