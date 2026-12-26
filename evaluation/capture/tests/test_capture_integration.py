"""Explicit live opt-in only. Every case uses the production-denying lab runtime."""

import json
import os
from datetime import timedelta
from pathlib import Path
from uuid import uuid4

import pytest

from evaluation.capture import run, sources
from evaluation.capture.contracts import CaptureError, Handoff, Manifest, digest
from evaluation.capture.runtime import Lab

pytestmark = pytest.mark.skipif(
    os.environ.get("SHIRA_B2_LIVE") != "1", reason="Requires explicit isolated-lab opt-in",
)


@pytest.fixture
def lab():
    return Lab(**json.loads(Path(os.environ["SHIRA_B2_LAB"]).read_bytes())), Path(os.environ["SHIRA_B2_ROOT"])


def test_repeatability_and_recovery(lab):
    config, root = lab
    ids = set()
    resources = set()
    traces = set()
    for scenario in ("http_500", "healthy", "http_500", "healthy", "latency"):
        path = run.capture(config, root, scenario)
        case = Handoff.model_validate_json(path.read_bytes())
        directory = root / "private" / path.stem
        manifest = Manifest.model_validate_json((directory / "manifest.json").read_bytes())
        assert manifest.state == "complete" and manifest.cleaned and manifest.recovered
        assert manifest.export_sha256 == digest(path.read_bytes())
        assert case.incident.incident_id not in ids
        ids.add(case.incident.incident_id)
        assert resources.isdisjoint(manifest.resources.values())
        resources.update(manifest.resources.values())
        ledger = json.loads((directory / "journal.json").read_bytes())
        current = {e["request"]["trace_id"] for e in ledger if "request" in e}
        assert traces.isdisjoint(current)
        traces.update(current)
        assert all(o.statuses == ((500 if scenario == "http_500" else 200),) * 10
                   for o in case.observations if o.backend == "docker_access_log")
        assert not any(key in path.read_text() for key in ("fault_id", "fault_type", "injected_fault", "scenario"))
        # Replay a genuine completed lookup against a different window, even with a matching trace ID.
        requests = {e["request"]["trace_id"]: e["request"] for e in ledger if "request" in e}
        lookup = next(e for e in ledger if e.get("backend") == "tempo_lookup")
        raw = json.loads((directory / lookup["sources"][0]).read_bytes())["body"]
        span = json.loads(raw)["batches"][0]["scopeSpans"][0]["spans"][0]
        sample = run.RequestSample.model_validate_json(json.dumps(requests[sources._id(span["traceId"], 16)]))
        stale = sample.model_copy(update={"start": sample.start + timedelta(minutes=1),
                                         "end": sample.end + timedelta(minutes=1)})
        with pytest.raises(CaptureError, match="invalid_trace"):
            sources.trace(raw, stale)


def test_failure_after_activation(lab, monkeypatch):
    config, root = lab
    before = set((root / "private").glob("*"))
    def interrupt(self):
        self.activate(run.time.monotonic() + 15)
        raise CaptureError("synthetic_capture_failure")
    monkeypatch.setattr(run.Capture, "measure", interrupt)
    with pytest.raises(CaptureError, match="synthetic_capture_failure"):
        run.capture(config, root, "http_500")
    directory, = set((root / "private").glob("*")) - before
    manifest = Manifest.model_validate_json((directory / "manifest.json").read_bytes())
    assert manifest.state == "quarantined" and manifest.recovered and manifest.cleaned
    assert not (root / "exports" / (directory.name + ".json")).exists()


def test_empty_and_unavailable_tempo(lab, monkeypatch):
    config, root = lab
    before = set((root / "private").glob("*"))

    def missing(self):
        self.activate(run.time.monotonic() + 15)
        trace_id = uuid4().hex
        with pytest.raises(CaptureError, match="trace_not_ready") as empty:
            self.read("trace", run.time.monotonic() + 10, trace_id=trace_id)
        assert empty.value.outcome == "empty"
        runtime = self.runtime
        owned = runtime._discover()
        assert owned == runtime.manifest.resources
        runtime.verify_resources(owned)
        runtime._call("container", "stop", "--time", "5", owned["tempo"], timeout=15)
        self.read("trace", run.time.monotonic() + 10, trace_id=trace_id)
        pytest.fail("Unavailable Tempo returned a successful observation")

    monkeypatch.setattr(run.Capture, "measure", missing)
    with pytest.raises(CaptureError) as failure:
        run.capture(config, root, "healthy")
    assert failure.value.outcome == "unavailable"
    directory, = set((root / "private").glob("*")) - before
    manifest = Manifest.model_validate_json((directory / "manifest.json").read_bytes())
    assert manifest.state == "quarantined" and manifest.recovered and manifest.cleaned
    assert not (root / "exports" / (directory.name + ".json")).exists()


def test_interrupted_activation_reconciliation(lab):
    config, root = lab
    truth = run.new_truth("http_500")
    manifest = Manifest(incident_id=truth.incident_id, project="b2" + truth.incident_id,
                        engine_id=config.engine_id, images=config.images, state="preparing")
    # Leave the verified stack active at the interruption boundary, then reopen the journal.
    try:
        with run.custody(root, truth.incident_id, new=True) as store:
            run._atomic(store.private / "truth.json", truth.model_dump_json().encode())
            store.save(manifest)
            runtime = run.Runtime(config, manifest, store.save)
            capture = run.Capture(runtime, store, truth)
            deadline = run.time.monotonic() + run.READINESS_SECONDS
            runtime.start(deadline)
            capture.readiness(deadline)
            run._atomic(store.private / "baseline.json", json.dumps(capture.baseline).encode())
            store.save(runtime.manifest.model_copy(update={"state": "capturing"}))
            capture.activate(run.time.monotonic() + 15)
    finally:
        run.reconcile(config, root, truth.incident_id)
    result = Manifest.model_validate_json((store.private / "manifest.json").read_bytes())
    assert result.state == "quarantined" and result.cleaned and result.recovered
    assert not store.export.exists()
