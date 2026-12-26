"""Offline, synthetic B2 acceptance cases. No daemon or HTTP endpoints are used."""

from datetime import UTC, datetime, timedelta
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import platform
from uuid import uuid4

import pytest

from agent.baseline.contracts import BoundaryError
from evaluation.capture import client, run, runtime, sources
from evaluation.capture.contracts import CaptureError, Handoff, Manifest, new_truth
from evaluation.capture.runtime import Lab, Runtime

CANARY = "synthetic-private-marker"
IMAGES = {name: f"{i:064x}" for i, name in enumerate(runtime.SERVICES[:-1], 1)}
LAB = Lab("shira-lab-offline", "synthetic-lab-id", "synthetic-desktop-id", IMAGES)


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def blocked(*args, **kwargs):
        pytest.fail("Unexpected network or Docker call")
    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)
    monkeypatch.setattr(socket, "getaddrinfo", blocked)
    monkeypatch.setattr(runtime, "_execute", blocked)
    for key in ("DOCKER_HOST", "DOCKER_CONTEXT", "DOCKER_CONFIG", "GROQ_API_KEY"):
        monkeypatch.delenv(key, raising=False)


def metric(count, duration):
    labels = '{handler="/orders",method="GET"}'
    return (f"http_request_duration_seconds_count{labels} {count}\n"
            f"http_request_duration_seconds_sum{labels} {duration}\n")


def spans(trace_id, start, end, status):
    def span(number, parent, kind):
        return {"traceId": trace_id, "spanId": f"{number:016x}", "parentSpanId": f"{parent:016x}",
                "kind": kind, "startTimeUnixNano": str(start + 1000), "endTimeUnixNano": str(end - 1000),
                "attributes": [
                    {"key": "http.route", "value": {"stringValue": "/orders"}},
                    {"key": "http.request.method", "value": {"stringValue": "GET"}},
                    {"key": "http.response.status_code", "value": {"intValue": str(status)}},
                    {"key": "private", "value": {"stringValue": CANARY}},
                ]}
    def batch(name, rows):
        return {"resource": {"attributes": [{"key": "service.name", "value": {"stringValue": name}}]},
                "scopeSpans": [{"spans": rows}]}
    return {"batches": [batch("gateway", [span(1, 4, 2), span(2, 1, 3)]),
                        batch("orders", [span(3, 2, 2)])]}


class LabDouble:
    def __init__(self, lab, manifest, save):
        self.manifest, self.save = manifest, save
        self.ns = 1_770_000_000_000_000_000
        self.active = None
        self.count = {key: 0 for key in run.SERVICES}
        self.duration = {key: 0.0 for key in run.SERVICES}
        self.traces, self.access = {}, []
        self.cleaned = False
        self.failure = None
        self.recovering = False
        self.lookups = 0

    def start(self, deadline):
        self.manifest = self.manifest.model_copy(update={"creation_started": True, "state": "capturing"})
        self.save(self.manifest)

    def cleanup(self):
        if self.failure == "cleanup":
            raise CaptureError("cleanup_incomplete")
        self.cleaned = True

    def can_recover(self):
        return False

    def request(self, action, payload, timeout):
        start = self.ns
        ms, status, body = 10, 200, ""
        service = payload.get("service")
        if action == "state":
            body = json.dumps(self.active or {"status": "disabled"})
        elif action == "enable":
            self.active = {**payload, "status": "enabled", "delay_ms": 500, "metadata": CANARY}
            body = json.dumps({**payload, "status": "enabled"})
            if self.failure == "lost_ack":
                raise CaptureError("lost_ack", "unavailable")
            if self.failure == "cancel":
                raise KeyboardInterrupt
        elif action == "disable":
            self.recovering = True
            body = json.dumps({"status": "disabled", "previous_fault_id": self.active["fault_id"]})
            self.active = None
        elif action == "get":
            if self.recovering and self.failure == "recovery":
                status = 503
            if self.recovering and self.failure == "slow_recovery":
                ms = 250
            if self.active:
                status = 500 if self.active["fault_type"] == "http_500" else 200
                ms = 510 if self.active["fault_type"] == "latency" else 10
                if self.failure == "collection":
                    raise CaptureError("collection_failed")
            for target in (run.SERVICES if service == "gateway" else ("orders",)):
                self.count[target] += 1
                self.duration[target] += ms / 1000
                self.access.append((target, start + 1000, status))
            self.traces[payload["trace_id"]] = spans(payload["trace_id"], start, start + ms * 1_000_000, status)
        elif action == "trace":
            self.lookups += 1
            if self.lookups > 1 and self.failure == "unavailable":
                return b'{"outcome":"unavailable"}'
            if self.lookups == 2 and self.failure == "delayed":
                status = 404
            body = json.dumps(self.traces[payload["trace_id"]])
        elif action == "metrics":
            body = metric(self.count[service], self.duration[service])
            if self.failure == "empty" and self.count[service] > 3:
                body = ""
            if self.failure == "oversized" and self.count[service] > 3:
                body = "x" * (run.RESPONSE_BYTES + 1)
        self.ns += ms * 1_000_000
        return json.dumps({"outcome": "observed", "start_ns": start, "end_ns": self.ns, "duration_ms": ms,
                           "status": status, "body": body}).encode()

    def logs(self, service, start, end, timeout):
        data = []
        for name, ns, status in self.access:
            when = sources.timestamp(ns)
            if name == service and start <= when < end:
                data.append(f'{when.isoformat()} INFO: 10.0.0.1:80 - "GET /orders HTTP/1.1" {status} OK')
        data.append(f"private diagnostic {CANARY}")
        if self.failure == "stale" and len(data) > 2:
            data.append('2020-01-01T00:00:00Z INFO: 10.0.0.1:80 - "GET /orders HTTP/1.1" 200 OK')
        return "\n".join(data).encode()


@pytest.fixture
def harness(tmp_path, monkeypatch):
    engines = []
    def factory(*args):
        engine = LabDouble(*args)
        engine.failure = failure[0]
        engines.append(engine)
        monkeypatch.setattr(run, "now", lambda: sources.timestamp(engine.ns))
        return engine
    failure = [None]
    def execute(scenario="http_500", fault=None):
        failure[0] = fault
        truth = new_truth(scenario)
        with run.custody(tmp_path, truth.incident_id, new=True) as store:
            return run._run(LAB, store, truth, factory, lambda *_: None)
    return execute, engines


@pytest.mark.parametrize("scenario,status", [("healthy", 200), ("http_500", 500), ("latency", 200)])
def test_capture(harness, scenario, status):
    execute, engines = harness
    export = execute(scenario)
    data = export.read_bytes()
    handoff = Handoff.model_validate_json(data)
    assert handoff.incident.incident_id == export.stem
    assert len(handoff.observations) == 26
    assert all(o.statuses == (status,) for o in handoff.observations if o.backend == "tempo_lookup")
    if scenario == "latency":
        assert all(o.durations_ms[0] > 450 for o in handoff.observations if o.backend == "direct_metrics")
    assert engines[0].cleaned and engines[0].active is None
    assert engines[0].count == {"gateway": 16, "orders": 22}
    private = export.parents[1] / "private" / export.stem
    manifest = Manifest.model_validate_json((private / "manifest.json").read_bytes())
    assert manifest.state == "complete" and manifest.recovered and manifest.cleaned
    assert manifest.export_sha256 == run.digest(data)
    for marker in (CANARY, "fault_id", "fault_type", "scenario", "injected_fault", "trace_id",
                   "http_500", "latency", "healthy", str(private), *engines[0].traces):
        assert marker.encode() not in data
    assert any(CANARY.encode() in p.read_bytes() for p in private.iterdir() if p.is_file())


def test_back_to_back_isolation_and_delayed_trace(harness):
    execute, engines = harness
    first = execute("http_500")
    second = execute("healthy", "delayed")
    assert first.stem != second.stem
    assert set(engines[0].traces).isdisjoint(engines[1].traces)
    assert engines[1].lookups == 12
    assert all(o.statuses == (200,) * 10 for o in Handoff.model_validate_json(second.read_bytes()).observations
               if o.backend == "docker_access_log")


def test_export_rejects_mismatched_services_and_out_of_window_records(harness):
    export = harness[0]("healthy")
    handoff = Handoff.model_validate_json(export.read_bytes())
    data = handoff.model_dump()
    index = next(i for i, item in enumerate(data["observations"]) if item["backend"] == "tempo_lookup")
    for update in ({"provenance": "0" * 64}, {"statuses": (503,)}, {"start": handoff.incident.start - timedelta(seconds=1)}):
        records = list(data["observations"])
        records[index] = dict(records[index], **update)
        with pytest.raises(BoundaryError):
            Handoff.parse({**data, "observations": tuple(records)})


def test_private_files_denied_in_restricted_reader(harness):
    # Exercise the kernel file boundary in a disposable process, without Docker or network access.
    # Live runs additionally require the full Bubblewrap namespace probe.
    if platform.machine() != "x86_64":
        pytest.skip("Landlock syscall numbers here are for x86-64 Linux")
    export = harness[0]("healthy")
    private = export.parents[1] / "private" / export.stem
    probe = """
import ctypes, os, struct, sys
libc = ctypes.CDLL(None, use_errno=True)
def checked(value):
    if value < 0:
        raise OSError(ctypes.get_errno())
    return value
rules = checked(libc.syscall(444, struct.pack('=Q', 14), 8, 0))
target = os.open(sys.argv[1], os.O_PATH)
checked(libc.syscall(445, rules, 1, struct.pack('=Qi', 4, target), 0))
checked(libc.prctl(38, 1, 0, 0, 0))
checked(libc.syscall(446, rules, 0))
os.close(target)
os.close(rules)
assert open(sys.argv[1], 'rb').read(1)
for path in sys.argv[2:]:
    try:
        open(path, 'rb')
    except PermissionError:
        continue
    raise SystemExit('unexpected access')
try:
    open(sys.argv[1], 'ab')
except PermissionError:
    sys.exit(0)
raise SystemExit('unexpected write access')
"""
    subprocess.run([sys.executable, "-IBS", "-c", probe, str(export), str(private / "truth.json"),
                    str(private / "journal.json"), str(private / "manifest.json"), str(private)],
                   check=True, env={}, timeout=5, close_fds=True)


@pytest.mark.parametrize("failure", ["lost_ack", "collection", "cancel", "recovery", "slow_recovery",
                                     "cleanup", "unavailable", "empty", "oversized", "stale"])
def test_failure_is_quarantined(harness, tmp_path, failure):
    execute, engines = harness
    with pytest.raises(KeyboardInterrupt if failure == "cancel" else CaptureError):
        execute(fault=failure)
    assert not list((tmp_path / "exports").iterdir())
    manifest = Manifest.model_validate_json(next(tmp_path.glob("private/*/manifest.json")).read_bytes())
    assert manifest.state == "quarantined" and not manifest.export_sha256
    assert engines[0].active is None and engines[0].cleaned == (failure != "cleanup")
    assert manifest.recovered == (failure not in ("recovery", "slow_recovery"))


def test_publication_denied_when_reader_isolation_fails(tmp_path):
    truth = new_truth("healthy")
    with run.custody(tmp_path, truth.incident_id, new=True) as store:
        def reject(*args):
            raise CaptureError("investigator_isolation_unverified")
        with pytest.raises(CaptureError):
            run._run(LAB, store, truth, LabDouble, reject)
        assert not store.export.exists()


def test_publication_failure_retains_quarantine(harness, tmp_path, monkeypatch):
    def fail(source, target):
        raise OSError("synthetic failure")
    monkeypatch.setattr(run.os, "link", fail)
    with pytest.raises(OSError):
        harness[0]("healthy")
    assert not list((tmp_path / "exports").iterdir())
    manifest = Manifest.model_validate_json(next(tmp_path.glob("private/*/manifest.json")).read_bytes())
    assert manifest.state == "quarantined" and manifest.cleaned and manifest.recovered


def test_publication_never_replaces_concurrent_export(harness, tmp_path, monkeypatch):
    link = os.link
    def conflict(source, target):
        target.write_bytes(b"foreign")
        link(source, target)
    monkeypatch.setattr(run.os, "link", conflict)
    with pytest.raises(FileExistsError):
        harness[0]("healthy")
    export = next((tmp_path / "exports").iterdir())
    assert export.read_bytes() == b"foreign"
    with pytest.raises(CaptureError, match="foreign_export"):
        run.reconcile(LAB, tmp_path, export.stem)
    assert export.read_bytes() == b"foreign"


def test_reject_unknown_target_and_control_metadata():
    for command in ({"action": "get", "service": "localhost"}, {"action": "trace", "trace_id": "../all"},
                    {"action": "read", "path": "/etc/passwd"}, {"action": "metrics", "service": "tempo"}):
        with pytest.raises(ValueError):
            client.target(command)


def test_client_discards_application_body(monkeypatch):
    class Response:
        status = 500
        def read(self, size):
            return CANARY.encode()
    class Connection:
        def __init__(self, host, port, timeout):
            assert (host, port) == ("gateway", 8000)
        def request(self, *args, **kwargs):
            assert kwargs["headers"]["traceparent"].startswith("00-")
        def getresponse(self):
            return Response()
        def close(self):
            pass
    monkeypatch.setattr(client.http.client, "HTTPConnection", Connection)
    result = client.exchange({"action": "get", "service": "gateway", "trace_id": uuid4().hex})
    assert result["status"] == 500 and result["body"] == ""


def test_bounds_and_malformed_telemetry(tmp_path):
    before = sources.counters(metric(5, 1))
    for bad in (metric(1, 2), metric(15, 0), metric(14, 1.1), metric(15, 1.5).replace("GET", "POST")):
        with pytest.raises(CaptureError):
            sources.delta(before, sources.counters(bad))
    for bad in (metric(5, "NaN"), metric(5, "inf"), metric(5, 1) * 2, metric(5.5, 1),
                metric(5, 1).replace('method="GET"', 'method="POST",method="GET"'),
                metric(5, 1) + 'http_request_duration_seconds_count{handler="/orders",method="GET"} 3 junk'):
        with pytest.raises(CaptureError):
            sources.counters(bad)
    with pytest.raises(CaptureError, match="empty"):
        sources.access_log(b"", datetime.now(UTC), datetime.now(UTC))
    store = run.Store(tmp_path, tmp_path / "export")
    for _ in range(10):
        store.record("test", "observed", b"x" * run.RESPONSE_BYTES)
    with pytest.raises(CaptureError, match="overflow"):
        store.record("test", "observed", b"x")


def test_elapsed_time_uses_monotonic_bracket_not_utc_difference(monkeypatch):
    obj = Runtime.__new__(Runtime)
    obj.manifest = type("Manifest", (), {"resources": {"capture": "a" * 64}})()
    start = 1_770_000_000_000_000_000
    reply = dict(outcome="observed", duration_ms=519.66493, start_ns=start, end_ns=start + 515318160)
    obj._call = lambda *args, **kwargs: json.dumps(reply).encode()
    ticks = iter([0, 600_000_000, 0, 500_000_000])
    monkeypatch.setattr(runtime.time, "monotonic_ns", lambda: next(ticks))
    obj.request("get", {}, 7)
    sample = run.RequestSample(trace_id=uuid4().hex, start=sources.timestamp(start),
                               end=sources.timestamp(reply["end_ns"]), duration_ms=reply["duration_ms"], status=200)
    assert sample.duration_ms == reply["duration_ms"]
    with pytest.raises(CaptureError, match="invalid_monotonic_duration"):
        obj.request("get", {}, 7)


def test_orders_finishing_after_client_requires_correlated_body_dispatch():
    start = 1_770_000_000_000_000_000
    end = start + 10_000_000
    sample = run.RequestSample(trace_id=uuid4().hex, status=200, duration_ms=10,
                               start=sources.timestamp(start), end=sources.timestamp(end))
    data = spans(sample.trace_id, start, end, 200)
    client = data["batches"][0]["scopeSpans"][0]["spans"][1]
    client["endTimeUnixNano"] = str(end - 150_000)
    orders = data["batches"][1]["scopeSpans"][0]["spans"]
    with pytest.raises(CaptureError, match="invalid_trace"):
        sources.trace(json.dumps(data), sample)
    send = {"traceId": sample.trace_id, "spanId": "0000000000000005", "parentSpanId": orders[0]["spanId"],
            "kind": "SPAN_KIND_INTERNAL", "startTimeUnixNano": str(end - 200_000),
            "endTimeUnixNano": str(end - 100_000),
            "attributes": [{"key": "asgi.event.type", "value": {"stringValue": "http.response.body"}}]}
    orders.append(send)
    assert sources.trace(json.dumps(data), sample)[0]["orders"] > 0
    send["startTimeUnixNano"] = str(end - 120_000)
    with pytest.raises(CaptureError, match="invalid_trace"):
        sources.trace(json.dumps(data), sample)

    # HTTPX received the headers before the body dispatch. Both ASGI events
    # must belong to their server spans and show the correct response order.
    gateway = data["batches"][0]["scopeSpans"][0]["spans"]
    orders[0]["endTimeUnixNano"] = str(end - 80_000)
    for number, service, offset in ((6, orders, 250_000), (7, gateway, 70_000)):
        service.append({**send, "spanId": f"{number:016x}", "parentSpanId": service[0]["spanId"],
                        "startTimeUnixNano": str(end - offset), "endTimeUnixNano": str(end - offset + 1000),
                        "attributes": [
                            {"key": "asgi.event.type", "value": {"stringValue": "http.response.start"}},
                            {"key": "http.status_code", "value": {"intValue": "200"}},
                        ]})
    assert sources.trace(json.dumps(data), sample)[0]["orders"] > 0
    for row, field, value in ((orders[-1], "parentSpanId", "0000000000000008"),
                              (orders[-1], "startTimeUnixNano", str(end - 130_000)),
                              (gateway[-1], "startTimeUnixNano", str(end - 115_000))):
        original = row[field]
        row[field] = value
        with pytest.raises(CaptureError, match="invalid_trace"):
            sources.trace(json.dumps(data), sample)
        row[field] = original


def test_server_span_can_close_after_response_but_not_after_next_request():
    start = 1_770_000_000_000_000_000
    end = start + 10_000_000
    sample = run.RequestSample(trace_id=uuid4().hex, status=200, duration_ms=10,
                               start=sources.timestamp(start), end=sources.timestamp(end))
    data = spans(sample.trace_id, start, end, 200)
    data["batches"][0]["scopeSpans"][0]["spans"][0]["endTimeUnixNano"] = str(end + 19_000)
    times, observed_end = sources.trace(json.dumps(data), sample, boundary=sources.timestamp(end + 20_000))
    assert observed_end == sources.timestamp(end + 19_000)
    assert times["gateway"] > sample.duration_ms
    with pytest.raises(CaptureError, match="invalid_trace"):
        sources.trace(json.dumps(data), sample, boundary=sources.timestamp(end + 18_000))


@pytest.mark.parametrize("mutation", ["wrong_id", "stale", "wrong_parent", "wrong_status", "unknown_service",
                                     "child_outlives_parent", "fractional_status", "fractional_timestamp"])
def test_trace_requires_matching_request(mutation):
    start = 1_770_000_000_000_000_000
    end = start + 10_000_000
    sample = run.RequestSample(trace_id=uuid4().hex, status=200, duration_ms=10,
                               start=sources.timestamp(start), end=sources.timestamp(end))
    data = spans(sample.trace_id, start, end, 200)
    server = data["batches"][1]["scopeSpans"][0]["spans"][0]
    if mutation == "wrong_id":
        server["traceId"] = uuid4().hex
    elif mutation == "stale":
        server["startTimeUnixNano"] = str(start - 1000)
    elif mutation == "wrong_parent":
        server["parentSpanId"] = "0" * 16
    elif mutation == "wrong_status":
        server["attributes"][2]["value"]["intValue"] = "503"
    elif mutation == "child_outlives_parent":
        data["batches"][0]["scopeSpans"][0]["spans"][1]["endTimeUnixNano"] = str(start + 1000000)
    elif mutation == "fractional_status":
        server["attributes"][2]["value"]["intValue"] = 200.99
    elif mutation == "fractional_timestamp":
        server["endTimeUnixNano"] = float(end - 1000)
    else:
        data["batches"][1]["resource"]["attributes"][0]["value"]["stringValue"] = "other"
    with pytest.raises(CaptureError, match="invalid_trace"):
        sources.trace(json.dumps(data), sample)


@pytest.mark.parametrize("context", ["default", "desktop-linux", "shira-lab-", ""])
def test_refuse_default_engine_before_docker(context):
    with pytest.raises(CaptureError):
        runtime._validate_lab(Lab(context, LAB.engine_id, LAB.production_id, IMAGES))


def test_deny_engine_alias_and_unsafe_endpoint(monkeypatch):
    with pytest.raises(CaptureError):
        runtime._validate_lab(Lab(LAB.context, LAB.production_id, LAB.production_id, IMAGES))
    for endpoint in ("unix:///var/run/docker.sock", "tcp://localhost:2375", "unix:///run/user/1000/../docker.sock"):
        with pytest.raises(CaptureError):
            runtime._socket(endpoint)
    monkeypatch.setenv("DOCKER_HOST", "unix:///var/run/docker.sock")
    with pytest.raises(CaptureError):
        runtime._validate_lab(LAB)


def test_engine_identity_and_rootless_are_required():
    obj = Runtime.__new__(Runtime)
    obj.lab = LAB
    info = {"ID": LAB.engine_id, "OSType": "linux", "SecurityOptions": ["name=rootless"]}
    obj._call = lambda *args: json.dumps(info).encode()
    obj._check_engine()
    for changes in ({"ID": LAB.production_id}, {"ID": "another-id"}, {"SecurityOptions": []}, {"OSType": "windows"}):
        obj._call = lambda *args: json.dumps({**info, **changes}).encode()
        with pytest.raises(CaptureError):
            obj._check_engine()


def config():
    project = "b2" + uuid4().hex
    images = dict(IMAGES, capture=IMAGES["gateway"])
    env = {"B2_PASSWORD": "synthetic"}
    config = json.loads(runtime.COMPOSE.read_text())
    config["name"] = project
    config["networks"]["lab"]["name"] = project + "_lab"
    for name, svc in config["services"].items():
        svc["image"] = "sha256:" + images[name]
        svc["networks"] = {"lab": None}
        svc["environment"] = {k: v.replace("${B2_PASSWORD:?}", env["B2_PASSWORD"])
                              for k, v in svc.get("environment", {}).items()}
        if name in runtime.MOUNTS:
            src, dst = runtime.MOUNTS[name]
            svc["volumes"] = [{"type": "bind", "source": str(src), "target": dst, "read_only": True}]
    return config, project, images, env


@pytest.mark.parametrize("key,value", [
    ("privileged", True), ("network_mode", "host"), ("ports", ["8001:8000"]),
    ("volumes", [{"type": "bind", "source": "/var/run/docker.sock", "target": "/socket"}]),
    ("cap_add", ["SYS_ADMIN"]), ("container_name", "orders"), ("env_file", ".env"),
    ("environment", {"SHIRA_LOKI_URL": "http://localhost:3100"}),
])
def test_reject_unsafe_compose(key, value):
    model, *args = config()
    runtime.validate_config(model, *args)
    model["services"]["orders"][key] = value
    with pytest.raises(CaptureError):
        runtime.validate_config(model, *args)


def test_unsafe_mount_network_and_image():
    for mutate in (
        lambda c: c["networks"]["lab"].update(external=True),
        lambda c: c["networks"]["lab"].update(internal=False),
        lambda c: c["services"]["capture"]["volumes"][0].update(source="/var/run/docker.sock"),
        lambda c: c["services"]["tempo"]["volumes"][0].update(read_only=False),
        lambda c: c["services"]["gateway"].update(image="unverified"),
        lambda c: c["services"]["gateway"].update(entrypoint=["shell"]),
        lambda c: c["networks"]["lab"].update(ipam={"config": [{"subnet": "10.0.0.0/8"}]}),
        lambda c: c.update(volumes={"shared": {"external": True}}),
    ):
        model, *args = config()
        mutate(model)
        with pytest.raises(CaptureError):
            runtime.validate_config(model, *args)


def test_cleanup_checks_ownership_and_never_removes_foreign_resources():
    truth = new_truth("healthy")
    project = "b2" + truth.incident_id
    obj = Runtime.__new__(Runtime)
    owned = {"gateway": "a" * 64, "lab": "b" * 64}
    obj.manifest = Manifest(incident_id=truth.incident_id, project=project, engine_id=LAB.engine_id,
                            resources=owned, state="capturing", creation_started=True)
    obj._check_engine = lambda: None
    obj._discover = lambda: owned.copy()
    gateway = {"HostConfig": {"NetworkMode": project + "_lab"}, "Mounts": [],
               "NetworkSettings": {"Networks": {project + "_lab": {}}}}
    network = {"Containers": {"c" * 64: {}}}
    obj._inspect = lambda kind, rid: gateway if kind == "container" else network
    removed = []
    def remove(*args):
        removed.append(args)
        owned.pop(next(name for name, rid in owned.items() if rid == args[-1]))
    obj._call = remove
    with pytest.raises(CaptureError, match="foreign_network_member"):
        obj.cleanup()
    assert not removed
    network["Containers"] = {}
    gateway["HostConfig"]["PortBindings"] = {"8000/tcp": [{"HostPort": "8000"}]}
    with pytest.raises(CaptureError, match="unsafe_container"):
        obj.cleanup()
    assert not removed
    gateway["HostConfig"].pop("PortBindings")
    obj.cleanup()
    assert removed == [("container", "rm", "-f", "a" * 64), ("network", "rm", "b" * 64)]


def test_crash_reconciliation_requires_matching_engine_and_resource(tmp_path, monkeypatch):
    truth = new_truth("latency")
    m = Manifest(incident_id=truth.incident_id, project="b2" + truth.incident_id, engine_id=LAB.engine_id,
                 images=LAB.images, resources={"orders": "a" * 64}, state="capturing", creation_started=True)
    with run.custody(tmp_path, truth.incident_id, new=True) as store:
        store.save(m)
    calls = []
    def factory(lab, manifest, save):
        obj = Runtime.__new__(Runtime)
        obj.manifest = manifest
        obj.images = IMAGES
        obj._check_engine = lambda: None
        def call(*args):
            if args[1] == "ls":
                return (b"b" * 64) if args[0] == "container" else b""
            calls.append(args)
        obj._call = call
        obj._inspect = lambda kind, rid: {"Config": {"Labels": {
            "com.docker.compose.project": m.project, "com.docker.compose.service": "orders"}}}
        return obj
    monkeypatch.setattr(run, "Runtime", factory)
    with pytest.raises(CaptureError, match="foreign_resource"):
        run.reconcile(LAB, tmp_path, truth.incident_id)
    assert not calls
    monkeypatch.setattr(run, "Runtime", LabDouble)
    run.reconcile(LAB, tmp_path, truth.incident_id)
    recovered = Manifest.model_validate_json((store.private / "manifest.json").read_bytes())
    assert recovered.state == "quarantined" and recovered.cleaned and not recovered.recovered


def test_recorded_ownership_cannot_expand_by_label():
    truth = new_truth("healthy")
    project = "b2" + truth.incident_id
    obj = Runtime.__new__(Runtime)
    obj.manifest = Manifest(incident_id=truth.incident_id, project=project, engine_id=LAB.engine_id,
                            resources={"orders": "a" * 64}, state="capturing", creation_started=True)
    obj.images = IMAGES
    obj._call = lambda *args: b"b" * 64
    obj._inspect = lambda *args: {"Config": {"Labels": {"com.docker.compose.project": project,
                                                         "com.docker.compose.service": "gateway"}},
                                  "Image": "sha256:" + IMAGES["gateway"], "Name": f"/{project}-gateway-1"}
    with pytest.raises(CaptureError, match="foreign_resource"):
        obj._discover()


def test_interrupted_active_run_reconciles_without_publishing(tmp_path, monkeypatch):
    truth = new_truth("http_500")
    manifest = Manifest(incident_id=truth.incident_id, project="b2" + truth.incident_id,
                        engine_id=LAB.engine_id, images=LAB.images, state="capturing", creation_started=True)
    with run.custody(tmp_path, truth.incident_id, new=True) as store:
        store.save(manifest)
        run._atomic(store.private / "truth.json", truth.model_dump_json().encode())
        run._atomic(store.private / "baseline.json", b'{"orders":10,"gateway":10}')
        engine = LabDouble(LAB, manifest, store.save)
        engine.active = {"status": "enabled", "fault_type": "http_500", "fault_id": truth.fault_id}
        monkeypatch.setattr(run, "now", lambda: sources.timestamp(engine.ns))
        monkeypatch.setattr(run, "Runtime", lambda *args: engine)
        monkeypatch.setattr(engine, "can_recover", lambda: True)
    run.reconcile(LAB, tmp_path, truth.incident_id)
    assert engine.cleaned and engine.active is None and not store.export.exists()
    assert engine.count == {"orders": 6, "gateway": 3}
    recovered = Manifest.model_validate_json((store.private / "manifest.json").read_bytes())
    assert recovered.state == "quarantined" and recovered.recovered


def test_custody_rejects_duplicate_ids_and_unsafe_paths(tmp_path):
    incident = uuid4().hex
    with run.custody(tmp_path, incident, new=True):
        with pytest.raises(FileExistsError):
            with run.custody(tmp_path, incident, new=True):
                pass
    with pytest.raises(CaptureError):
        with run.custody(Path.cwd(), incident, new=True):
            pass
    with pytest.raises(CaptureError):
        with run.custody(tmp_path, "../private", new=True):
            pass
