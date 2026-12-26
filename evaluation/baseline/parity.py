"""B5 parity on the attested lab only. This module has no live model path."""

import argparse
import asyncio
from contextlib import contextmanager
from datetime import datetime, timedelta
import json
from pathlib import Path
import re
import select
import subprocess
import time
from urllib.parse import parse_qsl, urlsplit

from agent.baseline.authorization import authorize_operation
from agent.baseline.collection import Collector, Ledger, ScopedTransport, _plan, _ns
from agent.baseline.contracts import BoundaryError, Incident
from agent.baseline.worker import prepare
from agent.budget import estimate
from evaluation.capture import run
from evaluation.capture.contracts import CaptureError, Manifest, new_truth
from evaluation.capture.runtime import Lab, Runtime
from evaluation.capture.sources import access_log

ROOT = Path(__file__).resolve().parents[2]
IMAGES = {
    "prometheus": "sha256:63805ebb8d2b3920190daf1cb14a60871b16fd38bed42b857a3182bc621f4996",
    "loki": "sha256:c316b7c7589a5eeca843b6926c7446149d18300b79ac8538dc4ae063bc478da2",
}
PROM_CONFIG = """global:
  scrape_interval: 1s
  scrape_timeout: 900ms
scrape_configs:
  - job_name: shira-gateway
    static_configs:
      - targets: ["gateway:8000"]
"""
# The fixed HTTP helper runs in the already verified B2 capture container.
HTTP = """
import http.client,json,sys
host,port,path,payload=json.load(sys.stdin)
client=http.client.HTTPConnection(host,port,timeout=3)
client.request("POST" if payload else "GET",path,body=payload,headers={"Content-Type":"application/json"})
reply=client.getresponse()
body=reply.read(256*1024+1)
if len(body)>256*1024: raise ValueError
print(json.dumps({"status":reply.status,"body":body.decode()}))
client.close()
"""


def _worker_command():
    packages = ROOT / "mcp-servers/health/.venv/lib/python3.14/site-packages"
    args = ["/usr/bin/bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--cap-drop", "ALL",
            "--clearenv", "--proc", "/proc", "--dev", "/dev", "--ro-bind", "/usr/lib", "/usr/lib",
            "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib", "/lib64", "--ro-bind",
            "/usr/bin/python3.14", "/usr/bin/python3.14", "--ro-bind", str(packages), "/packages",
            "--ro-bind", str(Path(__file__).with_name("mcp_worker.py")), "/app/worker.py"]
    for name in ("health", "metrics", "logs", "traces"):
        path = ROOT / "mcp-servers" / name / "server.py"
        if path.resolve() != path:
            raise BoundaryError("Invalid server path")
        args.extend(["--ro-bind", str(path), "/app/" + name + ".py"])
    return args + ["--chdir", "/app", "/usr/bin/python3.14", "-IBS", "-c",
                   "import sys,runpy;sys.path.insert(0,'/packages');runpy.run_path('/app/worker.py',run_name='__main__')"]


def _target(url, source, operation, args):
    parsed = urlsplit(url)
    targets = {"health": ("gateway:8000", "/health"), "metrics": ("prometheus:9090", "/api/v1/query"),
               "logs": ("loki:3100", "/loki/api/v1/query_range"), "traces": ("tempo:3200", "/api/search")}
    authority, path = targets[source]
    if operation == "get_trace_by_id":
        path = "/api/traces/" + args["trace_id"]
    if (parsed.scheme != "http" or parsed.netloc != authority or parsed.path != path or parsed.fragment
            or len(url) > 2048 or bool(parsed.query) != (source != "health" and operation != "get_trace_by_id")):
        raise BoundaryError("Unapproved backend request")
    if parsed.query:
        try:
            pairs = parse_qsl(parsed.query, strict_parsing=True, max_num_fields=5, keep_blank_values=True)
        except ValueError:
            raise BoundaryError("Invalid backend parameters") from None
        start, end = args["start_ns"], args["end_ns"]
        if source == "metrics":
            name = args["query_name"]
            metric = {"request_count": "http_request_duration_seconds_count",
                      "average_request_duration": "http_request_duration_seconds_sum",
                      "http_5xx_rate": "http_requests_total"}[name]
            labels = 'job="shira-gateway",handler="/orders",method="GET"'
            if name == "http_5xx_rate":
                labels += ',status=~"5.."'
            end_ms = end // 1_000_000
            width = end_ms - start // 1_000_000
            expected = {"query": f"{metric}{{{labels}}}[{width}ms]",
                        "time": f"{end_ms // 1000}.{end_ms % 1000:03d}"}
        elif source == "logs":
            expected = {"start": str(start), "end": str(end), "limit": "20", "direction": "forward",
                        "query": '{project="shira",service="gateway"} |= "GET /orders HTTP/"'}
        else:
            expected = {"start": str(start // 10**9), "end": str((end + 10**9 - 1) // 10**9),
                        "limit": "100", "tags": "service.name=gateway http.route=/orders"}
        if len(pairs) != len(expected) or dict(pairs) != expected:
            raise BoundaryError("Unapproved backend query")
    return parsed.hostname, parsed.port, path + ("?" + parsed.query if parsed.query else "")


class Bridge:
    def __init__(self, runtime):
        self.runtime = runtime
        self.process = None
        self.calls = []

    def _read(self):
        if not select.select([self.process.stdout], [], [], 6)[0]:
            raise TimeoutError
        line = self.process.stdout.readline(1024*1024+1)
        if len(line) > 1024*1024 or not line.endswith(b"\n"):
            raise BoundaryError("Invalid worker reply")
        return json.loads(line)

    def _send(self, data):
        self.process.stdin.write(json.dumps(data, allow_nan=False).encode()+b"\n")
        self.process.stdin.flush()

    @contextmanager
    def open(self):
        self.process = subprocess.Popen(_worker_command(), env={}, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=subprocess.DEVNULL)
        try:
            if self._read() != {"ready": True}:
                raise BoundaryError("MCP startup failed")
            yield self
            self._send({"stop": True})
            if self.process.wait(timeout=5):
                raise BoundaryError("MCP shutdown failed")
        finally:
            if self.process.poll() is None:
                self.process.kill()
            self.process.wait()
            self.process.stdin.close()
            self.process.stdout.close()

    def call(self, source, operation, args):
        authorize_operation(source, operation)
        if source == "rag" or len(self.calls) >= 16:
            raise BoundaryError("Denied lab operation")
        self._send({"source": source, "operation": operation, "args": args})
        request = self._read()
        if set(request) != {"get"}:
            raise BoundaryError("Expected an HTTP request")
        target = _target(request["get"], source, operation, args)
        self._send(self.runtime.http(*target))
        result = self._read()
        if set(result) != {"result"}:
            raise BoundaryError("Unexpected backend request")
        raw = json.dumps(result["result"], allow_nan=False).encode()
        self.calls.append((source, operation, args, raw))
        return raw


class TelemetryRuntime(Runtime):
    """Two disposable readers join only the verified internal incident network."""

    def __init__(self, lab, manifest, save):
        super().__init__(lab, manifest, save)
        self.extra = {}
        self.private = save.__self__.private

    def _check_sidecar(self, name, identity):
        data = self._inspect("container", identity)
        host = data["HostConfig"]
        network = self.manifest.project + "_lab"
        if (data["Image"] != IMAGES[name] or data["Name"] != "/" + self.manifest.project + "-" + name
                or data["Config"]["Labels"].get("shira.b5.owner") != self.manifest.incident_id
                or host["NetworkMode"] != network or set(data["NetworkSettings"]["Networks"]) != {network}
                or host.get("Privileged") or host.get("PortBindings") or host.get("CapAdd")
                or host.get("PublishAllPorts") or not host["ReadonlyRootfs"] or host.get("Devices")
                or host.get("PidMode") == "host" or host.get("IpcMode") == "host"
                or host.get("RestartPolicy", {}).get("Name") not in ("", "no", None)):
            raise CaptureError("Unsafe telemetry container")
        mounts = [m for m in data["Mounts"] if m["Type"] != "tmpfs"]
        if name == "loki":
            if mounts:
                raise CaptureError("Unexpected Loki storage")
        elif (len(mounts) != 1 or mounts[0]["RW"] or mounts[0]["Type"] != "bind"
              or mounts[0]["Source"] != str(self.private / "prometheus.yml")
              or mounts[0]["Destination"] != "/etc/prometheus/prometheus.yml"):
            raise CaptureError("Unexpected Prometheus mount")

    def start(self, deadline):
        super().start(deadline)
        config = self.private / "prometheus.yml"
        run._atomic(config, PROM_CONFIG.encode())
        config.chmod(0o444)
        for name, image in IMAGES.items():
            if self._call("image", "inspect", "--format", "{{.Id}}", image).decode().strip() != image:
                raise CaptureError("Unknown telemetry image")
            options = ["--tmpfs", "/loki:uid=10001,gid=10001,size=256m", "--tmpfs", "/tmp:size=64m"]
            command = ["-config.file=/etc/loki/local-config.yaml", "-reporting.enabled=false"]
            if name == "prometheus":
                options = ["--tmpfs", "/prometheus:uid=65534,gid=65534,size=128m",
                           "--mount", f"type=bind,src={config},dst=/etc/prometheus/prometheus.yml,readonly"]
                command = ["--config.file=/etc/prometheus/prometheus.yml", "--storage.tsdb.path=/prometheus"]
            identity = self._call("create", "--pull=never", "--name", self.manifest.project + "-" + name,
                                  "--label", "shira.b5.owner=" + self.manifest.incident_id,
                                  "--network", self.manifest.project + "_lab", "--network-alias", name,
                                  "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges",
                                  *options, image, *command, timeout=10).decode().strip()
            self.extra[name] = identity
            run._atomic(self.private / "telemetry.json", json.dumps(self.extra).encode())
            self._check_sidecar(name, identity)
            self._call("start", identity, timeout=10)
        for name, port, path in (("prometheus", 9090, "/-/ready"), ("loki", 3100, "/ready")):
            while time.monotonic() < deadline:
                if not self._inspect("container", self.extra[name])["State"]["Running"]:
                    raise CaptureError(name + "_stopped")
                try:
                    if self.http(name, port, path)["status"] == 200:
                        break
                except CaptureError:
                    pass
                time.sleep(0.4)
            else:
                raise CaptureError(name + "_not_ready")

    def http(self, host, port, path, payload=None):
        args = json.dumps([host, port, path, payload]).encode()
        return json.loads(self._call("exec", "-i", self.manifest.resources["capture"], "python", "-B", "-c",
                                     HTTP, data=args, timeout=5))

    def cleanup(self):
        self._check_engine()
        for name, identity in reversed(list(self.extra.items())):
            self._check_sidecar(name, identity)
            self._call("container", "rm", "-f", identity)
        super().cleanup()


class ParityCapture(run.Capture):
    def before(self, start, deadline):
        # Collect real health while the window is open, before any workload request.
        scope = Incident(incident_id=self.truth.incident_id, service="gateway", method="GET", route="/orders",
                         alert="review", start=start, end=start+timedelta(seconds=60))
        self.health = self.bridge.call(*next(_plan(scope, True)))
        time.sleep(min(1.6, run._timeout(deadline)))

    def after(self, deadline):
        # One-second scrapes must bracket the workload without using samples outside the window.
        time.sleep(min(1.6, run._timeout(deadline)))

    def ingest(self, incident):
        logs = self.runtime.logs("gateway", incident.start, incident.end, 5)
        access_log(logs, incident.start, incident.end)
        values = []
        for line in logs.decode().splitlines():
            if 'GET /orders ' not in line:
                continue
            stamp, event = line.split(" ", 1)
            whole, fraction = stamp.rstrip("Z").split(".")
            ns = _ns(datetime.fromisoformat(whole+"+00:00")) + int(fraction.ljust(9, "0"))
            values.append([str(ns), event])
        data = json.dumps({"streams": [{"stream": {"project": "shira", "service": "gateway"},
                                        "values": values}]})
        if self.runtime.http("loki", 3100, "/loki/api/v1/push", data)["status"] != 204:
            raise CaptureError("Loki ingestion failed")

    def measure(self):
        with Bridge(self.runtime).open() as bridge:
            self.bridge = bridge
            handoff = super().measure(before_workload=self.before, after_workload=self.after)
            self.ingest(handoff.incident)
            # Tempo lookup can precede search indexing. Wait outside the investigator
            # budget, while the owned stack is still available for recovery.
            time.sleep(15)
            async def dispatch(source, operation, args):
                if source == "health":
                    return self.health
                return bridge.call(source, operation, args)

            ledger = Ledger()
            records = asyncio.run(Collector(handoff.incident, ScopedTransport(dispatch), ledger).collect())
            request = prepare(handoff.incident, records)
            self.compare(handoff, records, ledger, estimate(request))
            return handoff

    def compare(self, handoff, records, ledger, size):
        direct = [r for r in handoff.observations if r.service == "gateway"]
        metric = next(r for r in direct if r.backend == "direct_metrics")
        logs = next(r for r in direct if r.backend == "docker_access_log")
        spans = [r for r in direct if r.backend == "tempo_lookup"]
        actual = {r.facts[0].name: r.facts[0].value for r in records if r.source == "metrics" and r.facts}
        observed = [r for r in records if r.source == "traces"]
        access = next(r for r in records if r.source == "logs")
        health = next(r for r in records if r.source == "health")
        probe = next(r for r in direct if r.backend == "direct_health")
        window = handoff.incident
        tracked = [event["request"]["trace_id"] for event in self.store.events if "request" in event
                   and window.start <= datetime.fromisoformat(event["request"]["start"]) < window.end]
        lookups = [args["trace_id"] for _, op, args, _ in self.bridge.calls if op == "get_trace_by_id"]
        print("Measured", ledger.outcomes, actual, "direct_ms", metric.durations_ms[0],
              "logs", [f.count for f in access.facts], "traces", len(observed), "estimate", size, flush=True)
        if (ledger.attempted != 16 or len(self.bridge.calls) != 16 or lookups != tracked
                or health.facts[0].status != probe.statuses[0]
                or any(r.start > spans[0].start or r.end < spans[-1].end
                       for r in records if r.source == "metrics" and r.facts)
                or actual.get("request_count") != metric.count or len(access.facts) != 1
                or (access.facts[0].status, access.facts[0].count) != (logs.statuses[0], logs.count)
                or len(observed) != len(spans) or abs(actual["average_request_duration"]-metric.durations_ms[0]) > 0.01):
            raise CaptureError("Parity mismatch")
        for actual_trace, expected in zip(observed, spans, strict=True):
            child = next(r for r in handoff.observations if r.service == "orders" and r.provenance == expected.provenance)
            if (len(actual_trace.facts) != 2 or actual_trace.facts[0].status != expected.statuses[0]
                    or actual_trace.facts[1].dependency != "orders"
                    or tuple(f.duration_ms for f in actual_trace.facts) != (expected.durations_ms[0], child.durations_ms[0])
                    or not expected.start <= actual_trace.start < actual_trace.end <= expected.end):
                raise CaptureError("Trace parity mismatch")
        data = json.dumps([r.model_dump(mode="json") for r in records]).encode()
        self.store.record("mcp_evidence", "observed", data)


def execute(lab, root, scenario):
    truth = new_truth(scenario)
    with run.custody(root, truth.incident_id, new=True) as store:
        result = run._run(lab, store, truth, TelemetryRuntime, run.verify_isolation, capture_factory=ParityCapture)
        manifest = Manifest.model_validate_json((store.private / "manifest.json").read_bytes())
        if not manifest.recovered or not manifest.cleaned or manifest.state != "complete":
            raise CaptureError("Unverified cleanup")
        return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lab", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--scenario", choices=("healthy", "http_500", "latency"), required=True)
    args = parser.parse_args()
    lab = Lab(**json.loads(args.lab.read_bytes()))
    execute(lab, args.root, args.scenario)
    print("Recovered and cleaned", args.scenario)


if __name__ == "__main__":
    main()
