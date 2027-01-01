"""Read-only integrations. Only trusted registration selects endpoints and selectors."""

from dataclasses import dataclass
from datetime import datetime
import json
import logging
import os
from pathlib import Path
import re
from typing import Protocol
from urllib.parse import urlsplit

import httpx

from agent.contracts import _unique
from .contracts import Incident, Integration, Observation, Service, Source, relative
from .projects import read, sources
from .telemetry import Logs, trace_summary, detail
from . import reviewed

# FastMCP enables INFO logging. Avoid logging URLs and selectors on its stdio channel.
logging.getLogger("httpx").setLevel(logging.WARNING)


@dataclass(frozen=True)
class Scope:
    root: Path
    service: Service
    incident: Incident


class Adapter(Protocol):
    source: Source
    kind: str

    def validate(self, config: Integration) -> None: ...
    async def observe(self, scope: Scope, config: Integration) -> Observation: ...


def require_fields(config, required, optional=()):
    fields = config.model_dump(exclude_none=True, exclude={"adapter"}).keys()
    if not set(required) <= fields <= set(required) | set(optional):
        raise ValueError("Unexpected adapter settings")


def endpoint(config, *, health=False):
    require_fields(config, ("url",) if health else ("url", "label"), ("token_env",))
    url = urlsplit(config.url)
    if (url.scheme not in ("http", "https") or url.hostname not in ("127.0.0.1", "::1")
            or not url.port or url.netloc not in (f"{url.hostname}:{url.port}", f"[::1]:{url.port}")
            or config.url != url.geturl() or url.query or url.fragment
            or (not health and url.path) or (health and not re.fullmatch(r"/[a-zA-Z0-9_./-]*", url.path))
            or ".." in url.path or "//" in url.path):
        raise ValueError("Expected a fixed loopback URL")


async def get(config, path="", params=None, *, socket=None):
    headers = {}
    if config.token_env:
        token = os.environ.get(config.token_env, "")
        if not re.fullmatch(r"[A-Za-z0-9._~+/=-]{1,2048}", token):
            raise ValueError("Missing or invalid credential")
        headers["Authorization"] = "Bearer " + token
    transport = httpx.AsyncHTTPTransport(uds=socket, retries=0, trust_env=False)
    async with httpx.AsyncClient(transport=transport, trust_env=False, timeout=3,
                                 follow_redirects=False) as client:
        async with client.stream("GET", (config.url or "http://localhost") + path,
                                 params=params, headers=headers) as response:
            if 300 <= response.status_code < 400:
                raise ValueError("Redirect rejected")
            if not path:
                return response.status_code
            response.raise_for_status()
            data = bytearray()
            async for chunk in response.aiter_raw(chunk_size=8192):
                data.extend(chunk)
                if len(data) > 262144:
                    raise ValueError("Response too large")
            return json.loads(data, object_pairs_hook=_unique, parse_constant=_invalid_number)


def _invalid_number(_):
    raise ValueError("Non-finite JSON number")


def observed(kind, value):
    return Observation(kind=kind, status="observed", value=value)


def empty(kind):
    return Observation(kind=kind, status="empty")


class Health:
    source = "health"
    kind = "http_status"

    def validate(self, config):
        endpoint(config, health=True)

    async def observe(self, scope, config):
        return observed(self.kind, await get(config))


class Prometheus:
    source = "metrics"
    kind = "up"
    validate = staticmethod(endpoint)

    async def observe(self, scope, config):
        window = scope.incident
        result = await get(config, "/api/v1/query", {
            "query": f'up{{job="{config.label}"}}', "time": window.end.timestamp()})
        if result["status"] != "success" or result["data"]["resultType"] != "vector":
            raise ValueError("Unexpected metric response")
        rows = result["data"]["result"]
        if not isinstance(rows, list):
            raise ValueError("Invalid metric vector")
        if not rows:
            return empty(self.kind)
        if len(rows) != 1 or rows[0]["metric"]["job"] != config.label:
            raise ValueError("Ambiguous metric")
        timestamp, value = rows[0]["value"]
        if (type(timestamp) not in (float, int) or not window.start.timestamp() <= timestamp <= window.end.timestamp()
                or value not in ("0", "1")):
            raise ValueError("Invalid sample")
        return observed(self.kind, int(value))


class Loki:
    source = "logs"
    kind = "log_count"
    validate = staticmethod(endpoint)

    async def observe(self, scope, config):
        start, end = (int(t.timestamp() * 1_000_000) * 1000 for t in (scope.incident.start, scope.incident.end))
        result = await get(config, "/loki/api/v1/query_range", {
            "query": f'{{service="{config.label}"}}', "start": start, "end": end, "limit": 50})
        if result["status"] != "success" or result["data"]["resultType"] != "streams":
            raise ValueError("Unexpected log response")
        logs = Logs(scope.incident)
        streams = result["data"]["result"]
        if not isinstance(streams, list) or len(streams) > 50:
            raise ValueError("Invalid streams")
        for stream in streams:
            if stream["stream"]["service"] != config.label:
                raise ValueError("Foreign stream")
            for timestamp, message in stream["values"]:
                if (logs.count >= 50 or not isinstance(message, str) or not re.fullmatch(r"[0-9]{1,20}", timestamp)
                        or not start <= int(timestamp) < end):
                    raise ValueError("Invalid log window")
                logs.add(message, int(timestamp))
        return logs.result()


class Tempo:
    source = "traces"
    kind = "trace_count"
    def validate(self, config):
        endpoint(config.model_copy(update={"trace_details": None}))

    async def observe(self, scope, config):
        window = scope.incident
        result = await get(config, "/api/search", {
            "q": f'{{ resource.service.name = "{config.label}" }}',
            "start": int(window.start.timestamp()), "end": int(window.end.timestamp()), "limit": 20})
        traces = result["traces"]
        if not isinstance(traces, list):
            raise ValueError("Unexpected trace response")
        if len(traces) > 20:
            raise ValueError("Excess traces")
        ids = set()
        summaries = []
        for trace in traces:
            if trace["rootServiceName"] != config.label:
                raise ValueError("Unverified trace root")
            stamp = trace["startTimeUnixNano"]
            if not re.fullmatch(r"[0-9]{1,20}", stamp):
                raise ValueError("Invalid trace time")
            timestamp = int(stamp) / 1e9
            if not window.start.timestamp() <= timestamp <= window.end.timestamp():
                raise ValueError("Foreign trace window")
            trace_id = trace["traceID"]
            if not re.fullmatch(r"[0-9a-f]{16}|[0-9a-f]{32}", trace_id) or trace_id in ids:
                raise ValueError("Invalid trace identity")
            ids.add(trace_id)
            summary = trace_summary(window, trace)
            if config.trace_details and len(ids) <= 3 and summary.failed is not False:
                try:
                    payload = await get(config, "/api/traces/" + trace_id)
                    match = detail(window, trace_id, config.label, payload, root_start_ns=int(stamp))
                    if match:
                        summary = summary.model_copy(update={"failure": match, "failed": True})
                except (httpx.HTTPError, ValueError, TypeError, KeyError, OverflowError):
                    pass
            summaries.append(summary)
        return (Observation(kind=self.kind, status="observed", value=len(ids), traces=tuple(summaries))
                if ids else empty(self.kind))


class LocalLogs:
    source = "logs"
    kind = "log_count"

    def validate(self, config):
        require_fields(config, ("file",))
        relative(config.file)
        if not config.file.endswith(".log") or any(p.startswith(".") for p in config.file.split("/")):
            raise ValueError("Expected a log file")

    async def observe(self, scope, config):
        data = read(scope.root, str(Path(scope.service.directory) / config.file), tail=True)
        logs = Logs(scope.incident)
        for line in data.splitlines()[-200:]:
            try:
                stamp = datetime.fromisoformat(line.split(b" ", 1)[0].decode("ascii"))
            except ValueError:
                continue
            if stamp.tzinfo and scope.incident.start <= stamp <= scope.incident.end:
                logs.add(line.partition(b" ")[2].decode("utf-8", errors="replace"), int(stamp.timestamp() * 1e9))
        return logs.result()


class Process:
    source = "runtime"
    kind = "process_state"

    def validate(self, config):
        require_fields(config, ("pid", "start_ticks"))

    async def observe(self, scope, config):
        proc = Path("/proc") / str(config.pid)
        if proc.stat().st_uid != os.getuid():
            raise ValueError("Foreign process")
        fields = (proc / "stat").read_text().rsplit(")", 1)[1].split()
        if (int(fields[19]) != config.start_ticks
                or (proc / "cwd").resolve(strict=True) != scope.root / scope.service.directory):
            raise ValueError("Process identity mismatch")
        return observed(self.kind, "stopped" if fields[0] in ("T", "t", "Z", "X") else "running")


class Docker:
    source = "runtime"
    kind = "container_state"

    def validate(self, config):
        require_fields(config, ("container",))

    async def observe(self, scope, config):
        data = await get(config, "/containers/" + config.container + "/json", socket="/var/run/docker.sock")
        if data["Id"] != config.container:
            raise ValueError("Container identity mismatch")
        state = data["State"]
        if state["Status"] == "running" and state["Running"] is True:
            return observed(self.kind, "running")
        if state["Status"] == "exited" and state["Running"] is False:
            return observed(self.kind, "stopped")
        return empty(self.kind)


class Code:
    source = "code"
    kind = "source_count"

    def validate(self, config):
        require_fields(config, (), ("ranges",))

    async def observe(self, scope, config):
        return Observation(kind=self.kind, status="observed", value=len(sources(scope.root, scope.service)),
                           excerpts=reviewed.lines(scope, config.ranges or ()))


class Git:
    source = "git"
    kind = "revision"

    def validate(self, config):
        require_fields(config, (), ("diff",))

    async def observe(self, scope, config):
        # Read only the local HEAD and its ref. No hooks, subprocesses or remote access.
        head = read(scope.root, ".git/HEAD", 256).decode("ascii").strip()
        if head.startswith("ref: refs/heads/"):
            ref = relative(head[5:])
            try:
                head = read(scope.root, ".git/" + ref, 256).decode("ascii").strip()
            except FileNotFoundError:
                lines = read(scope.root, ".git/packed-refs", 262144).decode("ascii").splitlines()
                matches = [line.split(" ")[0] for line in lines if line.endswith(" " + ref)]
                if len(matches) != 1:
                    raise ValueError("Unresolved Git reference")
                head = matches[0]
        if not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", head):
            raise ValueError("Invalid Git identity")
        excerpts = await reviewed.diff(scope, config.diff) if config.diff else ()
        return Observation(kind=self.kind, status="observed", value=head, excerpts=excerpts)


class Adapters:
    def __init__(self):
        self._entries: dict[str, Adapter] = {}

    def register(self, name: str, adapter: Adapter):
        if name in self._entries:
            raise ValueError("Duplicate adapter")
        self._entries[name] = adapter

    def get(self, config: Integration) -> Adapter:
        if config.adapter not in self._entries:
            raise ValueError("Unknown adapter")
        adapter = self._entries[config.adapter]
        adapter.validate(config)
        return adapter


def defaults():
    registry = Adapters()
    for name, adapter in (("http", Health()), ("prometheus", Prometheus()), ("loki", Loki()),
                          ("tempo", Tempo()), ("local_logs", LocalLogs()), ("process", Process()),
                          ("docker", Docker()), ("code", Code()), ("git", Git())):
        registry.register(name, adapter)
    return registry
