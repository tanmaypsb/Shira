"""C1 read-only collection. The broker never accepts caller-supplied targets or trace IDs."""

from dataclasses import dataclass, field
from copy import deepcopy
from datetime import UTC, datetime, timedelta
from hashlib import sha256
import json
import os
import re
from secrets import token_hex
import select
from threading import Event
from time import monotonic
from types import SimpleNamespace
from typing import Literal
from uuid import uuid4

import httpx
from pydantic import Field

from agent.baseline.collection import MAX_REPLY, _json, _logs, _ns, _plan, _rows, _samples, _time
from agent.baseline.contracts import BoundaryError, Incident, Record
from agent.causal.contracts import Bundle, Fact, Reference, new_id
from agent.causal.investigator import View
from agent.contracts import _unique
from evaluation.baseline.parity import Bridge
from evaluation.capture.contracts import CaptureError
from evaluation.capture.sources import _integer
from evaluation.causal import evidence

COLLECTION_SECONDS = 20
_ENDPOINTS = {
    "gateway": (8000, r"/health"),
    "prometheus": (9090, r"/api/v1/query\?.+"),
    "loki": (3100, r"/loki/api/v1/query_range\?.+"),
    "tempo": (3200, r"/api/(?:search\?.+|traces/[0-9a-f]{32})"),
}
_ORDERS_QUERY = '{project="shira",service="orders"} |~ `GET /orders HTTP/|^\\{"event":`'
_LIMIT = 20
_ACCESS = re.compile(r'INFO:\s+(\S+) - "GET /orders HTTP/1\.[01]" ([1-5][0-9]{2}) [A-Za-z ]+')


class Manual(Record):
    """The operator authorizes a recent, single-request window, never an arbitrary lookup."""

    lookback_seconds: int = Field(ge=1, le=45)
    service: Literal["orders"] = "orders"
    method: Literal["GET"] = "GET"
    route: Literal["/orders"] = "/orders"


class Read(Record):
    source: Literal["health", "request_count", "http_5xx_rate", "average_request_duration",
                    "gateway_logs", "trace_search", "trace_lookup", "orders_logs"]
    status: Literal["observed", "empty", "unavailable", "rejected", "insufficient"]


@dataclass
class Collection:
    """Keep the actual scope and safe availability states even when a read fails."""

    scope: Incident
    reads: dict = field(default_factory=dict)
    cancelled: Event = field(default_factory=Event)
    search_count: int | None = None
    gap: str | None = None

    @classmethod
    def begin(cls, trigger):
        end = _now()
        return cls(Incident(incident_id=uuid4().hex, start=end - timedelta(seconds=trigger.lookback_seconds),
                            end=end, service="gateway", method="GET", route="/orders", alert="review"))


def _now():
    return datetime.now(UTC)


class _LocalReads:
    """Serve the existing MCP broker's validated GETs on the published loopback ports."""

    def __init__(self, deadline, cancelled=None):
        self.deadline = deadline
        self.cancelled = cancelled

    def remaining(self):
        seconds = self.deadline - monotonic()
        if seconds <= 0 or self.cancelled is not None and self.cancelled.is_set():
            raise TimeoutError
        return seconds

    def http(self, host, port, path):
        allowed_port, allowed_path = _ENDPOINTS.get(host, (None, ""))
        if port != allowed_port or not re.fullmatch(allowed_path, path):
            raise BoundaryError("Denied endpoint")
        # This entry point services only the MCP worker. Orders reads use
        # the separately constructed query in orders(), never the worker.
        if host == "loki" and httpx.URL("http://localhost" + path).params.get_list("query") != [
                '{project="shira",service="gateway"} |= "GET /orders HTTP/"']:
            raise BoundaryError("Denied MCP log query")
        return self._get(port, path)

    def _get(self, port, path):
        url = f"http://127.0.0.1:{port}{path}"
        try:
            with httpx.Client(trust_env=False, follow_redirects=False, timeout=min(3, self.remaining())) as client:
                with client.stream("GET", url, headers={"Accept-Encoding": "identity"}) as reply:
                    if reply.status_code != 200:
                        return {"status": 503, "body": "{}"}
                    if reply.headers.get("content-encoding", "identity").lower() != "identity":
                        raise BoundaryError("Unexpected encoding")
                    body = bytearray()
                    for chunk in reply.iter_bytes():
                        self.remaining()
                        if len(body) + len(chunk) > MAX_REPLY:
                            raise BoundaryError("Oversized response")
                        body.extend(chunk)
                    _json(bytes(body))
                    return {"status": 200, "body": body.decode()}
        except httpx.RequestError:
            return {"status": 503, "body": "{}"}

    def orders(self, scope):
        # The scoped Logs MCP query is Gateway-only. This separate host read has
        # a fixed selector and the same interval, with no model-supplied arguments.
        scope = Incident.parse(scope)
        if ((scope.service, scope.method, scope.route, scope.alert, scope.observed_status)
                != ("gateway", "GET", "/orders", "review", None)
                or scope.end - scope.start > timedelta(seconds=60)):
            raise BoundaryError("Denied Orders window")
        query = httpx.QueryParams(query=_ORDERS_QUERY, direction="forward", limit=_LIMIT,
                                  start=_ns(scope.start), end=_ns(scope.end))
        result = self._get(3100, "/loki/api/v1/query_range?" + str(query))
        if result["status"] != 200:
            return None
        return result["body"].encode()


class _Broker(Bridge):
    """Use the same networkless FastMCP worker and target checks, with a shared frame deadline."""

    def _send(self, data):
        # A stalled worker must not block on a full pipe past the collection deadline.
        frame = json.dumps(data, allow_nan=False).encode() + b"\n"
        if len(frame) > 1024 * 1024:
            raise BoundaryError("Oversized MCP frame")
        fd = self.process.stdin.fileno()
        os.set_blocking(fd, False)
        pending = memoryview(frame)
        while pending:
            if not select.select([], [fd], [], self.runtime.remaining())[1]:
                raise TimeoutError
            pending = pending[os.write(fd, pending):]

    def _read(self):
        frame = bytearray()
        while not frame.endswith(b"\n"):
            if not select.select([self.process.stdout], [], [], min(6, self.runtime.remaining()))[0]:
                raise TimeoutError
            block = os.read(self.process.stdout.fileno(), 65536)
            if not block or len(frame) + len(block) > 1024 * 1024:
                raise BoundaryError("Invalid MCP frame")
            frame.extend(block)
        # MCP frames include the outer result envelope. The original broker
        # caps that frame at 1 MiB. The evidence parser applies MAX_REPLY too.
        return json.loads(frame, object_pairs_hook=_unique)


def _fetch(bridge, reads, name, call):
    reads[name] = "rejected"
    raw = bridge.call(*call)
    body = _json(raw)
    if call[0] == "health":
        if body["service"] != "gateway" or type(body["healthy"]) is not bool:
            raise BoundaryError("Wrong health response")
        if not body["healthy"]:
            reads[name] = "unavailable"
            return None
    elif body["success"] is False:
        reads[name] = "unavailable"
        return None
    elif body["success"] is not True:
        raise BoundaryError("Invalid MCP response")
    if "start_ns" in call[2] and any(type(body[k]) is not int or body[k] != call[2][k]
                                    for k in ("start_ns", "end_ns")):
        raise BoundaryError("Wrong query interval")
    return body


def _discover(bridge, collection, call):
    reads, scope = collection.reads, collection.scope
    search = _fetch(bridge, reads, "trace_search", call)
    if search is None:
        return None
    if search["service_filter"] != "gateway":
        raise BoundaryError("Wrong search service")
    rows = _rows(search, "traces", call[2]["limit"])
    collection.search_count = len(rows)
    reads["trace_search"] = "empty" if not rows else "insufficient"
    candidates = {}
    for row in rows:
        trace_id = row["trace_id"]
        stamp = row["start_time_unix_nano"]
        if (not re.fullmatch(r"[0-9a-f]{32}", trace_id) or trace_id == "0" * 32 or trace_id in candidates
                or not _ns(scope.start) <= int(stamp) < _ns(scope.end)
                or not (row["root_service"] == "gateway" or (
                    row["root_service"] == "<root span not yet received>" and row.get("root_operation") is None))):
            raise BoundaryError("Invalid search candidate")
        candidates[trace_id] = _time(stamp)
    if len(candidates) != 1:
        return None
    trace_id, start = candidates.popitem()
    reads["trace_search"] = "observed"
    call = ("traces", "get_trace_by_id", {"trace_id": trace_id})
    body = _fetch(bridge, reads, "trace_lookup", call)
    if body is None:
        return None
    if (body["trace_id"] != trace_id or type(body["batches"]) is not list
            or type(body["batch_count"]) is not int or body["batch_count"] != len(body["batches"])):
        raise BoundaryError("Invalid trace envelope")
    if not body["batches"]:
        reads["trace_lookup"] = "empty"
        return None
    return body, start


def _orders_lines(raw, scope):
    """Only scoped Orders records can corroborate a trace. Keep raw lines local."""
    body = _json(raw)
    if body["status"] != "success" or body["data"]["resultType"] != "streams":
        raise BoundaryError("Invalid log response")
    lines = []
    if type(body["data"]["result"]) is not list:
        raise BoundaryError("Invalid log streams")
    for stream in body["data"]["result"]:
        labels = stream["stream"]
        if labels["project"] != "shira" or labels["service"] != "orders":
            raise BoundaryError("Wrong log stream")
        if type(stream["values"]) is not list:
            raise BoundaryError("Invalid log records")
        for item in stream["values"]:
            if type(item) is not list or len(item) != 2 or len(lines) >= _LIMIT - 1:
                raise BoundaryError("Malformed or potentially truncated log window")
            stamp, line = item
            when = _time(stamp)
            if (not _ns(scope.start) <= int(stamp) < _ns(scope.end)
                    or type(line) is not str or len(line) >= 4000 or "\n" in line or "\r" in line):
                raise BoundaryError("Invalid Orders log")
            if not _ACCESS.fullmatch(line) and not line.startswith('{"event":'):
                raise BoundaryError("Unexpected Orders record")
            lines.append(f"{when.isoformat()} {line}")
    return "\n".join(lines).encode()


def _operational_trace(trace):
    """Normalize only the published Gateway's loopback authority for the lab HTTP validator."""
    checked = deepcopy(trace)
    for batch in checked["batches"]:
        if evidence._attributes(batch["resource"])["service.name"]["stringValue"] != "gateway":
            continue
        for group in batch["scopeSpans"]:
            for span in group["spans"]:
                if span["kind"] not in (2, "SPAN_KIND_SERVER"):
                    continue
                for attr in span["attributes"]:
                    if (attr["key"] in ("http.url", "url.full")
                            and attr["value"] == {"stringValue": "http://127.0.0.1:8000/orders"}):
                        attr["value"]["stringValue"] = "http://gateway:8000/orders"
    return checked


def _check_operations(spans, server, status):
    """Named operation spans cannot contradict the HTTP result or each other."""
    previous = spans[server][3]
    failed = False
    for name in ("orders.checkout", "orders.read", "orders.serialization"):
        matches = [s for s in spans.values() if s[6].get("name") == name]
        if not matches:
            continue
        if len(matches) != 1:
            raise BoundaryError("Repeated operation")
        service, kind, parent, start, end, attrs, span = matches[0]
        code = span["status"]["code"]
        if (failed or service != "orders" or kind not in (1, "SPAN_KIND_INTERNAL") or parent != server
                or not previous <= start < end <= spans[server][4]
                or type(code) not in (int, str) or code not in (1, 2, "STATUS_CODE_OK", "STATUS_CODE_ERROR")
                or status == 200 and code not in (1, "STATUS_CODE_OK")
                or any(key.startswith("http.") for key in attrs)):
            raise BoundaryError("Contradictory operation")
        previous = end
        failed = code in (2, "STATUS_CODE_ERROR")


def _view(collection, trace, start, gateway_logs, local):
    """Join a single discovered request, without manufacturing a capture receipt or a client duration."""
    scope, reads = collection.scope, collection.reads
    boundary = SimpleNamespace(trace_id=trace["trace_id"], start=scope.start, end=scope.end)
    checked = _operational_trace(trace)
    spans = evidence._spans(checked, boundary, scope.end)
    servers = [s for s in spans.values() if s[1] in (2, "SPAN_KIND_SERVER")]
    if len(servers) < 2:
        reads["trace_lookup"] = "insufficient"
        collection.gap = "http_chain"
        return None
    gateway, = (s for s in servers if s[0] == "gateway")
    attrs = gateway[5]
    status = _integer(attrs.get("http.response.status_code", attrs.get("http.status_code"))["intValue"])
    if status not in (200, 500):
        reads["trace_lookup"] = "insufficient"
        collection.gap = "unsupported_status"
        return None
    server = evidence._chain(spans, start, status)
    _check_operations(spans, server, status)
    operations = evidence._operations(spans, server)
    peers = evidence._peers(spans)
    # A search window may contain unrelated traffic. Never combine observations across requests.
    sample = SimpleNamespace(trace_id=trace["trace_id"], start=start, end=gateway[4], status=status)
    end = min(scope.end, sample.end + timedelta(milliseconds=500))
    if gateway_logs:
        if len(gateway_logs) != 1:
            raise BoundaryError("Ambiguous Gateway responses")
        row = gateway_logs[0]
        match = _ACCESS.fullmatch(row["line"])
        if (not match or match[1] != peers["gateway"] or not _ns(start) <= int(row["timestamp_ns"]) < _ns(end)
                or int(match[2]) != status):
            raise BoundaryError("Unrelated Gateway response")
    try:
        evidence.trace_scope(checked, sample, end, start)
        complete = True
    except CaptureError as exc:
        if exc.outcome != "empty":
            raise
        complete = False
    reads["trace_lookup"] = "observed" if complete else "insufficient"
    if status == 200:
        if not complete:
            collection.gap = "checkout" if "read_ok" in operations else "read"
            return None
        return View(incident_id=scope.incident_id, reference_id=new_id(),
                    evidence=Reference(gateway_status=200, orders_status=200, operation="postgres_read",
                                       result="read_ok", http_status=None))
    reads["orders_logs"] = "rejected"
    orders_raw = local.orders(scope)
    if orders_raw is None:
        reads["orders_logs"] = "unavailable"
        collection.gap = "orders_access"
        return None
    lines = _orders_lines(orders_raw, scope)
    try:
        access = evidence.access_record(lines, sample, end, peers["orders"])
    except CaptureError as exc:
        if exc.outcome != "empty":
            raise
        reads["orders_logs"] = "empty" if not lines else "insufficient"
        collection.gap = "orders_access"
        return None
    if access[0] < spans[server][3] or access[0] + timedelta(microseconds=1) > end:
        raise BoundaryError("Unrelated Orders response")
    reads["orders_logs"] = "observed"
    incident = Incident(incident_id=scope.incident_id, start=scope.start, end=scope.end, service="orders",
                        route="/orders", method="GET", alert="http_error", observed_status=500)
    group = "g_" + token_hex(8)
    facts = []

    def add(source, result, start, end, data, identity):
        facts.append(Fact(incident_id=scope.incident_id, group=group, evidence_id=new_id(), source=source,
                          result=result, http_status=status if result == "response" else None,
                          start=start, end=end, source_sha256=sha256(data).hexdigest(),
                          provenance=sha256(identity.encode()).hexdigest()))

    add("orders_access", "response", access[0], access[0] + timedelta(microseconds=1), orders_raw, access[1])
    # An absent structured event leaves a valid symptom. A present but
    # contradictory event must fail closed rather than be discarded.
    matched_event = False
    for line in lines.splitlines():
        stamp, _, text = line.partition(b" ")
        if not text.startswith(b'{"event":'):
            continue
        event = _json(text)
        if (set(event) != {"event", "trace", "span", "time_ns"}
                or event["event"] not in ("connection_error", "exception")
                or not re.fullmatch(r"[0-9a-f]{32}", event["trace"])
                or not re.fullmatch(r"[0-9a-f]{16}", event["span"])
                or type(event["time_ns"]) is not int
                or not _ns(scope.start) <= event["time_ns"] < _ns(scope.end)):
            raise BoundaryError("Invalid Orders event")
        if event["trace"] == sample.trace_id:
            if (matched_event or not start <= datetime.fromisoformat(stamp.decode()) < end
                    or operations.get(event["event"]) != event["span"]):
                raise BoundaryError("Ambiguous or stale Orders event")
            matched_event = True
    if complete and matched_event:
        _, events = evidence._log_events(lines, sample, end, operations, peers["orders"])
        trace_bytes = json.dumps(trace, allow_nan=False).encode()
        for result, sid in operations.items():
            add("mcp_trace", result, *spans[sid][3:5], trace_bytes, sample.trace_id + sid)
        for result, (when, line) in events.items():
            add("orders_event", result, when, when + timedelta(microseconds=1), orders_raw, line)
    return View(incident_id=scope.incident_id, reference_id=None,
                evidence=Bundle(incident=incident, facts=tuple(facts)))


def collect(collection, deadline):
    """The live probe closes the recent window before any historical queries are dispatched."""
    reads = collection.reads
    started = collection.scope.end
    local = _LocalReads(deadline, collection.cancelled)
    local.remaining()
    with _Broker(local).open() as bridge:
        probe = ("health", "check_service_health", {"service": "gateway", "timed": True})
        health = _fetch(bridge, reads, "health", probe)
        end = _now()
        if not started <= end <= started + timedelta(seconds=15):
            raise TimeoutError
        if health is not None:
            if (health["status_code"] != 200 or type(health["status_code"]) is not int
                    or not all(type(health[k]) is int for k in ("start_ns", "end_ns"))
                    or not _ns(started) <= health["start_ns"] < health["end_ns"] <= _ns(end)):
                raise BoundaryError("Invalid health timing")
            reads["health"] = "observed"
        scope = collection.scope = Incident.parse(collection.scope.model_copy(update={"end": end}))
        plan = list(_plan(scope, True))
        for call in plan[1:4]:
            name = call[2]["query_name"]
            body = _fetch(bridge, reads, name, call)
            if body is not None:
                pair = _samples(scope, body, call[2])
                reads[name] = "observed" if pair else "insufficient" if body["results"] else "empty"
        body = _fetch(bridge, reads, "gateway_logs", plan[4])
        gateway_logs = ()
        if body:
            _logs(scope, body, plan[4][2])
            gateway_logs = body["results"]
            reads["gateway_logs"] = "observed" if gateway_logs else "empty"
        found = _discover(bridge, collection, plan[5])
        if found is None:
            return None
        reads["trace_lookup"] = "rejected"
        view = _view(collection, *found, gateway_logs, local)
        local.remaining()
        return view
