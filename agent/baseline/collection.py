"""Trusted evidence broker. Only sealed facts cross into the isolated investigator."""

from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from hashlib import sha256
import json
import re
from types import SimpleNamespace
from typing import Awaitable, Callable, Literal

from evaluation.capture.contracts import Handoff
from evaluation.capture.sources import _id, trace
from ..contracts import _unique
from .authorization import DIRECT, authorize, authorize_operation
from .contracts import BoundaryError, Evidence, Health, Incident, Log, Metric, Observation, Span

MAX_CALLS = 16
MAX_REPLY = 256 * 1024
METRICS = ("request_count", "http_5xx_rate", "average_request_duration")
Transport = Callable[[str, str, dict], Awaitable[bytes]]


@dataclass(frozen=True, repr=False)
class ScopedTransport:
    """The bounded Gateway workload uses explicit MCP windows, never relative lookbacks."""
    dispatch: Transport

    async def __call__(self, source, operation, args):
        return await self.dispatch(source, operation, args)


@dataclass(frozen=True, repr=False)
class CaptureInput:
    """The trusted evaluator pins these values before passing the single export."""

    data: bytes
    sha256: str


@dataclass(frozen=True, repr=False)
class MCPInput:
    """One pinned handoff of sealed records from the isolated MCP collection."""

    data: bytes
    sha256: str


@dataclass(frozen=True, repr=False)
class PilotInput:
    """A frozen view of a complete MCP capture, bound to the exact disclosed request."""
    capture: MCPInput
    view: Literal["complete", "health", "metrics"]
    request_sha256: str
    reservation: int


@dataclass
class Ledger:
    attempted: int = 0
    successful: int = 0
    outcomes: list[str] = field(default_factory=list)
    # Only local citation mappings, never a model input.
    citations: dict[str, tuple[str, ...]] = field(default_factory=dict)

    def begin(self):
        if self.attempted >= MAX_CALLS:
            raise BoundaryError("Collection limit exceeded")
        self.attempted += 1
        self.outcomes.append("failed")

    def finish(self, status):
        self.outcomes[-1] = status
        self.successful += int(status == "observed")


def _json(data: bytes):
    if type(data) is not bytes or not 0 < len(data) <= MAX_REPLY:
        raise BoundaryError("Invalid response size")
    obj = json.loads(data.decode(), object_pairs_hook=_unique)
    if type(obj) is not dict:
        raise BoundaryError("Invalid response")
    json.dumps(obj, allow_nan=False)
    return obj


def from_capture(incident: Incident, capture: CaptureInput, ledger: Ledger) -> tuple[Evidence, ...]:
    """One scoped handoff read. A trace pair retains both original IDs in the local map."""
    ledger.begin()
    ledger.finish("rejected")
    if (type(capture) is not CaptureInput or type(capture.data) is not bytes
            or len(capture.data) > MAX_REPLY or type(capture.sha256) is not str
            or sha256(capture.data).hexdigest() != capture.sha256):
        raise BoundaryError("Invalid capture digest")
    _json(capture.data)
    handoff = Handoff.model_validate_json(capture.data, strict=True)
    if handoff.incident != incident:
        raise BoundaryError("Wrong capture incident")
    records = []
    dependencies = {r.provenance: r for r in handoff.observations
                    if r.service == "orders" and r.backend == "tempo_lookup"}
    for row in handoff.observations:
        if row.service != incident.service:
            continue
        source = DIRECT[row.backend]
        refs = (row.evidence_id,)
        scope = {}
        if source == "health":
            facts = (Health(status=row.statuses[0], healthy=True),)
        elif source == "metrics":
            facts = (Metric(name="request_count", value=row.count),
                     Metric(name="average_request_duration", value=row.durations_ms[0]))
        else:
            scope = dict(method=incident.method, route=incident.route)
            if source == "logs":
                if len(set(row.statuses)) != 1:
                    raise BoundaryError("Mixed workload")
                facts = (Log(status=row.statuses[0], count=row.count),)
            else:
                child = dependencies[row.provenance]
                refs += (child.evidence_id,)
                facts = (Span(status=row.statuses[0], duration_ms=row.durations_ms[0]),
                         Span(status=child.statuses[0], duration_ms=child.durations_ms[0], dependency="orders"))
        records.append(Observation(incident_id=incident.incident_id, service=row.service, source=source,
                                   operation=row.backend, evidence_id=row.evidence_id, provenance=row.provenance,
                                   start=row.start, end=row.end, status="observed", facts=facts, **scope).seal())
        ledger.citations[row.evidence_id] = refs
    result = authorize(incident, tuple(records))
    ledger.finish("observed")
    return result


def _ns(value):
    return (value - datetime(1970, 1, 1, tzinfo=UTC)) // timedelta(microseconds=1) * 1000


def from_mcp(incident: Incident, capture: MCPInput, ledger: Ledger) -> tuple[Evidence, ...]:
    """Revalidate the completed workload; the evaluator authenticates the digest independently."""
    ledger.begin()
    ledger.finish("rejected")
    if (type(capture) is not MCPInput or type(capture.data) is not bytes or len(capture.data) > MAX_REPLY
            or sha256(capture.data).hexdigest() != capture.sha256):
        raise BoundaryError("Invalid MCP handoff")
    rows = json.loads(capture.data.decode(), object_pairs_hook=_unique)
    if type(rows) is not list or len(rows) != 15:
        raise BoundaryError("Incomplete MCP handoff")
    records = authorize(incident, tuple(Evidence.model_validate_json(json.dumps(row, allow_nan=False), strict=True)
                                        for row in rows))
    plan = tuple(_plan(incident, True))
    operations = [op for _, op, _ in plan[:-1]] + ["get_trace_by_id"] * 10
    if ([r.operation for r in records] != operations or len({r.provenance for r in records}) != 15
            or any(r.route != incident.route for r in records[1:])
            or any(r.status != "observed" for i, r in enumerate(records) if i != 2)):
        raise BoundaryError("Invalid MCP workload")
    health, count, errors, duration, logs, *traces = records
    if (count.facts[0].name != "request_count" or count.facts[0].value != 10
            or duration.facts[0].name != "average_request_duration" or duration.facts[0].value <= 0
            or (count.start, count.end) != (duration.start, duration.end)
            or (errors.status != "empty" and (errors.status != "observed" or errors.facts[0].name != "http_5xx_rate"))
            or len(logs.facts) != 1 or logs.facts[0].count != 10 or logs.facts[0].status not in (200, 500)
            or logs.facts[0].event or logs.facts[0].correlation
            or (logs.start, logs.end) != (incident.start, incident.end)):
        raise BoundaryError("Invalid MCP measurements")
    previous = max(health.end, count.start)
    for row in traces:
        if (not previous <= row.start < row.end <= count.end
                or tuple(f.dependency for f in row.facts) != (None, "orders")
                or row.facts[1].duration_ms > row.facts[0].duration_ms
                or any(f.status != logs.facts[0].status or f.event or f.correlation for f in row.facts)):
            raise BoundaryError("Uncorrelated MCP traces")
        previous = row.end
    ledger.citations.update({r.evidence_id: (r.evidence_id,) for r in records})
    ledger.finish("observed")
    return records


def pilot_view(records: tuple[Evidence, ...], view: str) -> tuple[Evidence, ...]:
    if view == "health":
        return records[:1]
    if view == "metrics":
        return records[:4]
    if view != "complete":
        raise BoundaryError("Unknown pilot view")
    return records


def from_pilot(incident: Incident, source: PilotInput, ledger: Ledger) -> tuple[Evidence, ...]:
    # Validate the entire handoff first. Withheld records must also disappear from citations.
    records = pilot_view(from_mcp(incident, source.capture, ledger), source.view)
    ledger.citations = {r.evidence_id: (r.evidence_id,) for r in records}
    return records


def _plan(incident: Incident, scoped=False):
    if scoped:
        if ((incident.service, incident.method, incident.route, incident.alert, incident.observed_status)
                != ("gateway", "GET", "/orders", "review", None)
                or incident.end - incident.start > timedelta(seconds=60)):
            raise BoundaryError("Unapproved scoped workload")
        window = dict(service="gateway", start_ns=_ns(incident.start), end_ns=_ns(incident.end))
        yield "health", "check_service_health", dict(service="gateway", timed=True)
        for name in METRICS:
            yield "metrics", "query_shira_metrics", dict(**window, query_name=name)
        yield "logs", "query_shira_logs", dict(**window, query_name="orders_access", limit=20)
        yield "traces", "search_traces", dict(**window, limit=10)
        return
    service = incident.service
    yield "health", "check_service_health", dict(service=service)
    for name in METRICS:
        yield "metrics", "query_shira_metrics", dict(service=service, query_name=name)
    minutes = -((incident.start - incident.end) // timedelta(minutes=1))
    if incident.route:
        yield "logs", "query_shira_logs", dict(service=service, query_name="http_5xx", limit=20,
                                               range_minutes=minutes)
        yield "traces", "search_traces", dict(service=service, limit=10, range_minutes=minutes)


def _time(value):
    if type(value) is not str or not re.fullmatch(r"[0-9]{1,19}", value):
        raise BoundaryError("Invalid timestamp")
    ns = int(value)
    return datetime.fromtimestamp(ns // 10**9, UTC) + timedelta(microseconds=ns // 1000 % 10**6)


def _rows(body, key, maximum):
    rows = body[key]
    if (type(rows) is not list or len(rows) > maximum or type(body["result_count"]) is not int
            or body["result_count"] != len(rows)):
        raise BoundaryError("Invalid result count")
    return rows


def _samples(incident, body, args):
    """Use actual counter endpoints. A newly appearing error series lacks a baseline."""
    name = args["query_name"]
    if (body["service"] != incident.service or body["query_name"] != name or body["result_type"] != "matrix"):
        raise BoundaryError("Invalid metric scope")
    rows = _rows(body, "results", 1)
    if not rows:
        return ()
    row = rows[0]
    metric = row["metric"]
    expected = {"request_count": "http_request_duration_seconds_count",
                "average_request_duration": "http_request_duration_seconds_sum",
                "http_5xx_rate": "http_requests_total"}[name]
    if (metric.get("__name__") != expected or metric.get("job") != "shira-gateway"
            or metric.get("handler") != "/orders" or metric.get("method") != "GET"
            or metric.get("instance") != "gateway:8000"
            or (name == "http_5xx_rate" and not re.fullmatch("5..", metric.get("status", "")))):
        raise BoundaryError("Invalid metric labels")
    samples = row["values"]
    if type(samples) is not list or not 1 <= len(samples) <= 100:
        raise BoundaryError("Invalid sample count")
    times, values = [], []
    for stamp, value in samples:
        if (type(stamp) not in (int, float) or type(value) is not str
                or not re.fullmatch(r"[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?", value)):
            raise BoundaryError("Invalid counter")
        instant = datetime.fromtimestamp(stamp, UTC)
        number = float(value)
        if (not incident.start <= instant <= incident.end or not 0 <= number < 2**53
                or (name != "average_request_duration" and not number.is_integer())
                or (times and (instant <= times[-1] or number < values[-1]))):
            raise BoundaryError("Invalid counter series")
        times.append(instant)
        values.append(number)
    if len(times) < 2 or times[0] - incident.start > timedelta(seconds=1.5):
        return ()
    delta = values[-1] - values[0]
    return delta, times[0], times[-1]


def _metric(incident, body, args):
    if (body["service"] != incident.service or body["query_name"] != args["query_name"]
            or body["result_type"] != "vector"):
        raise BoundaryError("Invalid metric scope")
    rows = _rows(body, "results", 1)
    if not rows:
        return ()
    row = rows[0]
    stamp, value = row["value"]
    if (row["metric"] != {"job": "shira-" + incident.service} or type(stamp) not in (int, float)
            or type(value) is not str or not re.fullmatch(r"[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?", value)):
        raise BoundaryError("Invalid metric")
    end = datetime.fromtimestamp(stamp, UTC)
    start = end - timedelta(minutes=5)
    amount = float(value) * (1000 if args["query_name"] == "average_request_duration" else 1)
    return (Metric(name=args["query_name"], value=amount),), start, end


def _logs(incident, body, args):
    if (body["service"] != incident.service or body["query_name"] != args["query_name"]
            or ("range_minutes" in args and body["range_minutes"] != args["range_minutes"])):
        raise BoundaryError("Invalid log scope")
    counts = Counter()
    seen = set()
    for row in _rows(body, "results", args["limit"]):
        line = row["line"]
        if (row["service"] != incident.service or not incident.start <= _time(row["timestamp_ns"]) < incident.end
                or type(line) is not str or len(line) >= 4000):
            raise BoundaryError("Invalid log")
        if row["timestamp_ns"] in seen:
            raise BoundaryError("Duplicate log timestamp")
        seen.add(row["timestamp_ns"])
        # Only a complete access line is a status observation. Free text is never a fact.
        pattern = r'INFO:\s+\S+ - "(GET|POST) (\S+) HTTP/1\.[01]" ([1-5][0-9]{2}) [A-Za-z ]+'
        match = re.fullmatch(pattern, line)
        if not match or match.groups()[:2] != (incident.method, incident.route):
            raise BoundaryError("Unscoped log")
        if args["query_name"] == "http_5xx" and not match[3].startswith("5"):
            raise BoundaryError("Unexpected log status")
        counts[int(match[3])] += 1
    return tuple(Log(status=status, count=count) for status, count in sorted(counts.items()))


def _lookup(incident, body, trace_id, search_start, scoped=False):
    if (body["trace_id"] != trace_id or type(body["batches"]) is not list
            or type(body["batch_count"]) is not int or len(body["batches"]) != body["batch_count"]):
        raise BoundaryError("Invalid trace response")
    if not body["batches"]:
        return ()
    matches = []
    seen = set()
    for batch in body["batches"]:
        def attributes(obj):
            pairs = obj["attributes"]
            values = {pair["key"]: pair["value"] for pair in pairs}
            if len(values) != len(pairs):
                raise BoundaryError("Ambiguous attributes")
            return values

        service = attributes(batch["resource"])["service.name"]["stringValue"]
        for scope in batch["scopeSpans"]:
            for span in scope["spans"]:
                sid = _id(span["spanId"], 8)
                start, end = _time(span["startTimeUnixNano"]), _time(span["endTimeUnixNano"])
                if (_id(span["traceId"], 16) != trace_id
                        or sid in seen or len(seen) >= 100 or not incident.start <= start < end <= incident.end):
                    raise BoundaryError("Unscoped trace")
                seen.add(sid)
                if type(span["kind"]) not in (int, str):
                    raise BoundaryError("Invalid span kind")
                if service != incident.service or span["kind"] not in (2, "SPAN_KIND_SERVER"):
                    continue
                attrs = attributes(span)
                method = attrs.get("http.request.method", attrs.get("http.method"))
                status = attrs.get("http.response.status_code", attrs.get("http.status_code"))
                if (method["stringValue"] != incident.method or attrs["http.route"]["stringValue"] != incident.route
                        or start != search_start or not re.fullmatch(r"[1-5][0-9]{2}", status["intValue"])):
                    raise BoundaryError("Unscoped server span")
                matches.append((Span(status=int(status["intValue"]), duration_ms=(end-start).total_seconds()*1000),
                                start, end))
    if len(matches) != 1:
        raise BoundaryError("Ambiguous service span")
    fact, start, end = matches[0]
    if scoped:
        # Reuse the paired server/client chain checks on the MCP lookup itself.
        sample = SimpleNamespace(start=start, end=end, trace_id=trace_id, status=fact.status)
        times, _ = trace(json.dumps({"batches": body["batches"]}), sample)
        return (fact, Span(status=fact.status, duration_ms=times["orders"], dependency="orders")), start, end
    return (fact,), start, end


class Collector:
    """One per incident. The transport is trusted wiring, never a caller-supplied tool registry."""

    def __init__(self, incident: Incident, transport: Transport, ledger: Ledger):
        self.incident = Incident.parse(incident)
        self.transport = transport
        self.ledger = ledger
        self.scoped = type(transport) is ScopedTransport
        self._count = None
        self._traces = {}
        self._records = []

    async def _dispatch(self, source, operation, args):
        authorize_operation(source, operation)
        if type(args) is not dict or any(
                type(k) is not str or (v is not True if k == "timed" else type(v) not in (str, int))
                for k, v in args.items()):
            raise BoundaryError("Invalid arguments")
        if operation == "get_trace_by_id":
            if set(args) != {"trace_id"} or args["trace_id"] not in self._traces:
                raise BoundaryError("Unbound trace")
            search_start = self._traces.pop(args["trace_id"])
        elif (source, operation, args) not in _plan(self.incident, self.scoped):
            raise BoundaryError("Denied dispatch")
        self.ledger.begin()
        started = datetime.now(UTC)
        try:
            raw = await self.transport(source, operation, dict(args))
            if raw is None:
                self.ledger.finish("rejected")
                raise BoundaryError("Missing transport envelope")
        except BoundaryError:
            raise
        except TimeoutError:
            self.ledger.finish("unavailable")
            raise
        except Exception:
            raw = None
        finished = datetime.now(UTC)
        status, facts = "failed", ()
        start, end = self.incident.start, self.incident.end
        if raw is not None:
            self.ledger.finish("rejected")
            body = _json(raw)
            if "start_ns" in args and body.get("success") is True:
                if any(type(body.get(k)) is not int or body[k] != args[k] for k in ("start_ns", "end_ns")):
                    raise BoundaryError("Mismatched MCP bounds")
            if operation == "check_service_health":
                if body["service"] != self.incident.service or type(body["healthy"]) is not bool:
                    raise BoundaryError("Invalid health response")
                if "status_code" in body:
                    facts = (Health(status=body["status_code"], healthy=body["healthy"]),)
                    start, end = started, finished
                    if self.scoped:
                        if any(type(body[k]) is not int for k in ("start_ns", "end_ns")):
                            raise BoundaryError("Invalid health timestamps")
                        start, end = (_time(str(body[k])) for k in ("start_ns", "end_ns"))
                elif body["healthy"] or "error" not in body:
                    raise BoundaryError("Invalid health response")
                else:
                    status = "unavailable"
            elif body["success"] is False:
                status = "unavailable"
            elif body["success"] is not True:
                raise BoundaryError("Invalid response")
            elif source == "metrics":
                if self.scoped:
                    samples = _samples(self.incident, body, args)
                    metric = ()
                    if samples:
                        amount, start, end = samples
                        name = args["query_name"]
                        if name == "request_count":
                            self._count = samples
                        elif name == "average_request_duration":
                            if not self._count or self._count[1:] != (start, end) or not self._count[0]:
                                raise BoundaryError("Unpaired counter samples")
                            amount = amount * 1000 / self._count[0]
                        else:
                            amount /= (end - start).total_seconds()
                        metric = (Metric(name=name, value=amount),), start, end
                else:
                    metric = _metric(self.incident, body, args)
                if metric:
                    facts, start, end = metric
            elif source == "logs":
                facts = _logs(self.incident, body, args)
            elif operation == "search_traces":
                if (body["service_filter"] != self.incident.service
                        or ("range_minutes" in args and body["range_minutes"] != args["range_minutes"])):
                    raise BoundaryError("Unscoped search")
                for row in _rows(body, "traces", args["limit"]):
                    tid = row["trace_id"]
                    when = _time(row["start_time_unix_nano"])
                    missing_root = (self.scoped and row["root_service"] == "<root span not yet received>"
                                    and row.get("root_operation") is None)
                    if (not re.fullmatch(r"[0-9a-f]{32}", tid) or tid == "0"*32 or tid in self._traces
                            or (row["root_service"] != self.incident.service and not missing_root)
                            or not start <= when < end):
                        raise BoundaryError("Unscoped search result")
                    self._traces[tid] = when
                # Search results authorize lookups only. They cannot establish route or HTTP status.
                if self._traces:
                    self.ledger.finish("observed")
                    return
            else:
                result = _lookup(self.incident, body, args["trace_id"], search_start, self.scoped)
                if result:
                    facts, start, end = result
            if status != "unavailable":
                status = "observed" if facts else "empty"
        scoped_route = source in ("logs", "traces") or (source == "metrics" and self.scoped)
        scope = dict(method=self.incident.method, route=self.incident.route) if scoped_route else {}
        key = json.dumps([self.incident.incident_id, source, operation, args], sort_keys=True).encode()
        evidence_id = "ev_" + sha256(key).hexdigest()[:16]
        item = Observation(incident_id=self.incident.incident_id, service=self.incident.service,
                           source=source, operation=operation, start=start, end=end, evidence_id=evidence_id,
                           provenance=sha256(key + (raw or b"")).hexdigest(), status=status, facts=facts,
                           **scope).seal()
        self._records.append(item)
        authorize(self.incident, tuple(self._records))
        self.ledger.finish(status)

    async def collect(self):
        for call in _plan(self.incident, self.scoped):
            await self._dispatch(*call)
        for tid in sorted(self._traces, key=lambda t: (self._traces[t], t) if self.scoped else t):
            await self._dispatch("traces", "get_trace_by_id", {"trace_id": tid})
        return tuple(self._records)
