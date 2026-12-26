"""Trusted evidence broker. Only sealed facts cross into the isolated investigator."""

from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from hashlib import sha256
import json
import re
from typing import Awaitable, Callable

from evaluation.capture.contracts import Handoff
from evaluation.capture.sources import _id
from ..contracts import _unique
from .authorization import DIRECT, authorize, authorize_operation
from .contracts import BoundaryError, Evidence, Health, Incident, Log, Metric, Observation, Span

MAX_CALLS = 16
MAX_REPLY = 256 * 1024
METRICS = ("request_count", "http_5xx_rate", "average_request_duration")
Transport = Callable[[str, str, dict], Awaitable[bytes]]


@dataclass(frozen=True, repr=False)
class CaptureInput:
    """The trusted evaluator pins these values before passing the single export."""

    data: bytes
    sha256: str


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


def _plan(incident: Incident):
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
            or body["range_minutes"] != args["range_minutes"]):
        raise BoundaryError("Invalid log scope")
    counts = Counter()
    for row in _rows(body, "results", args["limit"]):
        line = row["line"]
        if (row["service"] != incident.service or not incident.start <= _time(row["timestamp_ns"]) < incident.end
                or type(line) is not str or len(line) >= 4000):
            raise BoundaryError("Invalid log")
        # Only a complete access line is a status observation. Free text is never a fact.
        match = re.fullmatch(r'INFO:\s+\S+ - "(GET|POST) (\S+) HTTP/1\.[01]" (5[0-9]{2}) [A-Za-z ]+', line)
        if not match or match.groups()[:2] != (incident.method, incident.route):
            raise BoundaryError("Unscoped log")
        counts[int(match[3])] += 1
    return tuple(Log(status=status, count=count) for status, count in sorted(counts.items()))


def _lookup(incident, body, trace_id, search_start):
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
    return (fact,), start, end


class Collector:
    """One per incident. The transport is trusted wiring, never a caller-supplied tool registry."""

    def __init__(self, incident: Incident, transport: Transport, ledger: Ledger):
        self.incident = Incident.parse(incident)
        self.transport = transport
        self.ledger = ledger
        self._traces = {}
        self._records = []

    async def _dispatch(self, source, operation, args):
        authorize_operation(source, operation)
        if type(args) is not dict or any(type(k) is not str or type(v) not in (str, int) for k, v in args.items()):
            raise BoundaryError("Invalid arguments")
        if operation == "get_trace_by_id":
            if set(args) != {"trace_id"} or args["trace_id"] not in self._traces:
                raise BoundaryError("Unbound trace")
            search_start = self._traces.pop(args["trace_id"])
        elif (source, operation, args) not in _plan(self.incident):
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
            if operation == "check_service_health":
                if body["service"] != self.incident.service or type(body["healthy"]) is not bool:
                    raise BoundaryError("Invalid health response")
                if "status_code" in body:
                    facts = (Health(status=body["status_code"], healthy=body["healthy"]),)
                    start, end = started, finished
                elif body["healthy"] or "error" not in body:
                    raise BoundaryError("Invalid health response")
                else:
                    status = "unavailable"
            elif body["success"] is False:
                status = "unavailable"
            elif body["success"] is not True:
                raise BoundaryError("Invalid response")
            elif source == "metrics":
                metric = _metric(self.incident, body, args)
                if metric:
                    facts, start, end = metric
            elif source == "logs":
                facts = _logs(self.incident, body, args)
            elif operation == "search_traces":
                if (body["service_filter"] != self.incident.service
                        or body["range_minutes"] != args["range_minutes"]):
                    raise BoundaryError("Unscoped search")
                for row in _rows(body, "traces", args["limit"]):
                    tid = row["trace_id"]
                    when = _time(row["start_time_unix_nano"])
                    if (not re.fullmatch(r"[0-9a-f]{32}", tid) or tid in self._traces
                            or row["root_service"] != self.incident.service
                            or not start <= when < end):
                        raise BoundaryError("Unscoped search result")
                    self._traces[tid] = when
                # Search results authorize lookups only. They cannot establish route or HTTP status.
                if self._traces:
                    self.ledger.finish("observed")
                    return
            else:
                result = _lookup(self.incident, body, args["trace_id"], search_start)
                if result:
                    facts, start, end = result
            if status != "unavailable":
                status = "observed" if facts else "empty"
        scope = dict(method=self.incident.method, route=self.incident.route) if source in ("logs", "traces") else {}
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
        for call in _plan(self.incident):
            await self._dispatch(*call)
        for tid in sorted(self._traces):
            await self._dispatch("traces", "get_trace_by_id", {"trace_id": tid})
        return tuple(self._records)
