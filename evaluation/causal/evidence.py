"""Normalize one measured Gateway request. No scenario or activation data enters this module."""

from datetime import datetime, timedelta
from ipaddress import IPv4Address
import json
from secrets import token_hex
import time

from agent.baseline.collection import _ns, _plan, _rows, _time
from agent.baseline.contracts import BoundaryError, Incident
from agent.causal.contracts import Bundle, Fact, new_id
from evaluation.capture.contracts import CaptureError, MAX_RECORDS, RESPONSE_BYTES, RequestSample, digest
from evaluation.capture.sources import _ACCESS, _attributes, _id, _integer, _unique, timestamp, trace


_TAIL = timedelta(milliseconds=500)
_PAD = timedelta(seconds=1)


def _require(condition):
    if not condition:
        raise CaptureError("invalid_causal_evidence", "rejected")


def _json(raw):
    _require(len(raw) <= RESPONSE_BYTES)
    return json.loads(raw, object_pairs_hook=_unique)


def _candidate(raw, args, sample):
    body = _json(raw)
    _require(body["success"] is True and body["service_filter"] == "gateway"
             and all(type(body[k]) is int and body[k] == args[k] for k in ("start_ns", "end_ns")))
    rows = _rows(body, "traces", 10)
    if not rows:
        return None
    _require(len(rows) == 1)
    row = rows[0]
    _require(row["trace_id"] == sample.trace_id and sample.trace_id != "0"*32)
    _require(row["root_service"] == "gateway" or (
        row["root_service"] == "<root span not yet received>" and row.get("root_operation") is None))
    stamp = row["start_time_unix_nano"]
    start = _time(stamp)
    _require(_ns(sample.start) <= int(stamp) < _ns(sample.end))
    return start


def _mcp_call(bridge, store, call, action, deadline, sample):
    started = time.monotonic()
    if started >= deadline:
        raise CaptureError("trace_deadline", "unavailable")
    raw = bridge.call(*call)
    store.record(action, "observed", raw)
    if hasattr(store, "events"):
        store.events[-1].update(retrieval_ms=round((time.monotonic() - started) * 1000, 3),
                                request=sample.model_dump(mode="json"))
    if time.monotonic() >= deadline:
        raise CaptureError("trace_deadline", "unavailable")
    return raw


def _scope(incident, sample):
    incident, sample = Incident.parse(incident), RequestSample.parse(sample)
    _require(incident.start == sample.start and sample.end <= incident.end <= sample.end + _TAIL
             and incident.method == "GET" and incident.route == "/orders"
             and (incident.service, incident.alert, incident.observed_status, sample.status) in (
                 ("gateway", "review", None, 200), ("orders", "http_error", 500, 500)))
    return incident, sample


def lookup(bridge, store, incident, sample, deadline=None, *, peers=None):
    """Search-based discovery for requests without a trusted capture receipt."""
    incident, sample = _scope(incident, sample)
    scope = Incident(incident_id=incident.incident_id, service="gateway", method="GET",
                     route="/orders", start=incident.start, end=incident.end, alert="review")
    search = list(_plan(scope, True))[-1]
    deadline = min(deadline if deadline is not None else float("inf"), time.monotonic() + 20)
    try:
        for _ in range(10):
            raw = _mcp_call(bridge, store, search, "mcp_search", deadline, sample)
            start = _candidate(raw, search[2], sample)
            if start is not None:
                break
            time.sleep(min(1, max(0, deadline - time.monotonic())))
        else:
            raise CaptureError("trace_not_ready", "unavailable")
        return _retrieve(bridge, store, incident, sample, deadline, peers, start)
    except (ValueError, KeyError, TypeError, AttributeError, OverflowError, RecursionError):
        raise CaptureError("invalid_causal_evidence", "rejected") from None


def _retrieve(bridge, store, incident, sample, deadline, peers, start=None):
    """Consume an already authorized request. Only a fully verified trace can leave the broker."""
    call = ("traces", "get_trace_by_id", {"trace_id": sample.trace_id})
    try:
        for _ in range(4):
            raw = _mcp_call(bridge, store, call, "mcp_lookup", deadline, sample)
            body = _json(raw)
            _require(body["success"] is True and body["trace_id"] == sample.trace_id
                     and type(body["batches"]) is list and type(body["batch_count"]) is int
                     and len(body["batches"]) == body["batch_count"])
            try:
                actual = trace_scope(body, sample, incident.end, start)
            except CaptureError as exc:
                if exc.outcome != "empty":
                    raise
                time.sleep(min(0.25, max(0, deadline - time.monotonic())))
                continue
            _require(peers is None or actual == peers)
            return raw, start
        raise CaptureError("incomplete_trace", "unavailable")
    except (ValueError, KeyError, TypeError, AttributeError, OverflowError, RecursionError):
        raise CaptureError("invalid_causal_evidence", "rejected") from None


def _span_attributes(span, kind):
    # Tempo omits empty repeated fields. Only internal spans may lack
    # attributes, and an absent operation result supplies no evidence.
    if kind in (1, "SPAN_KIND_INTERNAL") and "attributes" not in span:
        span["attributes"] = []
    _require(type(span["attributes"]) is list)
    attrs = _attributes(span)
    for key, value in attrs.items():
        _require(type(key) is str and key and type(value) is dict and len(value) == 1)
        field, payload = next(iter(value.items()))
        _require(field in ("stringValue", "intValue", "boolValue", "doubleValue", "bytesValue",
                           "arrayValue", "kvlistValue") and payload is not None)
        if field in ("stringValue", "bytesValue"):
            _require(type(payload) is str)
        elif field == "intValue":
            _require(type(payload) is int or (type(payload) is str and payload.removeprefix("-").isdecimal()))
        elif field == "boolValue":
            _require(type(payload) is bool)
        elif field == "doubleValue":
            _require(type(payload) in (int, float))
        else:
            _require(type(payload) is dict and type(payload.get("values")) is list)
    return attrs


def _spans(body, sample, boundary):
    spans = {}
    for batch in body["batches"]:
        service = _attributes(batch["resource"])["service.name"]["stringValue"]
        _require(service in ("orders", "gateway"))
        for scope in batch["scopeSpans"]:
            for span in scope["spans"]:
                sid = _id(span["spanId"], 8)
                start, end = (timestamp(_integer(span[k])) for k in ("startTimeUnixNano", "endTimeUnixNano"))
                _require(sid not in spans and sid != "0"*16 and len(spans) < MAX_RECORDS
                         and _id(span["traceId"], 16) == sample.trace_id
                         and sample.start <= start < sample.end and start < end <= boundary)
                parent = _id(span["parentSpanId"], 8) if span.get("parentSpanId") else None
                kind = span["kind"]
                _require(type(kind) in (str, int))
                attrs = _span_attributes(span, kind)
                spans[sid] = (service, kind, parent, start, end, attrs, span)
    return spans


def _http(attrs, target, status_code, *, server, allow_missing_status=False):
    methods = [attrs[key]["stringValue"] for key in ("http.request.method", "http.method") if key in attrs]
    statuses = [_integer(attrs[key]["intValue"]) for key in ("http.response.status_code", "http.status_code")
                if key in attrs]
    urls = [attrs[key]["stringValue"] for key in ("url.full", "http.url") if key in attrs]
    route = attrs.get("http.route", {}).get("stringValue")
    _require(methods and all(method == "GET" for method in methods)
             and (statuses or allow_missing_status) and all(status == status_code for status in statuses)
             and (route == "/orders" or (not server and "http.route" not in attrs and urls))
             and all(url == f"http://{target}:8000/orders" for url in urls))


def _chain(spans, search_start, status_code=500):
    servers = {}
    for sid, (service, kind, parent, start, end, attrs, span) in spans.items():
        if kind not in (2, "SPAN_KIND_SERVER"):
            continue
        _require(service not in servers)
        # Unhandled exceptions can leave the Orders server span before Uvicorn writes the 500.
        _http(attrs, service, status_code, server=True, allow_missing_status=service == "orders" and status_code == 500)
        servers[service] = sid
    gateway, orders = spans[servers["gateway"]], spans[servers["orders"]]
    client = spans[orders[2]]
    _http(client[5], "orders", status_code, server=False)
    _require(client[0] == "gateway" and client[1] in (3, "SPAN_KIND_CLIENT")
             and client[2] == servers["gateway"] and gateway[2] not in spans
             and (search_start is None or gateway[3] == search_start)
             and gateway[3] <= client[3] <= orders[3] < client[4] <= gateway[4]
             and orders[4] <= gateway[4])
    return servers["orders"]


def gateway_start(body, sample, end):
    """Use the independently checked Gateway server span, never search metadata."""
    spans = _spans(body, sample, end)
    _chain(spans, None, sample.status)
    return next(span[3] for span in spans.values()
                if span[0] == "gateway" and span[1] in (2, "SPAN_KIND_SERVER"))


def reference_trace(text, sample, boundary):
    """Apply B6's optional-field handling before the existing B2 ASGI timing checks."""
    try:
        sample = RequestSample.parse(sample)
        _require(sample.status == 200)
        body = _json(text.encode())
        spans = _spans(body, sample, boundary)
        _chain(spans, None, sample.status)
        return trace(json.dumps(body), sample, boundary=boundary)
    except (ValueError, KeyError, TypeError, AttributeError, OverflowError, RecursionError):
        raise CaptureError("invalid_trace", "rejected") from None


def _peers(spans):
    peers = {}
    for service, kind, _, _, _, attrs, _ in spans.values():
        if kind in (2, "SPAN_KIND_SERVER"):
            ip = IPv4Address(attrs.get("net.peer.ip", attrs.get("client.address"))["stringValue"])
            port = _integer(attrs.get("net.peer.port", attrs.get("client.port"))["intValue"])
            _require(1 <= port <= 65535)
            peers[service] = f"{ip}:{port}"
    return peers


def trace_scope(body, sample, end, search_start=None):
    """Bind both access records to the server spans of this exact request."""
    try:
        _require(sample.end <= end <= sample.end + _TAIL)
        _require(type(body["batches"]) is list)
        spans = _spans(body, sample, end)
        servers = {service: parent for service, kind, parent, *_ in spans.values()
                   if kind in (2, "SPAN_KIND_SERVER")}
        if set(servers) != {"gateway", "orders"} or servers["orders"] not in spans:
            raise CaptureError("incomplete_trace", "empty")
        server = _chain(spans, search_start, sample.status)
        operations = _operations(spans, server)
        if sample.status == 200:
            _require(set(operations) <= {"read_ok"})
            if not operations:
                raise CaptureError("incomplete_trace", "empty")
        else:
            _require(sample.status == 500 and set(operations) in (
                set(), {"read_ok"}, {"connection_error"}, {"exception"}, {"read_ok", "exception"}))
            if set(operations) in (set(), {"read_ok"}, {"exception"}):
                raise CaptureError("incomplete_trace", "empty")
        if "read_ok" in operations:
            checkout = [s for s in spans.values() if s[6].get("name") == "orders.checkout"]
            if not checkout:
                raise CaptureError("incomplete_trace", "empty")
            read = spans[operations["read_ok"]]
            _require(len(checkout) == 1)
            op = checkout[0]
            _require(op[0] == "orders" and op[1] in (1, "SPAN_KIND_INTERNAL") and op[2] == server
                     and op[6]["status"]["code"] in (1, "STATUS_CODE_OK")
                     and spans[server][3] <= op[3] < op[4] <= read[3])
        else:
            _require(sum(s[6].get("name") == "orders.checkout" for s in spans.values()) == 1)
        return _peers(spans)
    except (ValueError, KeyError, TypeError, AttributeError, OverflowError, RecursionError):
        raise CaptureError("invalid_causal_evidence", "rejected") from None


def access_record(logs, sample, end, peer):
    """Only the exact peer, route and time qualify. Docker retrieval has a wider window."""
    try:
        _require(len(logs) <= RESPONSE_BYTES and sample.end <= end <= sample.end + _TAIL)
        matches = []
        for line in logs.decode().splitlines():
            if 'GET /orders ' not in line:
                continue
            match = _ACCESS.fullmatch(line)
            _require(match is not None)
            stamp = datetime.fromisoformat(match[1])
            _require(stamp.utcoffset() == timedelta(0))
            if not sample.start <= stamp < end:
                continue
            if line.split()[2] != peer:
                continue
            _require(int(match[2]) == sample.status and not matches)
            matches.append((stamp, line))
        if matches:
            return matches[0]
    except (ValueError, TypeError, AttributeError, OverflowError):
        raise CaptureError("invalid_access_log", "rejected") from None
    raise CaptureError("empty_access_log", "empty")


def collect_logs(runtime, store, sample, end, peers, deadline):
    """Poll availability, never widen eligibility or reissue the workload."""
    owned, variant = runtime._owned()
    network = runtime.manifest.project + "_lab"
    if variant and runtime._inspect("container", variant)["State"]["Running"]:
        owned = {**owned, "orders": variant}
    for service, caller in (("gateway", "capture"), ("orders", "gateway")):
        obj = runtime._inspect("container", owned[caller])
        ip = obj["NetworkSettings"]["Networks"][network]["IPAddress"]
        _require(peers[service].split(":")[0] == ip)
    start = sample.start.replace(microsecond=0) - _PAD
    until = end.replace(microsecond=0) + 2 * _PAD
    results = {}
    limit = min(deadline, time.monotonic() + 6)
    for service in ("gateway", "orders"):
        while True:
            remaining = limit - time.monotonic()
            if remaining <= 0:
                raise CaptureError("log_deadline", "unavailable")
            started = time.monotonic()
            if service == "orders" and owned[service] == variant:
                data = runtime._call("logs", "--timestamps", "--since", start.isoformat(), "--until",
                                     until.isoformat(), variant, timeout=min(remaining, 3), logs=True)
            else:
                _require(runtime.manifest.resources[service] == owned[service])
                data = runtime.logs(service, start, until, min(remaining, 3))
            store.record(service + "_logs", "observed" if data else "empty", data)
            event = store.events[-1]
            event.update(service=service, request=sample.model_dump(mode="json"),
                         window_end=end.isoformat(), since=start.isoformat(), until=until.isoformat(),
                         retrieval_ms=round((time.monotonic() - started) * 1000, 3))
            try:
                stamp, _ = access_record(data, sample, end, peers[service])
            except CaptureError as exc:
                if exc.outcome != "empty":
                    raise
                event["outcome"] = "empty"
                time.sleep(min(0.15, max(0, limit - time.monotonic())))
                continue
            _require(time.monotonic() <= limit)
            event["access_at"] = stamp.isoformat()
            results[service] = data
            break
    return results


def _operations(spans, server):
    operations = {}
    for sid, (service, kind, parent, start, end, attrs, span) in spans.items():
        if "shira.result" not in attrs:
            continue
        result = attrs["shira.result"]["stringValue"]
        name = {"read_ok": "read", "connection_error": "checkout", "exception": "serialization"}[result]
        status = span["status"]["code"]
        _require(service == "orders" and kind in (1, "SPAN_KIND_INTERNAL") and parent == server
                 and span["name"] == "orders." + name and result not in operations
                 and spans[server][3] <= start < end <= spans[server][4]
                 and not any(k.startswith("http.") for k in attrs)
                 and (status in (1, "STATUS_CODE_OK") if result == "read_ok"
                      else status in (2, "STATUS_CODE_ERROR")))
        operations[result] = sid
    return operations


def _log_events(logs, sample, end, operations, peer):
    access = access_record(logs, sample, end, peer)
    events = {}
    for line in logs.decode().splitlines():
        stamp, _, text = line.partition(" ")
        if not text.startswith('{"event":'):
            continue
        if not sample.start <= datetime.fromisoformat(stamp) < end:
            continue
        event = _json(text)
        if event["trace"] != sample.trace_id:
            continue
        result = event["event"]
        when = timestamp(event["time_ns"])
        _require(set(event) == {"event", "trace", "span", "time_ns"}
                 and result in ("exception", "connection_error") and result not in events
                 and event["trace"] == sample.trace_id and operations.get(result) == event["span"]
                 and sample.start <= when < sample.end
                 and when <= datetime.fromisoformat(stamp) < end)
        events[result] = when, line
    _require(set(events) == set(operations) - {"read_ok"})
    return access, events


def normalize(incident, sample, raw, search_start, logs):
    """The isolated network carries one request in this window. Join on exact trace and span IDs."""
    try:
        incident = Incident.parse(incident)
        sample = RequestSample.parse(sample)
        _require(sample.status == 500 and incident.start == sample.start and sample.end <= incident.end)
        body = _json(raw)
        _require(body["success"] is True and body["trace_id"] == sample.trace_id
                 and type(body["batch_count"]) is int and len(body["batches"]) == body["batch_count"])
        trace_scope(body, sample, incident.end, search_start)
        spans = _spans(body, sample, incident.end)
        operations = _operations(spans, _chain(spans, search_start))
        access, events = _log_events(logs, sample, incident.end, operations, _peers(spans)["orders"])
        group = "g_" + token_hex(8)
        facts = []

        def add(source, result, start, end, data, key):
            facts.append(Fact(incident_id=incident.incident_id, evidence_id=new_id(), group=group,
                              source=source, result=result, start=start, end=end,
                              http_status=500 if result == "response" else None,
                              source_sha256=digest(data), provenance=digest(key.encode())))

        for result, sid in operations.items():
            add("mcp_trace", result, *spans[sid][3:5], raw, sample.trace_id + sid)
        for result, (when, line) in [*events.items(), ("response", access)]:
            add("orders_access" if result == "response" else "orders_event",
                result, when, when + timedelta(microseconds=1), logs, line)
        return Bundle(incident=incident, facts=tuple(facts))
    except (BoundaryError, ValueError, KeyError, TypeError, AttributeError, OverflowError, RecursionError):
        raise CaptureError("invalid_causal_evidence", "rejected") from None
