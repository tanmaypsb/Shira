"""Strict parsing of the direct B2 backends. No MCP source names or diagnosis inference."""

import base64
from datetime import UTC, datetime, timedelta
import json
import math
import re

from .contracts import CaptureError, MAX_RECORDS, REQUESTS

_ACCESS = re.compile(
    r'^(\S+) INFO:\s+\S+ - "GET /orders HTTP/1\.[01]" ([1-5]\d\d)(?: .*)?$'
)
_METRIC = re.compile(r"^http_request_duration_seconds_(count|sum)\{([^}]*)\}\s+(\S+)$")


def _unique(pairs):
    values = dict(pairs)
    if len(values) != len(pairs):
        raise ValueError("Duplicate field")
    return values


def _integer(value):
    if type(value) is int or (type(value) is str and re.fullmatch(r"[0-9]{1,19}", value)):
        return int(value)
    raise ValueError("Expected unsigned integer")


def timestamp(ns: int) -> datetime:
    if type(ns) is not int or not 0 < ns < 2**63:
        raise CaptureError("invalid_timestamp", "rejected")
    return datetime.fromtimestamp(ns // 1_000_000_000, UTC) + timedelta(microseconds=ns // 1000 % 1_000_000)


def access_log(data: bytes, start: datetime, end: datetime) -> tuple[int, ...]:
    try:
        rows = []
        for line in data.decode().splitlines():
            if 'GET /orders ' not in line:
                continue
            match = _ACCESS.fullmatch(line)
            if not match:
                raise ValueError
            when = datetime.fromisoformat(match[1])
            if not start <= when < end or len(rows) >= MAX_RECORDS:
                raise ValueError
            rows.append(int(match[2]))
        if not rows:
            raise CaptureError("empty_access_log", "empty")
        return tuple(rows)
    except (ValueError, UnicodeError, OverflowError):
        pass
    raise CaptureError("invalid_access_log", "rejected")


def counters(text: str) -> dict:
    """Pair sum and count by the exact label set. No extrapolation or invented zero baseline."""
    result = {}
    try:
        for line in text.splitlines():
            match = _METRIC.fullmatch(line)
            if not match:
                if line.startswith(("http_request_duration_seconds_sum", "http_request_duration_seconds_count")):
                    raise ValueError
                continue
            labels = json.loads("{" + re.sub(r'(\w+)=', r'"\1":', match[2]) + "}", object_pairs_hook=_unique)
            if any(type(v) is not str for v in labels.values()):
                raise ValueError
            if labels.get("handler") != "/orders" or labels.get("method") != "GET":
                continue
            key = tuple(sorted(labels.items())), match[1]
            value = float(match[3])
            if (key in result or not math.isfinite(value) or value < 0 or len(result) >= MAX_RECORDS
                    or (match[1] == "count" and (not value.is_integer() or value >= 2**53))):
                raise ValueError
            result[key] = value
    except (TypeError, ValueError, OverflowError):
        raise CaptureError("invalid_metric", "rejected") from None
    if not result:
        raise CaptureError("empty_metrics", "empty")
    return result


def delta(before: dict, after: dict) -> float:
    if before.keys() != after.keys() or any(after[k] < before[k] for k in before):
        raise CaptureError("metric_identity_or_reset", "rejected")
    labels = {labels for labels, _ in before}
    if not labels or any((label, kind) not in before for label in labels for kind in ("sum", "count")):
        raise CaptureError("missing_metric_pair", "rejected")
    count = sum(after[key] - before[key] for key in before if key[1] == "count")
    duration = sum(after[key] - before[key] for key in before if key[1] == "sum")
    if count != REQUESTS or not 0 < duration <= 60:
        raise CaptureError("metric_workload_mismatch", "rejected")
    return duration * 1000 / count


def _attributes(obj):
    result = {}
    for item in obj["attributes"]:
        key = item["key"]
        if key in result:
            raise ValueError
        result[key] = item["value"]
    return result


def _id(value: str, size: int) -> str:
    if re.fullmatch(r"[0-9a-fA-F]{" + str(size * 2) + "}", value):
        return value.lower()
    raw = base64.b64decode(value, validate=True)
    if len(raw) != size:
        raise ValueError
    return raw.hex()


def trace(text: str, sample, *, boundary: datetime | None = None) -> dict:
    """Verify a Gateway server -> Gateway client -> Orders server chain within one request."""
    # ASGI can finish a server span after the client reads the last response byte.
    # Only admit that tail inside the measured gap before the next request or window end.
    boundary = sample.end if boundary is None else boundary
    try:
        if boundary < sample.end:
            raise ValueError
        batches = json.loads(text, object_pairs_hook=_unique)["batches"]
        if not isinstance(batches, list) or not batches:
            raise CaptureError("empty_trace", "empty")
        spans = {}
        servers = {}
        response_starts = {}
        body_sends = []
        for batch in batches:
            service = _attributes(batch["resource"])["service.name"]["stringValue"]
            if service not in ("gateway", "orders"):
                raise ValueError
            for scope in batch["scopeSpans"]:
                for span in scope["spans"]:
                    span_id = _id(span["spanId"], 8)
                    if (_id(span["traceId"], 16) != sample.trace_id or span_id in spans
                            or len(spans) >= MAX_RECORDS):
                        raise ValueError
                    start = timestamp(_integer(span["startTimeUnixNano"]))
                    end = timestamp(_integer(span["endTimeUnixNano"]))
                    if not (sample.start <= start < sample.end and start < end <= boundary):
                        raise ValueError
                    parent = _id(span["parentSpanId"], 8) if span.get("parentSpanId") else None
                    kind = span["kind"]
                    if type(kind) not in (int, str):
                        raise ValueError
                    spans[span_id] = (service, kind, parent, start, end)
                    if kind in (1, "SPAN_KIND_INTERNAL"):
                        attrs = _attributes(span)
                        event = attrs.get("asgi.event.type", {}).get("stringValue")
                        if event == "http.response.start":
                            status = attrs.get("http.response.status_code", attrs.get("http.status_code"))
                            if parent in response_starts or _integer(status["intValue"]) != sample.status:
                                raise ValueError
                            response_starts[parent] = (service, start, end)
                        if service == "orders" and event == "http.response.body":
                            body_sends.append((parent, start, end))
                    if kind not in (2, "SPAN_KIND_SERVER"):
                        continue
                    attrs = _attributes(span)
                    method = attrs.get("http.request.method", attrs.get("http.method"))
                    status = attrs.get("http.response.status_code", attrs.get("http.status_code"))
                    if (service in servers or method["stringValue"] != "GET"
                            or attrs["http.route"]["stringValue"] != "/orders"
                            or _integer(status["intValue"]) != sample.status):
                        raise ValueError
                    servers[service] = (span_id, parent, (end - start).total_seconds() * 1000)
        if set(servers) != {"orders", "gateway"}:
            raise CaptureError("incomplete_trace", "empty")
        client = spans[servers["orders"][1]]
        if client[0] != "gateway" or client[1] not in (3, "SPAN_KIND_CLIENT") or client[2] != servers["gateway"][0]:
            raise ValueError
        gateway = spans[servers["gateway"][0]]
        orders = spans[servers["orders"][0]]
        if not (gateway[3] <= client[3] <= orders[3] < client[4] <= gateway[4] and orders[4] <= gateway[4]):
            raise ValueError
        if orders[4] > client[4]:
            # HTTPX can close its client span at response headers. Verify the
            # actual ASGI dispatch sequence when the body follows those headers.
            sends = [(start, end) for parent, start, end in body_sends if parent == servers["orders"][0]]
            if not sends or any(not orders[3] <= start < end <= orders[4] for start, end in sends):
                raise ValueError
            if any(start >= client[4] for start, _ in sends):
                upstream, header_start, header_end = response_starts[servers["orders"][0]]
                downstream, forward_start, forward_end = response_starts[servers["gateway"][0]]
                if (upstream != "orders" or downstream != "gateway"
                        or not orders[3] <= header_start < client[4]
                        or not header_end <= min(start for start, _ in sends)
                        or not max(end for _, end in sends) <= forward_start < forward_end <= gateway[4]):
                    raise ValueError
        return {name: row[2] for name, row in servers.items()}, max(sample.end, gateway[4])
    except (TypeError, ValueError, KeyError, AttributeError, OverflowError, RecursionError):
        pass
    raise CaptureError("invalid_trace", "rejected")
