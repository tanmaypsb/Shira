"""Bounded, incident-local correlation. Raw messages and trace IDs stay on the host."""

from collections import Counter
from hashlib import sha256
import json
import re

from agent.contracts import _unique
from .contracts import Failure, LogGroup, Observation, Trace


def reference(incident, value):
    return sha256(f"{incident.id}:{value}".encode()).hexdigest()


def failure(incident, trace, span, peer, start, end):
    if not (re.fullmatch(r"[0-9a-f]{16}", span) and re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", peer)):
        raise ValueError("Invalid failure binding")
    return Failure(trace=reference(incident, trace), span=reference(incident, span),
                   dependency=reference(incident, peer), start_ns=start, end_ns=end)


def detail(incident, trace, label, payload, *, root_start_ns):
    """A failed root must explicitly identify its failed direct client span."""
    spans = {}
    for batch in payload["batches"]:
        attrs = batch["resource"]["attributes"]
        names = [a["value"]["stringValue"] for a in attrs if a["key"] == "service.name"]
        for scope in batch["scopeSpans"]:
            for span in scope["spans"]:
                sid = span["spanId"]
                if (span["traceId"] != trace or sid in spans or len(spans) >= 64
                        or not re.fullmatch(r"[0-9a-f]{16}", sid)):
                    raise ValueError("Invalid span identity")
                spans[sid] = (names, span)
    roots = [s for names, s in spans.values() if not s.get("parentSpanId")]
    if len(roots) != 1:
        return None
    root = roots[0]
    if int(root["startTimeUnixNano"]) != root_start_ns:
        raise ValueError("Trace detail does not match discovery")
    if spans[root["spanId"]][0] != [label] or root.get("status", {}).get("code") != "STATUS_CODE_ERROR":
        return None
    causes = [a["value"]["stringValue"] for a in root["attributes"] if a["key"] == "error.cause_span_id"]
    if len(causes) != 1 or causes[0] not in spans:
        return None
    names, child = spans[causes[0]]
    if (names != [label] or child.get("parentSpanId") != root["spanId"]
            or child.get("kind") != "SPAN_KIND_CLIENT"
            or child.get("status", {}).get("code") != "STATUS_CODE_ERROR"):
        return None
    peers = [a["value"]["stringValue"] for a in child["attributes"] if a["key"] == "peer.service"]
    if len(peers) != 1:
        return None
    start, end = int(child["startTimeUnixNano"]), int(child["endTimeUnixNano"])
    if not (incident.start.timestamp() * 1e9 <= int(root["startTimeUnixNano"]) <= start <= end
            <= int(root["endTimeUnixNano"]) <= incident.end.timestamp() * 1e9):
        return None
    return failure(incident, trace, child["spanId"], peers[0], start, end)


def trace_summary(incident, row):
    duration = row.get("durationMs")
    if duration is not None and (type(duration) is not int or not 0 <= duration <= 86400000):
        raise ValueError("Invalid duration")
    status = row.get("statusCode")
    failed = {"STATUS_CODE_ERROR": True, "STATUS_CODE_OK": False, "ERROR": True, "OK": False}.get(status)
    return Trace(ref=reference(incident, row["traceID"]), duration_ms=duration, failed=failed)


class Logs:
    def __init__(self, incident):
        self.incident = incident
        self.count = 0
        self.groups = Counter()
        self.errors = Counter()
        self.failures = []

    def add(self, message, timestamp_ns=None):
        self.count += 1
        ref = None
        level = None
        if message.startswith("{") and len(message) <= 8192:
            try:
                data = json.loads(message, object_pairs_hook=_unique)
                if isinstance(data, dict):
                    trace = data.get("trace_id")
                    if isinstance(trace, str) and re.fullmatch(r"[0-9a-f]{16}|[0-9a-f]{32}", trace):
                        ref = reference(self.incident, trace)
                    level = data.get("level")
                    if (ref and timestamp_ns and data.get("event") == "dependency_failure"
                            and level == "ERROR" and len(self.failures) < 20):
                        item = failure(self.incident, trace, data["span_id"], data["dependency"],
                                       timestamp_ns, timestamp_ns)
                        if ref in self.groups or len(self.groups) < 49:
                            self.failures.append(item)
            except (ValueError, RecursionError, KeyError, TypeError):
                pass
        elif re.match(r"^(ERROR|CRITICAL|FATAL)\b", message, re.I):
            level = "ERROR"
        if ref not in self.groups and len(self.groups) >= 49:
            ref = None
        self.groups[ref] += 1
        if isinstance(level, str) and level.upper() in ("ERROR", "CRITICAL", "FATAL"):
            self.errors[ref] += 1

    def result(self):
        groups = tuple(LogGroup(ref=ref, count=count, errors=self.errors[ref])
                       for ref, count in self.groups.items())
        return Observation(kind="log_count", status="observed" if self.count else "empty",
                           value=self.count or None, groups=groups, failures=tuple(self.failures))


def correlate(evidence):
    """Join only matching incident-local trace references, never infer causation."""
    traces = {trace.ref: e.citation for e in evidence for trace in e.observation.traces}
    return [{"trace": g.ref, "errors": g.errors, "lines": g.count, "log": e.citation,
             "trace_evidence": traces[g.ref]}
            for e in evidence for g in e.observation.groups if g.ref in traces]
