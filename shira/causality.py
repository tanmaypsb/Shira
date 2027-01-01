"""A supported proximate cause must be observable independently of model wording."""

from .contracts import Digest, Record


class Cause(Record):
    dependency: Digest
    traces: tuple[Digest, ...]
    citations: tuple[str, ...]


def supported(evidence):
    """Require repeated, unambiguous propagation and a matching event inside each span."""
    trace_rows = [e for e in evidence if e.source == "traces"]
    logs = [e for e in evidence if e.source == "logs"]
    if len(trace_rows) != 1 or not logs:
        return None
    trace = trace_rows[0]
    if any(e.observation.status not in ("observed", "empty") for e in logs):
        return None
    failures = [t.failure for t in trace.observation.traces if t.failed is True]
    if len(failures) < 2 or None in failures or len({f.dependency for f in failures}) != 1:
        return None
    if any(t.failed is None for t in trace.observation.traces):
        return None
    used = {trace.citation}
    for span in failures:
        matches = [(row, event) for row in logs for event in row.observation.failures
                   if event.trace == span.trace]
        if len(matches) != 1:
            return None
        row, event = matches[0]
        if (event.span != span.span or event.dependency != span.dependency
                or not span.start_ns <= event.start_ns == event.end_ns <= span.end_ns):
            return None
        used.add(row.citation)
    return Cause(dependency=failures[0].dependency, traces=tuple(f.trace for f in failures),
                 citations=tuple(sorted(used)))
