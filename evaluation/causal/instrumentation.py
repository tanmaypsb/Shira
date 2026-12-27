"""Copied into the two private Orders images. Only the list route calls these helpers."""

from contextlib import contextmanager
import json
import time


def _event(span, result):
    context = span.get_span_context()
    span.set_attribute("shira.result", result)
    if result != "read_ok":
        print(json.dumps({
            "event": result, "trace": f"{context.trace_id:032x}",
            "span": f"{context.span_id:016x}", "time_ns": time.time_ns(),
        }, separators=(",", ":")), flush=True)


@contextmanager
def operation(name):
    from opentelemetry import trace
    from psycopg import OperationalError as DriverError
    from sqlalchemy.exc import OperationalError

    tracer = trace.get_tracer("shira.orders.operations.v1")
    with tracer.start_as_current_span("orders." + name, record_exception=False,
                                      set_status_on_exception=False) as span:
        try:
            yield span
        except Exception as exc:
            span.set_status(trace.StatusCode.ERROR)
            if name == "serialization":
                _event(span, "exception")
            elif (name == "checkout" and isinstance(exc, OperationalError)
                  and isinstance(exc.orig, DriverError) and exc.orig.sqlstate in (None, "08001", "08003", "08006")):
                _event(span, "connection_error")
            raise
        else:
            span.set_status(trace.StatusCode.OK)
            if name == "read":
                _event(span, "read_ok")
