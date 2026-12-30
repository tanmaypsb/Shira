"""Orders deployment entrypoint. The historical app.main remains the capture image source."""

from contextlib import contextmanager
from inspect import signature
import json
import logging
import time

from fastapi import HTTPException
from fastapi.applications import FastAPI
from opentelemetry import trace
from opentelemetry.instrumentation.utils import suppress_instrumentation
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator
from psycopg import OperationalError as DriverError
from sqlalchemy import select
from sqlalchemy.exc import OperationalError

from . import main


def _event(span, result):
    context = span.get_span_context()
    if not context.is_valid or not span.is_recording():
        return
    span.set_attribute("shira.result", result)
    if result != "read_ok":
        event = {"event": result, "trace": f"{context.trace_id:032x}",
                 "span": f"{context.span_id:016x}", "time_ns": time.time_ns()}
        try:
            print(json.dumps(event, separators=(",", ":")), flush=True)
        except OSError:
            # A failed telemetry sink must not replace the original exception.
            pass


@contextmanager
def operation(name):
    tracer = trace.get_tracer("shira.orders.operations.v1")
    with tracer.start_as_current_span("orders." + name, record_exception=False,
                                      set_status_on_exception=False) as span:
        try:
            yield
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


def list_orders(limit: int = 50):
    if not 1 <= limit <= 200:
        raise HTTPException(status_code=422, detail="limit must be between 1 and 200")

    # SQLAlchemy's automatic spans can include SQL and driver error text.
    # Suppression is scoped to this session. Explicit operation spans remain active.
    with suppress_instrumentation(), main.SessionLocal() as db:
        with operation("checkout"):
            db.connection()
        with operation("read"):
            records = db.scalars(
                select(main.OrderRecord)
                .order_by(main.OrderRecord.created_at.desc())
                .limit(limit)
            ).all()
        if not records:
            return []
        with operation("serialization"):
            return [main.serialize(record) for record in records]


class _ListErrors(logging.Filter):
    """Uvicorn logs unhandled ASGI exceptions after the application re-raises them."""

    def filter(self, record):
        tb = record.exc_info[2] if record.exc_info else None
        while tb:
            if tb.tb_frame.f_code is list_orders.__code__:
                record.msg = "Orders list request failed"
                record.args = ()
                record.exc_info = record.exc_text = record.stack_info = None
                break
            tb = tb.tb_next
        return True


logging.getLogger("uvicorn.error").addFilter(_ListErrors())

# Use FastAPI's original class, outside the auto-instrumented constructor.
# Newer FastAPI releases also provide native instrumentation. Disable it
# only for this handler so raw exceptions never reach a second server span.
_options = {}
if "telemetry" in signature(FastAPI).parameters:
    _options["telemetry"] = {"tracing": False, "metrics": False, "logs": False}
_listing = FastAPI(middleware=main.app.user_middleware, **_options)
_listing.get("/orders", response_model=list[main.Order])(list_orders)


async def app(scope, receive, send):
    """Keep the list server span free of automatic exception details and request headers."""
    if scope["type"] != "http" or scope["method"] != "GET" or scope["path"] != "/orders":
        return await main.app(scope, receive, send)

    carrier = {k.decode(): v.decode("latin-1") for k, v in scope["headers"] if k == b"traceparent"}
    parent = TraceContextTextMapPropagator().extract(carrier)
    attributes = {"http.request.method": "GET", "http.route": "/orders"}
    if scope.get("client"):
        attributes["client.address"], attributes["client.port"] = scope["client"]
    tracer = trace.get_tracer("shira.orders.operations.v1")
    with tracer.start_as_current_span("GET /orders", context=parent, kind=trace.SpanKind.SERVER,
                                      attributes=attributes, record_exception=False,
                                      set_status_on_exception=False) as span:
        async def observed_send(message):
            if message["type"] == "http.response.start":
                span.set_attribute("http.response.status_code", message["status"])
            await send(message)

        try:
            await _listing(scope, receive, observed_send)
        except Exception:
            span.set_status(trace.StatusCode.ERROR)
            raise
