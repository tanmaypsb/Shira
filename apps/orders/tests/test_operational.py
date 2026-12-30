"""Exercise the production entrypoint in the Orders image with a disposable in-memory database."""

import asyncio
from contextlib import redirect_stdout
from datetime import UTC, datetime
from io import StringIO
import json
import logging
import unittest
from unittest.mock import patch

from opentelemetry import trace
from opentelemetry.instrumentation.sqlalchemy import SQLAlchemyInstrumentor
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from psycopg import OperationalError as DriverError
from sqlalchemy import create_engine, event
from sqlalchemy.exc import OperationalError, ProgrammingError
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app import operational
from app.operational import main

PRIVATE = "sensitive-test-value"
TRACE_ID = "1" * 32
PARENT_ID = "2" * 16
EXPORTER = InMemorySpanExporter()


def setUpModule():
    provider = trace.get_tracer_provider()
    if not isinstance(provider, TracerProvider):
        provider = TracerProvider()
        trace.set_tracer_provider(provider)
    provider.add_span_processor(SimpleSpanProcessor(EXPORTER))


class Operations(unittest.TestCase):
    def setUp(self):
        self.engine = create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})
        self.addCleanup(self.engine.dispose)
        main.Base.metadata.create_all(self.engine)
        self.sessions = sessionmaker(bind=self.engine, expire_on_commit=False)
        self.enterContext(patch.object(main, "SessionLocal", self.sessions))
        self.calls = []
        for name in ("checkout", "checkin", "begin", "rollback", "commit", "before_cursor_execute"):
            event.listen(self.engine, name, lambda *args, name=name: self.calls.append(name))
        instrumentor = SQLAlchemyInstrumentor()
        if not instrumentor.is_instrumented_by_opentelemetry:
            instrumentor.instrument(engine=self.engine)
            self.addCleanup(instrumentor.uninstrument)
        self.output = self.enterContext(redirect_stdout(StringIO()))
        EXPORTER.clear()

    def request(self, query=b"", error=None):
        scope = dict(type="http", asgi={"version": "3.0", "spec_version": "2.4"},
                     http_version="1.1", method="GET", scheme="http", path="/orders", raw_path=b"/orders",
                     query_string=query, root_path="", server=("orders", 8000), client=("127.0.0.1", 9001),
                     headers=[(b"traceparent", f"00-{TRACE_ID}-{PARENT_ID}-01".encode()),
                              (b"authorization", PRIVATE.encode())])
        messages = []
        done = asyncio.Event()

        async def receive():
            await done.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            messages.append(message)
            if message["type"] == "http.response.body" and not message.get("more_body"):
                done.set()

        if error is None:
            asyncio.run(operational.app(scope, receive, send))
        else:
            with self.assertLogs("uvicorn.error", "ERROR") as logs:
                try:
                    asyncio.run(operational.app(scope, receive, send))
                except Exception as raised:
                    self.assertIs(raised, error)
                    logging.getLogger("uvicorn.error").exception("Exception in ASGI application")
                else:
                    self.fail("Original exception was swallowed")
            self.assertEqual(logs.output, ["ERROR:uvicorn.error:Orders list request failed"])
        self.status = next(m["status"] for m in messages if m["type"] == "http.response.start")
        return b"".join(m["body"] for m in messages if m["type"] == "http.response.body")

    def check_spans(self, names, result=None):
        spans = EXPORTER.get_finished_spans()
        self.assertEqual([s.name for s in spans], ["orders." + name for name in names] + ["GET /orders"])
        parent = spans[-1]
        self.assertEqual(parent.kind, trace.SpanKind.SERVER)
        self.assertEqual(parent.parent.span_id, int(PARENT_ID, 16))
        self.assertEqual(parent.attributes["http.response.status_code"], self.status)
        self.assertEqual(parent.attributes["http.route"], "/orders")
        self.assertEqual(parent.attributes["client.port"], 9001)
        for span in spans:
            self.assertEqual(span.context.trace_id, int(TRACE_ID, 16))
            self.assertFalse(span.events)
            self.assertIsNone(span.status.description)
            self.assertNotIn(PRIVATE, span.to_json())
        for span in spans[:-1]:
            self.assertEqual(span.parent.span_id, parent.context.span_id)
            self.assertEqual(span.kind, trace.SpanKind.INTERNAL)
            self.assertLessEqual(parent.start_time, span.start_time)
            self.assertLessEqual(span.end_time, parent.end_time)
            self.assertEqual(span.status.status_code, trace.StatusCode.ERROR if self.status == 500
                             and span is spans[-2] else trace.StatusCode.OK)
            expected = result if self.status == 500 and span is spans[-2] else (
                "read_ok" if span.name == "orders.read" else None)
            self.assertEqual(span.attributes.get("shira.result"), expected)
            self.assertFalse(set(span.attributes) - {"shira.result"})
        self.assertNotIn(PRIVATE, self.output.getvalue())
        if result is None:
            self.assertEqual(self.output.getvalue(), "")
        else:
            message = json.loads(self.output.getvalue())
            self.assertEqual(set(message), {"event", "trace", "span", "time_ns"})
            self.assertEqual(message["event"], result)
            self.assertEqual(message["trace"], TRACE_ID)
            self.assertEqual(message["span"], f"{spans[-2].context.span_id:016x}")
            self.assertLessEqual(spans[-2].start_time, message["time_ns"])
            self.assertLessEqual(message["time_ns"], spans[-2].end_time)

    def seed(self):
        with self.sessions.begin() as db:
            for day in (1, 2):
                db.add(main.OrderRecord(order_id=str(day), product_name=PRIVATE, quantity=3, unit_price=1.2,
                                        created_at=datetime(2026, 1, day, tzinfo=UTC)))
        self.calls.clear()
        EXPORTER.clear()

    def test_empty_read(self):
        self.assertEqual(self.request(), b"[]")
        self.assertEqual(self.status, 200)
        self.check_spans(["checkout", "read"])
        self.assertEqual(self.calls, ["checkout", "begin", "before_cursor_execute", "rollback", "checkin"])

    def test_ordering_limit_and_original_response(self):
        self.seed()
        expected = [row.model_dump(mode="json") for row in main.list_orders(1)]
        old_calls = self.calls.copy()
        self.calls.clear()
        EXPORTER.clear()
        self.assertEqual(json.loads(self.request(b"limit=1")), expected)
        self.assertEqual(self.status, 200)
        self.assertEqual(self.calls, old_calls)
        self.check_spans(["checkout", "read", "serialization"])

    def test_invalid_limit_before_checkout(self):
        self.assertEqual(json.loads(self.request(b"limit=201")), {"detail": "limit must be between 1 and 200"})
        self.assertEqual(self.status, 422)
        self.assertFalse(self.calls)
        self.check_spans([])

    def test_checkout_failure(self):
        error = OperationalError(None, None, DriverError(PRIVATE))
        with patch.object(Session, "connection", side_effect=error):
            self.request(error=error)
        self.assertEqual(self.status, 500)
        self.check_spans(["checkout"], "connection_error")
        self.assertFalse(self.calls)

    def test_other_checkout_errors(self):
        for error in (ProgrammingError(None, None, DriverError(PRIVATE)),
                      OperationalError(None, None, ValueError(PRIVATE))):
            with self.subTest(error=type(error)):
                EXPORTER.clear()
                with patch.object(Session, "connection", side_effect=error):
                    self.request(error=error)
                self.check_spans(["checkout"])

    def test_read_error_is_not_checkout_failure(self):
        error = OperationalError("SELECT", [PRIVATE], DriverError(PRIVATE))
        with patch.object(Session, "scalars", side_effect=error):
            self.request(error=error)
        self.check_spans(["checkout", "read"])
        self.assertEqual(self.calls, ["checkout", "begin", "rollback", "checkin"])

    def test_serialization_failure_keeps_original_exception(self):
        self.seed()
        error = ValueError(PRIVATE)
        with patch.object(main, "serialize", side_effect=error):
            self.request(error=error)
        self.assertEqual(self.status, 500)
        self.check_spans(["checkout", "read", "serialization"], "exception")
        self.assertEqual(self.calls, ["checkout", "begin", "before_cursor_execute", "rollback", "checkin"])

    def test_session_failure_precedes_all_operations(self):
        error = RuntimeError(PRIVATE)
        with patch.object(main, "SessionLocal", side_effect=error):
            self.request(error=error)
        self.check_spans([])
        self.assertFalse(self.calls)


if __name__ == "__main__":
    unittest.main()
