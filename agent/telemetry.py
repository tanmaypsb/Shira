"""OpenTelemetry API only. Exporters and SDK configuration belong to the host."""

from contextlib import contextmanager
from time import monotonic

from opentelemetry import metrics, trace
from opentelemetry.trace import StatusCode

from .contracts import Error, Usage


class Telemetry:
    def __init__(self, *, tracer=None, meter=None):
        self.tracer = tracer or trace.get_tracer("shira.agent")
        meter = meter or metrics.get_meter("shira.agent")
        self.latency = meter.create_histogram("shira.llm.duration", unit="s")
        self.attempts = meter.create_counter("shira.llm.attempts")
        self.tokens = meter.create_counter("shira.llm.tokens")

    @contextmanager
    def call(self, provider: str, model: str):
        labels = {"provider": provider, "model": model}
        with self.tracer.start_as_current_span(
            "shira.llm.complete", attributes=labels, record_exception=False, set_status_on_exception=False,
        ) as span:
            start = monotonic()
            stats = {"attempts": 0, "prompt": 0, "completion": 0, "total": 0, "reasoning": 0}
            try:
                yield stats
            finally:
                duration = monotonic() - start
                category = stats.pop("error", "ok")
                labels["outcome"] = category
                span.set_attributes({**stats, "retries": max(0, stats["attempts"] - 1),
                                     "duration_seconds": duration, "outcome": category,
                                     "budget_exhausted": category == Error.BUDGET.value})
                if category != "ok":
                    span.set_status(StatusCode.ERROR)
                self.latency.record(duration, labels)
                self.attempts.add(stats["attempts"], labels)
                for key in ("prompt", "completion", "total", "reasoning"):
                    self.tokens.add(stats[key], {**labels, "kind": key})


def record_usage(stats: dict, usage: Usage):
    stats["prompt"] += usage.prompt or 0
    stats["completion"] += usage.completion or 0
    stats["total"] += max(usage.total or 0, (usage.prompt or 0) + (usage.completion or 0))
    stats["reasoning"] += usage.reasoning or 0
