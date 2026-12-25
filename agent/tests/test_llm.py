"""Deterministic contract, accounting, privacy and cancellation checks."""

import asyncio
from pathlib import Path
from unittest.mock import Mock

from langsmith import tracing_context
from langsmith.utils import tracing_is_enabled
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic import ValidationError
import pytest

from agent.budget import estimate
from agent.config import Settings, groq_key
from agent.contracts import Error, LLMError, Message, RawCall, Reply, Request, Schema, Usage
from agent.llm import LLM, retry_delay
from agent.offline import MockProvider, ReplayProvider
from agent.smoke import Color, probes, run
from agent.telemetry import Telemetry

TEXT, STRUCTURED, TOOL = [p for _, p in probes()]
GOOD = Reply(finish="stop", text="blue", usage=Usage(prompt=10, completion=5, total=15, reasoning=2))
FIXTURE = Path(__file__).parent / "fixtures/replay-v1.json"


def invoke(reply, req=TEXT):
    return asyncio.run(LLM(MockProvider(reply), Settings()).complete(req))


@pytest.mark.parametrize("fields", [
    {"max_attempts": 11}, {"max_attempts": True}, {"max_retries": -1}, {"max_tokens": 10},
    {"timeout_seconds": float("inf")}, {"max_retry_delay": 0}, {"max_completion_tokens": 0},
    {"model": "other"}, {"reasoning_effort": "unknown"}, {"api_key": "sensitive"},
])
def test_settings_reject_invalid_values(fields):
    with pytest.raises(ValidationError) as caught:
        Settings(**fields)
    assert "sensitive" not in str(caught.value)


def test_environment_and_redaction(monkeypatch, capsys):
    monkeypatch.setenv("SHIRA_LLM_MAX_ATTEMPTS", "5")
    monkeypatch.setenv("SHIRA_LLM_TIMEOUT_SECONDS", "1.5")
    assert Settings.from_env() == Settings(max_attempts=5, timeout_seconds=1.5)
    monkeypatch.setenv("SHIRA_LLM_MAX_ATTEMPTS", "synthetic-private")
    with pytest.raises(LLMError) as caught:
        Settings.from_env()
    assert "synthetic-private" not in str(caught.value)
    assert asyncio.run(run()) == 1
    assert '"attempts": 0' in capsys.readouterr().out
    monkeypatch.setenv("GROQ_API_KEY", "synthetic-private")
    assert "synthetic-private" not in repr(groq_key())
    monkeypatch.setenv("GROQ_API_KEY", "bad key")
    with pytest.raises(LLMError, match="authentication"):
        groq_key()


def test_unsafe_settings_copy_and_unexpected_provider_failure():
    settings = Settings().model_copy(update={"max_attempts": 11})
    with pytest.raises(LLMError, match="invalid_request"):
        LLM(MockProvider(), settings)

    class Broken(MockProvider):
        async def attempt(self, request):
            raise RuntimeError("private-provider-body")

    llm = LLM(Broken(), Settings())
    with pytest.raises(LLMError, match="malformed") as caught:
        asyncio.run(llm.complete(TEXT))
    assert "private" not in str(caught.value)
    assert llm.budget.totals.attempts == llm.budget.totals.unknown_usage == 1


@pytest.mark.parametrize("text", [
    "{}", '{"color":1}', '{"color":"blue","extra":1}', "not json", '{"color":',
    '{"color":"blue","color":"red"}', '{"color":NaN}', "null", "[]",
])
def test_invalid_structured_output(text):
    with pytest.raises(LLMError, match="validation"):
        invoke(Reply(finish="stop", text=text), STRUCTURED)


@pytest.mark.parametrize("finish,text", [("stop", ""), ("stop", " "), ("stop", None),
                                        ("length", '{"color":"blue"}'), ("content_filter", "ok")])
def test_empty_or_truncated(finish, text):
    with pytest.raises(LLMError, match="malformed"):
        invoke(Reply(finish=finish, text=text), STRUCTURED)


def test_schema_and_request_modes():
    assert invoke(Reply(finish="stop", text='{"color":"blue"}'), STRUCTURED).content == Color(color="blue")
    assert invoke(GOOD).content == "blue"
    with pytest.raises(LLMError, match="unsupported"):
        Request(TEXT.messages, schema=Color, tools=TOOL.tools)
    with pytest.raises(LLMError, match="unsupported"):
        Request(TEXT.messages, schema=dict)
    with pytest.raises(LLMError, match="invalid_request"):
        Request((Message("user", " "),))
    with pytest.raises(LLMError, match="invalid_request"):
        Request(TEXT.messages, tools=TOOL.tools * 2)

    class OptionalField(Schema):
        color: str = "blue"

    with pytest.raises(LLMError, match="unsupported"):
        Request(TEXT.messages, schema=OptionalField)


@pytest.mark.parametrize("name,args", [("unknown", "{}"), ("suggest_color", "{}"),
                                        ("suggest_color", '{"color":false}'), ("suggest_color", "bad")])
def test_invalid_tool_requests(name, args):
    reply = Reply(finish="tool_calls", calls=[RawCall(id="1", name=name, arguments=args)])
    with pytest.raises(LLMError, match="validation"):
        invoke(reply, TOOL)


def test_native_calls_stay_data():
    call = RawCall(id="1", name="suggest_color", arguments='{"color":"blue"}')
    result = invoke(Reply(finish="tool_calls", calls=[call]), TOOL)
    assert result.content is None and result.calls[0].arguments == Color(color="blue")
    with pytest.raises(LLMError, match="validation"):
        invoke(Reply(finish="tool_calls", calls=[call, call]), TOOL)
    with pytest.raises(LLMError, match="malformed"):
        invoke(Reply(finish="tool_calls", calls=[call]), TEXT)


def test_replay_matching_and_exhaustion():
    async def exercise():
        llm = LLM(ReplayProvider(FIXTURE), Settings())
        with pytest.raises(LLMError, match="replay_mismatch"):
            await llm.complete(STRUCTURED)
        results = [await llm.complete(q) for q in (TEXT, STRUCTURED, TOOL)]
        assert results[0].content == results[1].content.color == results[2].calls[0].arguments.color == "blue"
        assert llm.budget.totals.total == 94 and llm.budget.totals.reasoning == 2
        with pytest.raises(LLMError, match="replay_exhausted"):
            await llm.complete(TEXT)

    asyncio.run(exercise())


@pytest.mark.parametrize("data", ['{"version":2,"entries":[]}', '{"version":1,"entries":[]}',
                                   '{"version":1,"reasoning":"private","entries":[]}', 'bad'])
def test_invalid_replay(tmp_path, data):
    path = tmp_path / "bad.json"
    path.write_text(data)
    with pytest.raises(LLMError, match="validation"):
        ReplayProvider(path)


def test_token_reconciliation_and_preflight():
    amount = estimate(TEXT) + 128
    settings = Settings(max_completion_tokens=128, max_tokens=amount)
    llm = LLM(MockProvider(GOOD, GOOD), settings)
    assert asyncio.run(llm.complete(TEXT)).usage == GOOD.usage
    assert llm.budget.totals.charged == 15
    with pytest.raises(LLMError, match="budget_exhausted"):
        asyncio.run(llm.complete(TEXT))
    assert llm.budget.totals.attempts == 1
    assert estimate(TOOL) > estimate(TEXT) and estimate(STRUCTURED) > estimate(TEXT)


@pytest.mark.parametrize("usage", [Usage(), Usage(total=5), Usage(prompt=0, completion=0, total=0),
                                   Usage(prompt=3, completion=4),
                                   Usage(prompt=2, completion=3, total=4), Usage(reasoning=20)])
def test_incomplete_usage_is_conservatively_charged(usage):
    llm = LLM(MockProvider(Reply(finish="stop", text="blue", usage=usage)), Settings())
    asyncio.run(llm.complete(TEXT))
    assert llm.budget.totals.charged == estimate(TEXT) + 1024
    assert llm.budget.totals.unknown_usage == 1


def test_overrun_is_recorded_and_blocked():
    usage = Usage(prompt=40000, completion=7, total=40007)
    llm = LLM(MockProvider(Reply(finish="stop", text="blue", usage=usage)), Settings())
    for _ in range(2):
        with pytest.raises(LLMError, match="budget_exhausted"):
            asyncio.run(llm.complete(TEXT))
    assert llm.budget.totals.attempts == 1 and llm.budget.totals.charged == 40007


@pytest.mark.parametrize("usage,expected", [
    (Usage(prompt=5000), 5000 + 1024),
    (Usage(completion=5000), estimate(TEXT) + 5000),
    (Usage(prompt=5000, completion=2, total=7), 5000 + 1024),
    (Usage(prompt=10, completion=2, total=12, reasoning=5000), estimate(TEXT) + 5000),
    (Usage(total=15000), 15000),
    (Usage(prompt=5000, completion=1200, total=6200, reasoning=1000), 6200),
    (Usage(prompt=10, completion=5, total=15, malformed=True), estimate(TEXT) + 1024),
])
def test_partial_and_inconsistent_usage_preserves_component_reservations(usage, expected):
    llm = LLM(MockProvider(Reply(finish="stop", text="blue", usage=usage)), Settings())
    asyncio.run(llm.complete(TEXT))
    assert llm.budget.totals.charged == expected
    assert llm.budget.totals.reasoning == (usage.reasoning or 0)


def test_partial_overrun_blocks_followup():
    llm = LLM(MockProvider(Reply(finish="stop", text="blue", usage=Usage(prompt=31500)), GOOD), Settings())
    for _ in range(2):
        with pytest.raises(LLMError, match="budget_exhausted"):
            asyncio.run(llm.complete(TEXT))
    assert llm.budget.totals.prompt == 31500
    assert llm.budget.totals.charged == 32524 and llm.budget.totals.attempts == 1


def test_cancellation_during_backoff_keeps_failed_attempt_only():
    async def exercise():
        waiting = asyncio.Event()

        async def pause(delay):
            waiting.set()
            await asyncio.Event().wait()

        llm = LLM(MockProvider(LLMError(Error.TEMPORARY), GOOD), Settings(), sleep=pause)
        task = asyncio.create_task(llm.complete(TEXT))
        await waiting.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert llm.budget.totals.attempts == 1
        assert llm.budget.totals.charged == estimate(TEXT) + 1024

    asyncio.run(exercise())


def test_concurrent_attempt_and_token_limits():
    async def exercise():
        class Delayed(MockProvider):
            async def attempt(self, request):
                await asyncio.sleep(0)
                return await super().attempt(request)

        for settings in (Settings(max_attempts=2), Settings(max_tokens=2 * (estimate(TEXT) + 1024))):
            llm = LLM(Delayed(*([GOOD] * 8)), settings)
            results = await asyncio.gather(*(llm.complete(TEXT) for _ in range(8)), return_exceptions=True)
            assert sum(isinstance(x, LLMError) and x.category == Error.BUDGET for x in results) == 6
            assert llm.budget.totals.attempts == 2 and llm.budget.totals.charged == 30

    asyncio.run(exercise())


@pytest.mark.parametrize("category", [Error.AUTHENTICATION, Error.PERMISSION, Error.INVALID_REQUEST,
                                      Error.UNSUPPORTED, Error.QUOTA, Error.MALFORMED, Error.VALIDATION])
def test_permanent_failures_do_not_retry(category):
    llm = LLM(MockProvider(LLMError(category), GOOD), Settings())
    with pytest.raises(LLMError) as caught:
        asyncio.run(llm.complete(TEXT))
    assert caught.value.category == category and llm.budget.totals.attempts == 1


def test_bounded_retry_and_guidance(monkeypatch):
    monkeypatch.setattr("agent.llm.uniform", lambda low, high: high)
    waits = []

    async def pause(delay):
        waits.append(delay)

    failures = [LLMError(Error.TEMPORARY)] * 3
    llm = LLM(MockProvider(*failures, GOOD), Settings(max_retries=2), sleep=pause)
    with pytest.raises(LLMError, match="temporary"):
        asyncio.run(llm.complete(TEXT))
    assert waits == [0.5, 1] and llm.budget.totals.attempts == 3
    assert llm.budget.totals.charged == 3 * (estimate(TEXT) + 1024)
    assert retry_delay(LLMError(Error.RATE_LIMIT, retry_after=20), 0, Settings()) is None
    limited = LLM(MockProvider(*failures), Settings(max_attempts=1), sleep=pause)
    with pytest.raises(LLMError, match="budget_exhausted"):
        asyncio.run(limited.complete(TEXT))
    assert limited.budget.totals.attempts == 1


def test_timeout_and_cancellation():
    async def exercise():
        started = asyncio.Event()

        class Hanging(MockProvider):
            async def attempt(self, request):
                started.set()
                await asyncio.Event().wait()

        llm = LLM(Hanging(), Settings(timeout_seconds=0.01, max_retries=0))
        with pytest.raises(LLMError, match="timeout"):
            await llm.complete(TEXT)
        started.clear()
        task = asyncio.create_task(llm.complete(TEXT))
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert llm.budget.totals.attempts == llm.budget.totals.unknown_usage == 2
        assert llm.budget.totals.charged == 2 * (estimate(TEXT) + 1024)

    asyncio.run(exercise())


def test_telemetry_no_evidence_or_reasoning_and_tracing_restored():
    sdk = TracerProvider()
    exporter = InMemorySpanExporter()
    sdk.add_span_processor(SimpleSpanProcessor(exporter))
    meter = Mock()
    telemetry = Telemetry(tracer=sdk.get_tracer("test"), meter=meter)
    private = Request((Message("user", "synthetic-private-prompt"),))
    llm = LLM(MockProvider(Reply(finish="stop", text="private-body", usage=GOOD.usage)),
              Settings(max_attempts=1), telemetry=telemetry)
    with tracing_context(enabled=True):
        asyncio.run(llm.complete(private))
        with pytest.raises(LLMError, match="budget_exhausted"):
            asyncio.run(llm.complete(private))
        assert tracing_is_enabled()
    first, second = exporter.get_finished_spans()
    assert first.attributes["total"] == 15 and first.attributes["reasoning"] == 2
    assert second.attributes["budget_exhausted"] and second.attributes["attempts"] == 0
    assert not first.events and not second.events
    assert "private" not in first.to_json() + second.to_json() + str(meter.mock_calls)
    sdk.shutdown()
