"""Exercise the real LangChain and Groq SDK against an offline HTTP transport."""

import asyncio
import json
import logging

import httpx
from langsmith import tracing_context
from langsmith.utils import tracing_is_enabled
import pytest

from agent.config import Settings
from agent.budget import estimate
from agent.contracts import Error, LLMError, Usage
from agent.groq import GroqProvider
from agent.llm import LLM
from agent.smoke import probes, run

KEY = "synthetic-credential-for-testing"
SETTINGS = Settings()
TEXT, STRUCTURED, TOOL = [p for _, p in probes()]


def body(**fields):
    return {"id": "synthetic", "model": SETTINGS.model, "created": 1, "object": "chat.completion",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "blue"}}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 7, "total_tokens": 27,
                      "completion_tokens_details": {"reasoning_tokens": 2}}, **fields}


def tool_body(args='{"color":"blue"}'):
    message = {"role": "assistant", "content": None, "tool_calls": [
        {"id": "synthetic-1", "type": "function", "function": {"name": "suggest_color", "arguments": args}}
    ]}
    return body(choices=[{"index": 0, "finish_reason": "tool_calls", "message": message}])


@pytest.fixture
def wire(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", KEY)
    requests = []
    outcomes = []

    async def respond(request):
        assert request.url == httpx.URL("https://api.groq.com/openai/v1/chat/completions")
        assert not tracing_is_enabled()
        requests.append(json.loads(request.content))
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        if isinstance(outcome, httpx.Response):
            return outcome
        return httpx.Response(200, json=outcome, headers={"x-ratelimit-remaining-requests": "7",
                                                           "x-ratelimit-remaining-tokens": "1000"})

    original = httpx.AsyncClient.__init__

    def init(self, **kwargs):
        assert not kwargs["follow_redirects"] and not kwargs["trust_env"]
        original(self, **kwargs, transport=httpx.MockTransport(respond))

    monkeypatch.setattr(httpx.AsyncClient, "__init__", init)
    return outcomes, requests


def test_real_adapter_wire_modes_and_usage(wire, monkeypatch, caplog):
    outcomes, requests = wire
    structured = body()
    structured["choices"][0]["message"]["content"] = '{"color":"blue"}'
    outcomes.extend([body(), structured, tool_body()])
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("GROQ_API_BASE", "https://example.invalid")
    llm = LLM(GroqProvider(SETTINGS), SETTINGS)
    with tracing_context(enabled=True):
        results = [asyncio.run(llm.complete(req)) for req in (TEXT, STRUCTURED, TOOL)]
        assert tracing_is_enabled()
    assert [r.finish for r in results] == ["stop", "stop", "tool_calls"]
    assert results[0].content == results[1].content.color == results[2].calls[0].arguments.color == "blue"
    assert results[0].usage == Usage(prompt=20, completion=7, total=27, reasoning=2)
    assert results[0].remaining_requests == 7 and results[0].remaining_tokens == 1000
    assert llm.budget.totals.total == 81 and llm.budget.totals.reasoning == 6
    for sent in requests:
        assert sent["model"] == SETTINGS.model and sent["reasoning_effort"] == "medium"
        assert sent["include_reasoning"] is False and sent["max_completion_tokens"] == 1024
        assert sent["stream"] is False and sent["n"] == 1
        assert "reasoning_format" not in sent
    assert "tools" not in requests[0] and "response_format" not in requests[0]
    assert requests[1]["response_format"]["json_schema"]["strict"] is True and "tools" not in requests[1]
    assert requests[2]["tools"][0]["function"]["name"] == "suggest_color" and "response_format" not in requests[2]
    assert KEY not in caplog.text and KEY not in repr(llm.provider)


@pytest.mark.parametrize("status,code,category", [
    (401, "invalid_api_key", Error.AUTHENTICATION), (403, "denied", Error.PERMISSION),
    (400, "invalid", Error.INVALID_REQUEST), (400, "unsupported_parameter", Error.UNSUPPORTED),
    (400, "json_validate_failed", Error.STRUCTURED_OUTPUT),
    (401, "json_validate_failed", Error.AUTHENTICATION),
    (422, "invalid", Error.INVALID_REQUEST), (429, "insufficient_quota", Error.QUOTA),
    (429, "rate_limit", Error.RATE_LIMIT), (503, "unavailable", Error.TEMPORARY),
    (504, "timeout", Error.TIMEOUT), (302, "redirect", Error.INVALID_REQUEST),
])
def test_error_mapping_and_no_sdk_retries(wire, status, code, category, caplog):
    outcomes, requests = wire
    outcomes.append(httpx.Response(status, json={"error": {"message": KEY, "code": code}},
                                   headers={"retry-after": "1", "location": "https://example.invalid"}))
    config = Settings(max_retries=0)
    llm = LLM(GroqProvider(config), config)
    with pytest.raises(LLMError) as caught:
        asyncio.run(llm.complete(TEXT))
    assert caught.value.category == category and caught.value.retry_after == 1
    diagnostic = caught.value.diagnostic.model_dump(mode="json", exclude_none=True)
    assert diagnostic == {
        "stage": "http_error", "category": category.value, "http_status": status,
        "retryable": category in (Error.TIMEOUT, Error.TEMPORARY, Error.RATE_LIMIT),
        "retry_after_seconds": 1.0,
        **({"provider_code": code} if code in ("insufficient_quota", "unsupported_parameter", "json_validate_failed") else {}),
    }
    assert KEY not in str(caught.value) and KEY not in caplog.text
    assert len(requests) == llm.budget.totals.attempts == 1


@pytest.mark.parametrize("header", [KEY, "NaN", "inf", "-5", "invalid date"])
def test_invalid_retry_guidance_is_omitted(wire, header, caplog):
    wire[0].append(httpx.Response(429, headers={"retry-after": header},
                                  json={"error": {"code": KEY, "message": KEY}}))
    config = Settings(max_retries=0, max_attempts=1)
    llm = LLM(GroqProvider(config, baseline=True), config)
    with pytest.raises(LLMError, match="rate_limit") as caught:
        asyncio.run(llm.complete(STRUCTURED))
    assert caught.value.retry_after is None
    assert caught.value.diagnostic.model_dump(mode="json", exclude_none=True) == {
        "category": "rate_limit", "http_status": 429, "retryable": True, "stage": "http_error",
    }
    assert KEY not in caplog.text and KEY not in caught.value.diagnostic.model_dump_json()
    assert len(wire[1]) == llm.budget.totals.attempts == llm.provider.wire_sends == 1
    assert llm.budget.totals.charged == estimate(STRUCTURED) + config.max_completion_tokens
    assert llm.budget.totals.unknown_usage == 1 and llm.last_usage == Usage()


@pytest.mark.parametrize("response", [
    body(choices=[]), body(model="unexpected"), body(choices=[{"message": {"role": "system"}}]),
    body(choices=[{"finish_reason": "stop", "message": {"role": "assistant", "reasoning": "private"}}]),
    body(choices=[{"finish_reason": "stop", "message": {"role": "assistant", "content": "<think>private"}}]),
    body(usage={"prompt_tokens": -5}), httpx.Response(200, content=b"bad-json"),
])
def test_bad_provider_response(wire, response):
    wire[0].append(response)
    llm = LLM(GroqProvider(SETTINGS), SETTINGS)
    with pytest.raises(LLMError, match="malformed"):
        asyncio.run(llm.complete(TEXT))
    assert llm.budget.totals.attempts == 1


def test_missing_usage_and_invalid_tool_arguments(wire):
    wire[0].extend([body(usage=None), tool_body("null")])
    llm = LLM(GroqProvider(SETTINGS), SETTINGS)
    assert asyncio.run(llm.complete(TEXT)).usage == Usage()
    assert llm.budget.totals.unknown_usage == 1
    with pytest.raises(LLMError, match="validation"):
        asyncio.run(llm.complete(TOOL))
    assert llm.budget.totals.total == 27


def test_retry_and_failed_attempt_accounting(wire):
    wire[0].extend([httpx.ReadTimeout("synthetic"), httpx.Response(429, headers={"retry-after": "2"}), body()])
    delays = []

    async def sleep(delay):
        delays.append(delay)

    llm = LLM(GroqProvider(SETTINGS), SETTINGS, sleep=sleep)
    assert asyncio.run(llm.complete(TEXT)).attempts == 3
    assert len(wire[1]) == 3 and llm.budget.totals.unknown_usage == 2
    assert len(delays) == 2 and 0 <= delays[0] <= 0.5 and delays[1] == 2


@pytest.mark.parametrize("usage,charged,unknown", [
    ({"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14,
      "completion_tokens_details": {"reasoning_tokens": 3}}, 14, 0),
    ({"prompt_tokens": 4000}, 5024, 1),
    ({"prompt_tokens": 4000, "completion_tokens": -1}, 5024, 1),
    ({"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14,
      "completion_tokens_details": {"reasoning_tokens": "invalid"}}, estimate(TEXT) + 1024, 1),
    (None, estimate(TEXT) + 1024, 1),
    ("bad", estimate(TEXT) + 1024, 1),
])
def test_http_error_retains_usage_and_classification(wire, usage, charged, unknown, caplog):
    wire[0].append(httpx.Response(403, json={"error": {"message": KEY}, "usage": usage}))
    llm = LLM(GroqProvider(SETTINGS), SETTINGS)
    with pytest.raises(LLMError, match="permission") as caught:
        asyncio.run(llm.complete(TEXT))
    assert KEY not in caplog.text and KEY not in str(caught.value)
    assert len(wire[1]) == llm.budget.totals.attempts == 1
    assert llm.budget.totals.charged == charged and llm.budget.totals.unknown_usage == unknown
    if not unknown:
        assert llm.budget.totals.reasoning == 3 and llm.budget.totals.total == 14


def test_http_error_usage_applies_before_retry(wire):
    wire[0].extend([httpx.Response(503, json={"usage": {"prompt_tokens": 31500}}), body()])
    llm = LLM(GroqProvider(SETTINGS), SETTINGS)
    with pytest.raises(LLMError, match="budget_exhausted"):
        asyncio.run(llm.complete(TEXT))
    assert len(wire[1]) == 1 and llm.budget.totals.charged == 32524


def test_malformed_error_body_preserves_status_without_leaking_data(wire, caplog):
    wire[0].append(httpx.Response(401, content=KEY.encode()))
    llm = LLM(GroqProvider(SETTINGS), SETTINGS)
    with pytest.raises(LLMError, match="authentication"):
        asyncio.run(llm.complete(TEXT))
    assert KEY not in caplog.text
    assert llm.budget.totals.charged == estimate(TEXT) + 1024


def test_debug_and_gateway_configuration_fail_closed(wire, monkeypatch):
    provider = GroqProvider(SETTINGS)
    for field in ("GROQ_CUSTOM_HEADERS", "LANGSMITH_GATEWAY", "GROQ_LOG"):
        with monkeypatch.context() as m:
            m.setenv(field, "enabled")
            with pytest.raises(LLMError, match="invalid_request"):
                asyncio.run(provider.attempt(TEXT))
    assert not wire[1]


def test_smoke_has_three_fixed_requests_and_no_tools_executed(wire, capsys):
    structured = body()
    structured["choices"][0]["message"]["content"] = '{"color":"blue"}'
    wire[0].extend([body(), structured, tool_body()])
    assert asyncio.run(run()) == 0
    output = capsys.readouterr().out
    assert KEY not in output and "blue" not in output
    assert [json.loads(s)["attempts"] for s in output.splitlines()] == [1, 2, 3]
    assert len(wire[1]) == 3


@pytest.mark.parametrize("text", ["red", "blue sky", "The word is blue"])
def test_smoke_rejects_wrong_text_and_stops(wire, capsys, text):
    response = body()
    response["choices"][0]["message"]["content"] = text
    wire[0].append(response)
    assert asyncio.run(run()) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["error"] == "validation" and report["totals"]["attempts"] == 1
    assert len(wire[1]) == 1
