"""Async Groq adapter with a single, guarded HTTP send per attempt."""

from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from hashlib import sha256
import json
import logging
from math import isfinite
from os import getenv
from typing import get_args

import groq
import httpx
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langsmith import tracing_context

from .config import Settings, groq_key
from .contracts import Error, LLMError, ProviderCode, ProviderDiagnostic, RawCall, Reply, Request, Usage, _unique

BASE = "https://api.groq.com"
ROLES = {"system": SystemMessage, "user": HumanMessage, "assistant": AIMessage}


class _BoundedStream(httpx.AsyncByteStream):
    def __init__(self, stream):
        self.stream = stream

    async def __aiter__(self):
        remaining = 64 * 1024
        async for chunk in self.stream:
            remaining -= len(chunk)
            if remaining < 0:
                raise LLMError(Error.MALFORMED)
            yield chunk

    async def aclose(self):
        await self.stream.aclose()


def _retry_after(headers: httpx.Headers) -> float | None:
    value = headers.get("retry-after")
    if value is None:
        return None
    try:
        try:
            seconds = float(value)
        except ValueError:
            date = parsedate_to_datetime(value)
            if date.tzinfo is None:
                return None
            seconds = (date - datetime.now(timezone.utc)).total_seconds()
        if isfinite(seconds) and seconds >= 0:
            return seconds
    except (ValueError, OverflowError, TypeError):
        pass
    return None


def _remaining(headers: httpx.Headers, kind: str) -> int | None:
    value = headers.get("x-ratelimit-remaining-" + kind, "")
    return int(value) if value.isascii() and value.isdecimal() and len(value) <= 18 else None


def _http_error(status: int, headers: httpx.Headers, body: dict) -> LLMError:
    detail = body.get("error") if isinstance(body, dict) else None
    code = detail.get("code") if isinstance(detail, dict) else None
    if type(code) is not str or code not in get_args(ProviderCode):
        code = None
    if status == 401:
        category = Error.AUTHENTICATION
    elif status == 403:
        category = Error.PERMISSION
    elif code in ("insufficient_quota", "quota_exceeded", "billing_hard_limit_reached") or status == 402:
        category = Error.QUOTA
    elif status == 429:
        category = Error.RATE_LIMIT
    elif status == 400 and code == "json_validate_failed":
        category = Error.STRUCTURED_OUTPUT
    elif status in (404, 501) or code in ("unsupported_parameter", "unsupported_value", "model_not_supported"):
        category = Error.UNSUPPORTED
    elif status in (408, 504):
        category = Error.TIMEOUT
    elif status in (409, 498) or 500 <= status <= 599:
        category = Error.TEMPORARY
    else:
        category = Error.INVALID_REQUEST
    error = LLMError(category, retry_after=_retry_after(headers))
    error.diagnostic = ProviderDiagnostic.from_error(
        error, "http_error", http_status=status if 100 <= status <= 599 else None, provider_code=code)
    return error


def _usage(body: dict) -> Usage:
    raw = body.get("usage") if isinstance(body, dict) else None
    if raw is None:
        return Usage()
    if not isinstance(raw, dict):
        return Usage(malformed=True)
    details = raw.get("completion_tokens_details")
    malformed = details is not None and not isinstance(details, dict)
    counts = {
        "prompt": raw.get("prompt_tokens"), "completion": raw.get("completion_tokens"),
        "total": raw.get("total_tokens"),
        "reasoning": details.get("reasoning_tokens") if isinstance(details, dict) else None,
    }
    for name, value in counts.items():
        if value is not None and (type(value) is not int or value < 0):
            malformed = True
            counts[name] = None
    return Usage(**counts, malformed=malformed)


class _Exchange:
    """Keep only safe metadata and the exact final text or tool arguments."""

    def __init__(self, settings: Settings, *, baseline=False, expected=None, wire_sha256=None):
        self.settings = settings
        self.baseline = baseline
        self.expected = expected
        self.wire_sha256 = wire_sha256
        self.sent_bytes = 0
        self.sent = False
        self.failure = None
        self.http_status = None
        self.stage = "unknown"
        self.usage = Usage()
        self.reply = None

    async def send(self, request: httpx.Request):
        if (self.sent or request.method != "POST" or str(request.url) != BASE + "/openai/v1/chat/completions"
                or any(k.startswith("x-langsmith") for k in request.headers)):
            raise LLMError(Error.INVALID_REQUEST)
        if self.baseline:
            # Check the serialized SDK envelope before the first outbound byte.
            if len(request.content) > 12 * 1024 or len(request.content) + 320 > 12_000:
                raise LLMError(Error.BUDGET)
            if self.expected is not None:
                body = json.loads(request.content, object_pairs_hook=_unique)
                if (body.get("messages") != self.expected.payload()["messages"]
                        or body.get("response_format") != _options(self.expected)["response_format"]
                        or body.get("model") != self.settings.model
                        or body.get("max_completion_tokens") != self.settings.max_completion_tokens
                        or body.get("include_reasoning") is not False
                        or body.get("reasoning_effort") != self.settings.reasoning_effort
                        or body.get("temperature") != 0.7 or body.get("n") != 1
                        or body.get("service_tier") != "on_demand" or body.get("stop") is not None
                        or "reasoning_format" in body
                        or "tools" in body or "tool_choice" in body or body.get("stream") is not False):
                    raise LLMError(Error.INVALID_REQUEST)
            request.headers["accept-encoding"] = "identity"
        if self.wire_sha256 is not None and sha256(request.content).hexdigest() != self.wire_sha256:
            raise LLMError(Error.INVALID_REQUEST)
        self.sent_bytes = len(request.content)
        self.sent = True

    async def receive(self, response: httpx.Response):
        # Inspect before the SDK coerces missing counts or repairs tool JSON.
        self.http_status = response.status_code if 100 <= response.status_code <= 599 else None
        self.stage = "response_read"
        if self.baseline:
            if response.headers.get("content-encoding", "identity").lower() != "identity":
                self.stage = "response_guard"
                raise LLMError(Error.MALFORMED)
            if response.is_stream_consumed:
                if len(response.content) > 64 * 1024:
                    self.stage = "response_guard"
                    raise LLMError(Error.MALFORMED)
            else:
                response.stream = _BoundedStream(response.stream)
        try:
            body = json.loads(await response.aread(), object_pairs_hook=_unique)
        except LLMError:
            self.stage = "response_guard"
            raise
        except (ValueError, RecursionError):
            body = {}
        self.stage = "response_validation"
        self.usage = _usage(body)
        if response.status_code != 200:
            # HTTP status takes precedence over bad or missing metadata.
            self.failure = _http_error(response.status_code, response.headers, body)
            raise self.failure
        if self.usage.malformed:
            self.failure = LLMError(Error.MALFORMED)
            raise self.failure
        try:
            if body.get("model") != self.settings.model:
                raise ValueError
            [choice] = body["choices"]
            message = choice["message"]
            if (message["role"] != "assistant" or message.get("reasoning") or message.get("reasoning_content")
                    or message.get("executed_tools") or "<think>" in (message.get("content") or "").lower()
                    or message.get("function_call") or message.get("refusal")):
                raise ValueError
            calls = []
            raw_calls = message.get("tool_calls")
            if raw_calls is not None and not isinstance(raw_calls, list):
                raise ValueError
            for raw in raw_calls or []:
                if raw["type"] != "function":
                    raise ValueError
                fn = raw["function"]
                calls.append(RawCall(id=raw["id"], name=fn["name"], arguments=fn["arguments"]))
            self.reply = Reply(finish=choice["finish_reason"], text=message.get("content"), calls=calls,
                               http_status=self.http_status,
                               usage=self.usage, remaining_requests=_remaining(response.headers, "requests"),
                               remaining_tokens=_remaining(response.headers, "tokens"))
        except (ValueError, KeyError, TypeError, AttributeError, OverflowError):
            self.failure = LLMError(Error.MALFORMED)
        if self.failure:
            raise self.failure
        self.stage = "sdk_normalization"


def _options(request: Request) -> dict:
    payload = request.payload()
    if request.schema is not None:
        return {"response_format": {"type": "json_schema", "json_schema": {
            "name": request.schema.__name__, "strict": True, "schema": payload["schema"],
        }}}
    if request.tools:
        return {"tools": [{"type": "function", "function": tool} for tool in payload["tools"]],
                "tool_choice": "auto"}
    return {}


class GroqProvider:
    name = "groq"

    def __init__(self, settings: Settings, *, baseline=False, wire_sha256=None):
        self.settings = settings
        self.baseline = baseline
        self.wire_sha256 = wire_sha256
        self.model = settings.model
        self._key = groq_key()
        self._exchange = None

    @property
    def wire_sends(self):
        return int(self._exchange is not None and self._exchange.sent)

    @property
    def wire_bytes(self):
        return self._exchange.sent_bytes if self._exchange else 0

    async def attempt(self, request: Request) -> Reply:
        if (any(getenv(k) for k in ("GROQ_CUSTOM_HEADERS", "LANGSMITH_GATEWAY", "GROQ_LOG"))
                or any(logging.getLogger(k).isEnabledFor(logging.DEBUG) for k in ("groq", "httpx", "httpcore"))):
            raise LLMError(Error.INVALID_REQUEST)
        exchange = _Exchange(self.settings, baseline=self.baseline, expected=request if self.baseline else None,
                             wire_sha256=self.wire_sha256)
        self._exchange = exchange
        messages = [ROLES[m.role](content=m.content) for m in request.messages]
        try:
            with tracing_context(enabled=False, parent=False), httpx.Client(trust_env=False) as sync:
                async with httpx.AsyncClient(
                    trust_env=False, follow_redirects=False, timeout=self.settings.timeout_seconds,
                    event_hooks={"request": [exchange.send], "response": [exchange.receive]},
                ) as client:
                    model = ChatGroq(
                        model=self.model, api_key=self._key, base_url=BASE, http_client=sync,
                        http_async_client=client, timeout=self.settings.timeout_seconds, max_retries=0,
                        cache=False, streaming=False, reasoning_effort=self.settings.reasoning_effort,
                        model_kwargs={"max_completion_tokens": self.settings.max_completion_tokens,
                                      "include_reasoning": False},
                    )
                    # ChatGroq otherwise sends reasoning_format=null alongside include_reasoning.
                    response = await model.ainvoke(messages, reasoning_format=groq.omit, **_options(request))
                    if (not isinstance(response, AIMessage) or response.invalid_tool_calls
                            or exchange.reply is None or response.response_metadata.get("finish_reason")
                            != exchange.reply.finish):
                        raise LLMError(Error.MALFORMED)
                    return exchange.reply
        except (groq.APITimeoutError, httpx.TimeoutException):
            failure = LLMError(Error.TIMEOUT)
        except (groq.APIConnectionError, httpx.NetworkError):
            failure = LLMError(Error.TEMPORARY)
        except LLMError as error:
            failure = error
        except Exception:
            failure = LLMError(Error.MALFORMED)
        failure = exchange.failure or failure
        safe = LLMError(failure.category, retry_after=failure.retry_after)
        safe.usage = exchange.usage
        if exchange.stage == "unknown" and safe.category in (Error.TIMEOUT, Error.TEMPORARY):
            exchange.stage = "transport"
        safe.diagnostic = failure.diagnostic or ProviderDiagnostic.from_error(
            safe, exchange.stage, http_status=exchange.http_status)
        raise safe from None
