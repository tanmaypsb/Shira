"""Explicit BYOK selection. No SDK, fallback, automatic retries or native tool calls."""

import json
import logging
import os
import re
from typing import Literal
from urllib.parse import urlsplit

import httpx
from pydantic import Field, model_validator

from agent.contracts import Error, LLMError, Reply, Usage, _unique
from .contracts import Record


class Model(Record):
    provider: Literal["groq", "openai-compatible"]
    model: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}$")
    endpoint: str | None = Field(default=None, max_length=300)
    key_env: str = Field(pattern=r"^(GROQ_API_KEY|OPENAI_API_KEY|SHIRA_LLM_[A-Z0-9_]+_KEY)$")
    context_tokens: int = Field(ge=2048, le=2000000)
    completion_tokens: int = Field(default=1024, ge=256, le=4096)
    strict_json_schema: bool
    reasoning_effort: Literal["low", "medium", "high"] | None = None

    @model_validator(mode="after")
    def validate_capabilities(self):
        if not self.strict_json_schema or self.completion_tokens >= self.context_tokens:
            raise ValueError("Structured output and sufficient context required")
        if self.provider == "groq":
            if self.endpoint or self.key_env == "OPENAI_API_KEY":
                raise ValueError("Invalid Groq binding")
        else:
            url = urlsplit(self.endpoint or "")
            if (url.scheme != "https" or not url.hostname or url.username or url.password
                    or url.query or url.fragment or url.geturl() != self.endpoint
                    or not re.fullmatch(r"/[A-Za-z0-9_./-]*chat/completions", url.path)
                    or ".." in url.path or "//" in url.path or self.key_env == "GROQ_API_KEY"):
                raise ValueError("Expected an explicit HTTPS chat completion endpoint")
        return self


def usage(data):
    raw = data.get("usage")
    if raw is None:
        return Usage()
    if not isinstance(raw, dict):
        raise ValueError("Invalid usage")
    details = raw.get("completion_tokens_details") or {}
    return Usage(prompt=raw.get("prompt_tokens"), completion=raw.get("completion_tokens"),
                 total=raw.get("total_tokens"), reasoning=details.get("reasoning_tokens"))


class ChatProvider:
    """The existing provider protocol is shared with offline mocks and replay."""

    def __init__(self, model: Model):
        self.config = Model.model_validate(model)
        self.name = model.provider
        self.model = model.model

    async def attempt(self, request):
        config = self.config
        key = os.getenv(config.key_env, "")
        if not re.fullmatch(r"[A-Za-z0-9._~+/=-]{1,2048}", key):
            raise LLMError(Error.AUTHENTICATION)
        if (request.schema is None or request.tools
                or any(logging.getLogger(name).isEnabledFor(logging.DEBUG) for name in ("httpx", "httpcore"))):
            raise LLMError(Error.UNSUPPORTED)
        payload = request.payload()
        body = {"model": self.model, "messages": payload["messages"], "stream": False,
                "max_completion_tokens": config.completion_tokens,
                "response_format": {"type": "json_schema", "json_schema": {
                    "name": request.schema.__name__, "strict": True, "schema": payload["schema"]}}}
        if config.reasoning_effort:
            body["reasoning_effort"] = config.reasoning_effort
        if self.name == "groq" and self.model.startswith("openai/gpt-oss-"):
            body["include_reasoning"] = False
        url = config.endpoint or "https://api.groq.com/openai/v1/chat/completions"
        try:
            async with httpx.AsyncClient(trust_env=False, follow_redirects=False, timeout=30) as client:
                async with client.stream("POST", url, json=body, headers={"Authorization": "Bearer " + key}) as response:
                    if response.status_code != 200:
                        raise LLMError({401: Error.AUTHENTICATION, 403: Error.PERMISSION,
                                        429: Error.RATE_LIMIT}.get(response.status_code, Error.INVALID_REQUEST))
                    data = bytearray()
                    async for chunk in response.aiter_raw(8192):
                        data.extend(chunk)
                        if len(data) > 131072:
                            raise LLMError(Error.MALFORMED)
            result = json.loads(data, object_pairs_hook=_unique)
            if result["model"] != self.model or len(result["choices"]) != 1:
                raise LLMError(Error.MALFORMED)
            choice = result["choices"][0]
            message = choice["message"]
            if (message["role"] != "assistant" or message.get("tool_calls") or message.get("function_call")
                    or message.get("refusal") or key in (message.get("content") or "")):
                raise LLMError(Error.MALFORMED)
            return Reply(finish=choice["finish_reason"], text=message["content"],
                         usage=usage(result), http_status=200)
        except httpx.TimeoutException:
            raise LLMError(Error.TIMEOUT) from None
        except httpx.HTTPError:
            raise LLMError(Error.TEMPORARY) from None
        except (KeyError, TypeError, AttributeError, ValueError, OverflowError, RecursionError):
            raise LLMError(Error.MALFORMED) from None
