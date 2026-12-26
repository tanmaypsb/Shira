"""Provider-neutral messages, validation and completion data."""

from dataclasses import dataclass
from enum import StrEnum
import json
import re
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field


class Error(StrEnum):
    AUTHENTICATION = "authentication"
    PERMISSION = "permission"
    INVALID_REQUEST = "invalid_request"
    STRUCTURED_OUTPUT = "structured_output_failed"
    UNSUPPORTED = "unsupported"
    RATE_LIMIT = "rate_limit"
    QUOTA = "quota_exhausted"
    TIMEOUT = "timeout"
    TEMPORARY = "temporary"
    MALFORMED = "malformed"
    TOKEN_LIMIT = "token_limit"
    VALIDATION = "validation"
    BUDGET = "budget_exhausted"
    REPLAY_MISMATCH = "replay_mismatch"
    REPLAY_EXHAUSTED = "replay_exhausted"

    @property
    def retryable(self) -> bool:
        return self in (Error.RATE_LIMIT, Error.TEMPORARY, Error.TIMEOUT)


class LLMError(Exception):
    def __init__(self, category: Error, *, retry_after: float | None = None):
        super().__init__(category.value)
        self.category = category
        self.retry_after = retry_after
        self.usage: Usage | None = None
        self.diagnostic: ProviderDiagnostic | None = None


class Schema(BaseModel):
    """Base for caller-owned structured outputs and tool arguments."""
    model_config = ConfigDict(strict=True, extra="forbid", hide_input_in_errors=True)


ProviderCode = Literal["insufficient_quota", "quota_exceeded", "billing_hard_limit_reached",
                       "unsupported_parameter", "unsupported_value", "model_not_supported",
                       "json_validate_failed"]


class ProviderDiagnostic(Schema):
    """Safe failure metadata only. Retryability describes the class, independently of the retry budget."""
    model_config = ConfigDict(frozen=True, revalidate_instances="always")
    category: Error | Literal["unknown"]
    stage: Literal["http_error", "transport", "response_read", "response_guard", "response_validation",
                   "sdk_normalization", "completion_normalization", "unknown"]
    retryable: bool | None = None
    http_status: int | None = Field(default=None, ge=100, le=599)
    provider_code: ProviderCode | None = None
    retry_after_seconds: float | None = Field(default=None, ge=0, allow_inf_nan=False)

    @classmethod
    def from_error(cls, error: LLMError, stage: str, *, http_status=None, provider_code=None):
        try:
            return cls(category=error.category, stage=stage, retryable=error.category.retryable,
                       http_status=http_status, provider_code=provider_code, retry_after_seconds=error.retry_after)
        except (ValueError, TypeError, OverflowError):
            # Invalid optional metadata must never obscure the original failure.
            return cls(category=error.category, stage="unknown", retryable=error.category.retryable)


@dataclass(frozen=True, repr=False)
class Message:
    role: Literal["system", "user", "assistant"]
    content: str


@dataclass(frozen=True, repr=False)
class Tool:
    name: str
    description: str
    arguments: type[Schema]


def _schema(model: type[Schema]) -> dict:
    if not isinstance(model, type) or not issubclass(model, Schema) or model.model_config.get("extra") != "forbid":
        raise LLMError(Error.UNSUPPORTED)
    schema = model.model_json_schema()
    if schema.get("type") != "object" or set(schema.get("required", [])) != set(schema.get("properties", {})):
        raise LLMError(Error.UNSUPPORTED)
    return schema


@dataclass(frozen=True, repr=False)
class Request:
    messages: tuple[Message, ...]
    schema: type[Schema] | None = None
    tools: tuple[Tool, ...] = ()

    def __post_init__(self):
        if not isinstance(self.messages, tuple) or not self.messages or any(
            not isinstance(m, Message) or m.role not in ("user", "assistant", "system")
            or not isinstance(m.content, str) or not m.content.strip() for m in self.messages
        ):
            raise LLMError(Error.INVALID_REQUEST)
        if not isinstance(self.tools, tuple) or (self.tools and self.schema is not None):
            raise LLMError(Error.UNSUPPORTED)
        names = set()
        for tool in self.tools:
            if (not isinstance(tool, Tool) or not isinstance(tool.name, str)
                    or not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", tool.name)
                    or tool.name in names or not isinstance(tool.description, str) or not tool.description.strip()):
                raise LLMError(Error.INVALID_REQUEST)
            names.add(tool.name)
            _schema(tool.arguments)
        if self.schema is not None:
            _schema(self.schema)

    def payload(self) -> dict:
        result = {"messages": [{"role": m.role, "content": m.content} for m in self.messages]}
        if self.schema is not None:
            result["schema"] = _schema(self.schema)
        if self.tools:
            result["tools"] = [{"name": t.name, "description": t.description,
                                "parameters": _schema(t.arguments)} for t in self.tools]
        return result


class Usage(Schema):
    prompt: int | None = Field(default=None, ge=0)
    completion: int | None = Field(default=None, ge=0)
    total: int | None = Field(default=None, ge=0)
    reasoning: int | None = Field(default=None, ge=0)
    malformed: bool = Field(default=False, exclude=True)


class RawCall(Schema):
    id: str
    name: str
    arguments: str


class Reply(Schema):
    """Unvalidated output from one attempt, with no provider objects or reasoning."""
    finish: str
    text: str | None = None
    calls: list[RawCall] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)
    remaining_requests: int | None = Field(default=None, ge=0)
    remaining_tokens: int | None = Field(default=None, ge=0)
    http_status: int | None = Field(default=None, ge=100, le=599, exclude=True)


@dataclass(frozen=True, repr=False)
class ToolCall:
    id: str
    name: str
    arguments: Schema


@dataclass(frozen=True, repr=False)
class Completion:
    provider: str
    model: str
    finish: str
    usage: Usage
    attempts: int
    content: str | Schema | None
    calls: tuple[ToolCall, ...]
    remaining_requests: int | None
    remaining_tokens: int | None


class Provider(Protocol):
    name: str
    model: str

    async def attempt(self, request: Request) -> Reply: ...


def _unique(pairs):
    result = dict(pairs)
    if len(pairs) != len(result):
        raise ValueError("Duplicate field")
    return result


def _parse(model: type[Schema], text: str) -> Schema:
    try:
        obj = json.loads(text, object_pairs_hook=_unique)
        if not isinstance(obj, dict):
            raise ValueError("Expected object")
        json.dumps(obj, allow_nan=False)
        return model.model_validate(obj, strict=True)
    except (ValueError, TypeError, OverflowError, RecursionError):
        pass
    raise LLMError(Error.VALIDATION)


def normalize(request: Request, reply: Reply, provider: Provider, attempts: int) -> Completion:
    # Groq explicitly reports a token cutoff via length. Never parse a partial answer.
    if reply.http_status == 200 and reply.finish == "length":
        raise LLMError(Error.TOKEN_LIMIT)
    if reply.finish not in ("stop", "tool_calls"):
        raise LLMError(Error.MALFORMED)
    calls = []
    content = None
    if reply.finish == "tool_calls":
        if not request.tools or not reply.calls or (reply.text and reply.text.strip()):
            raise LLMError(Error.MALFORMED)
        allowed = {t.name: t.arguments for t in request.tools}
        seen = set()
        for call in reply.calls:
            if not call.id.strip() or call.id in seen or call.name not in allowed:
                raise LLMError(Error.VALIDATION)
            seen.add(call.id)
            calls.append(ToolCall(call.id, call.name, _parse(allowed[call.name], call.arguments)))
    else:
        if reply.calls or not reply.text or not reply.text.strip():
            raise LLMError(Error.MALFORMED)
        content = _parse(request.schema, reply.text) if request.schema else reply.text
    return Completion(provider.name, provider.model, reply.finish, reply.usage, attempts, content, tuple(calls),
                      reply.remaining_requests, reply.remaining_tokens)
