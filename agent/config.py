"""Local, immutable investigation limits. Credentials live only in the Groq adapter."""

from os import getenv
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator

from .contracts import Error, LLMError


class Settings(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid", hide_input_in_errors=True,
                              revalidate_instances="always")
    model: Literal["openai/gpt-oss-120b"] = "openai/gpt-oss-120b"
    reasoning_effort: Literal["low", "medium", "high"] = "medium"
    max_completion_tokens: int = Field(default=1024, ge=1, le=32768)
    timeout_seconds: float = Field(default=30.0, gt=0, le=120)
    max_attempts: int = Field(default=10, ge=1, le=10)
    max_tokens: int = Field(default=32000, ge=1, le=1000000)
    max_retries: int = Field(default=2, ge=0, le=4)
    max_retry_delay: float = Field(default=8.0, gt=0, le=60)

    @model_validator(mode="after")
    def check_budget(self):
        if self.max_completion_tokens >= self.max_tokens:
            raise ValueError("Token budget must leave room for input")
        return self

    @classmethod
    def from_env(cls):
        values = {}
        try:
            for field, info in cls.model_fields.items():
                value = getenv("SHIRA_LLM_" + field.upper())
                if value is not None:
                    values[field] = info.annotation(value) if info.annotation in (int, float) else value
            return cls(**values)
        except ValueError:
            pass
        raise LLMError(Error.INVALID_REQUEST)


def groq_key() -> SecretStr:
    value = getenv("GROQ_API_KEY")
    if not value or not value.isascii() or not value.isprintable() or any(c.isspace() for c in value):
        raise LLMError(Error.AUTHENTICATION)
    return SecretStr(value)
