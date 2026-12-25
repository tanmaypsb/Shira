"""Deterministic providers for offline tests. No live recording or network fallback."""

from collections import deque
from hashlib import sha256
import json
from pathlib import Path
from threading import Lock
from typing import Literal

from pydantic import Field

from .contracts import Error, LLMError, Reply, Request, Schema, _unique


class MockProvider:
    name = "mock"
    model = "synthetic-v1"

    def __init__(self, *outcomes: Reply | LLMError):
        self._outcomes = deque(outcomes)

    async def attempt(self, request: Request) -> Reply:
        if not self._outcomes:
            raise LLMError(Error.REPLAY_EXHAUSTED)
        outcome = self._outcomes.popleft()
        if isinstance(outcome, LLMError):
            raise LLMError(outcome.category, retry_after=outcome.retry_after)
        return outcome.model_copy(deep=True)


def fingerprint(request: Request) -> str:
    payload = json.dumps(request.payload(), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(payload.encode()).hexdigest()


class _Entry(Schema):
    request_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    reply: Reply


class _Fixture(Schema):
    version: Literal[1]
    entries: list[_Entry] = Field(min_length=1)


class ReplayProvider:
    name = "replay"
    model = "synthetic-v1"

    def __init__(self, path: Path):
        try:
            data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique)
            fixture = _Fixture.model_validate(data)
        except (ValueError, OSError, RecursionError):
            fixture = None
        if fixture is None:
            raise LLMError(Error.VALIDATION)
        self._entries = deque(fixture.entries)
        self._lock = Lock()

    async def attempt(self, request: Request) -> Reply:
        with self._lock:
            if not self._entries:
                raise LLMError(Error.REPLAY_EXHAUSTED)
            if self._entries[0].request_sha256 != fingerprint(request):
                raise LLMError(Error.REPLAY_MISMATCH)
            return self._entries.popleft().reply.model_copy(deep=True)
