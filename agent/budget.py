"""Atomic per-investigation reservations and reconciliation."""

from dataclasses import dataclass
import json
from threading import Lock

from .config import Settings
from .contracts import Error, LLMError, Request, Usage


@dataclass(frozen=True)
class Totals:
    attempts: int
    prompt: int
    completion: int
    total: int
    reasoning: int
    unknown_usage: int
    charged: int


def estimate(request: Request) -> int:
    # Byte length includes schemas and tool descriptions. Allow additional chat framing.
    encoded = json.dumps(request.payload(), ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    return len(encoded.encode()) + 256 + 32 * len(request.messages)


class Budget:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._lock = Lock()
        self._totals = Totals(0, 0, 0, 0, 0, 0, 0)

    @property
    def totals(self) -> Totals:
        with self._lock:
            return self._totals

    def reserve(self, request: Request) -> int:
        amount = estimate(request) + self.settings.max_completion_tokens
        with self._lock:
            t = self._totals
            if t.attempts >= self.settings.max_attempts or t.charged + amount > self.settings.max_tokens:
                raise LLMError(Error.BUDGET)
            self._totals = Totals(t.attempts + 1, t.prompt, t.completion, t.total,
                                  t.reasoning, t.unknown_usage, t.charged + amount)
        return amount

    def reconcile(self, reserved: int, usage: Usage) -> int:
        prompt, completion = usage.prompt or 0, usage.completion or 0
        observed = max(usage.total or 0, prompt + completion)
        complete = (not usage.malformed and prompt > 0 and completion > 0
                    and usage.total == prompt + completion and (usage.reasoning or 0) <= completion)
        if complete:
            charged = observed
        else:
            # Missing counts retain their own allowance even when the other side overruns.
            output_limit = self.settings.max_completion_tokens
            input_charge = max(reserved - output_limit, prompt)
            output_charge = max(output_limit, completion, usage.reasoning or 0)
            charged = max(observed, input_charge + output_charge)
        with self._lock:
            t = self._totals
            self._totals = Totals(t.attempts, t.prompt + prompt, t.completion + completion,
                                  t.total + observed, t.reasoning + (usage.reasoning or 0),
                                  t.unknown_usage + int(not complete), t.charged - reserved + charged)
            if self._totals.charged > self.settings.max_tokens:
                raise LLMError(Error.BUDGET)
        return charged
