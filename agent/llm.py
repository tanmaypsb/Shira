"""One LLM session and one shared budget per investigation."""

import asyncio
from math import isfinite
from random import uniform

from langsmith import tracing_context

from .budget import Budget
from .config import Settings
from .contracts import Completion, Error, LLMError, Provider, ProviderDiagnostic, Reply, Request, Usage, normalize
from .telemetry import Telemetry, record_usage


def retry_delay(error: LLMError, retry: int, settings: Settings) -> float | None:
    if not error.category.retryable or retry >= settings.max_retries:
        return None
    guidance = error.retry_after or 0.0
    if not isfinite(guidance) or guidance < 0 or guidance > settings.max_retry_delay:
        return None
    window = min(settings.max_retry_delay, 0.5 * 2**retry)
    return max(guidance, uniform(0, window))


class LLM:
    def __init__(self, provider: Provider, settings: Settings, *, telemetry=None, sleep=asyncio.sleep):
        try:
            settings = Settings.model_validate(settings)
        except ValueError:
            settings = None
        if settings is None:
            raise LLMError(Error.INVALID_REQUEST)
        if getattr(provider, "settings", settings) != settings:
            raise LLMError(Error.INVALID_REQUEST)
        self.provider = provider
        self.settings = settings
        self.budget = Budget(settings)
        self.last_usage: Usage | None = None
        self.telemetry = telemetry or Telemetry()
        self.sleep = sleep

    async def complete(self, request: Request) -> Completion:
        with tracing_context(enabled=False, parent=False), self.telemetry.call(
            self.provider.name, self.provider.model,
        ) as stats:
            try:
                return await self._run(request, stats)
            except LLMError as error:
                stats["error"] = error.category.value
                raise
            except asyncio.CancelledError:
                stats["error"] = "cancelled"
                raise

    async def _run(self, request: Request, stats: dict) -> Completion:
        while True:
            reserved = self.budget.reserve(request)
            stats["attempts"] += 1
            usage = Usage()
            failure = None
            reply = None
            try:
                async with asyncio.timeout(self.settings.timeout_seconds):
                    reply = await self.provider.attempt(request)
                usage = reply.usage
                result = normalize(request, reply, self.provider, stats["attempts"])
            except TimeoutError:
                failure = LLMError(Error.TIMEOUT)
            except LLMError as error:
                failure = error
                if error.usage is not None:
                    usage = error.usage
            except Exception:
                # A misbehaving adapter must not leak provider diagnostics through the session.
                failure = LLMError(Error.MALFORMED)
            finally:
                self.last_usage = usage
                record_usage(stats, usage)
                self.budget.reconcile(reserved, usage)
            if failure is None:
                return result
            if isinstance(reply, Reply) and failure.category in (Error.MALFORMED, Error.TOKEN_LIMIT):
                failure.diagnostic = ProviderDiagnostic.from_error(
                    failure, "completion_normalization", http_status=reply.http_status)
            delay = retry_delay(failure, stats["attempts"] - 1, self.settings)
            if delay is None:
                raise failure
            await self.sleep(delay)
