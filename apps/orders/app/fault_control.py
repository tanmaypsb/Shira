"""Controlled fault injection for the Shira Orders service."""

from __future__ import annotations

import asyncio
import random
from dataclasses import dataclass
from typing import Any


SUPPORTED_FAULTS = {
    "latency",
    "http_500",
    "dependency_timeout",
    "service_unavailable",
    "slow_database",
    "database_connection_failure",
    "rate_limit",
    "intermittent_failure",
}


@dataclass(frozen=True, slots=True)
class FaultSettings:
    fault_id: str
    fault_type: str
    delay_ms: int = 500
    timeout_ms: int = 1000
    failure_probability: float = 0.5
    status_code: int = 500
    retry_after_seconds: int = 1
    target_component: str | None = None


class FaultController:
    """Holds one active fault configuration for this service process."""

    def __init__(self) -> None:
        self._active: FaultSettings | None = None
        self._lock = asyncio.Lock()

    async def enable(self, settings: FaultSettings) -> FaultSettings:
        if not settings.fault_id.strip():
            raise ValueError("fault_id cannot be empty")
        if settings.fault_type not in SUPPORTED_FAULTS:
            raise ValueError("Unsupported fault type")
        if not 0 <= settings.delay_ms <= 30_000:
            raise ValueError("delay_ms must be between 0 and 30000")
        if settings.timeout_ms < 0:
            raise ValueError("timeout_ms cannot be negative")
        if not 0 <= settings.failure_probability <= 1:
            raise ValueError("failure_probability must be between 0 and 1")
        if not 400 <= settings.status_code <= 599:
            raise ValueError("status_code must be between 400 and 599")
        if settings.retry_after_seconds < 0:
            raise ValueError("retry_after_seconds cannot be negative")

        async with self._lock:
            if self._active is not None:
                if self._active.fault_id == settings.fault_id:
                    self._active = settings
                    return settings
                raise ValueError(
                    f"Fault {self._active.fault_id} is already active"
                )
            self._active = settings

        return settings

    async def disable(self) -> FaultSettings | None:
        async with self._lock:
            previous = self._active
            self._active = None
            return previous

    async def get(self) -> FaultSettings | None:
        async with self._lock:
            return self._active

    async def evaluate_request(self) -> dict[str, Any] | None:
        """Apply latency or return a simulated HTTP failure, if triggered."""
        settings = await self.get()
        if settings is None:
            return None

        kind = settings.fault_type

        if kind in {"latency", "slow_database"}:
            if settings.delay_ms:
                await asyncio.sleep(settings.delay_ms / 1000)
            return None

        if kind == "intermittent_failure":
            if random.random() >= settings.failure_probability:
                return None
            status = settings.status_code
        elif kind == "http_500":
            status = 500
        elif kind == "dependency_timeout":
            status = 504
        elif kind == "service_unavailable":
            status = 503
        elif kind == "database_connection_failure":
            status = 503
        elif kind == "rate_limit":
            status = 429
        else:
            return None

        details = {
            "status": "injected_fault",
            "fault_id": settings.fault_id,
            "fault_type": kind,
            "simulated": True,
        }

        if kind == "dependency_timeout":
            details["timeout_ms"] = settings.timeout_ms
            details["target_component"] = settings.target_component or "dependency"

        if kind == "database_connection_failure":
            details["target_component"] = settings.target_component or "database"

        result: dict[str, Any] = {"status_code": status, "body": details}

        if kind == "rate_limit":
            result["headers"] = {
                "Retry-After": str(settings.retry_after_seconds)
            }

        return result


fault_controller = FaultController()
