
"""Shira fault definitions and handlers.

Contains the eight planned fault types and a registry for dispatching them.
The fault manager, API, service integration, and ground-truth recorder will
use this module.

These handlers simulate failures; they do not kill containers or disconnect
real database connections.
"""

from __future__ import annotations

import asyncio
import random
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Awaitable, Callable, Mapping


class FaultType(str, Enum):
    LATENCY = "latency"
    HTTP_500 = "http_500"
    DEPENDENCY_TIMEOUT = "dependency_timeout"
    SERVICE_UNAVAILABLE = "service_unavailable"
    SLOW_DATABASE = "slow_database"
    DATABASE_CONNECTION_FAILURE = "database_connection_failure"
    RATE_LIMIT = "rate_limit"
    INTERMITTENT_FAILURE = "intermittent_failure"


@dataclass(frozen=True, slots=True)
class FaultConfig:
    """Configuration shared by all supported fault types."""

    fault_type: FaultType
    target_service: str
    enabled: bool = True

    delay_ms: int = 500
    timeout_ms: int = 1000
    failure_probability: float = 0.5

    status_code: int = 500
    retry_after_seconds: int = 1

    target_component: str | None = None
    fault_id: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.target_service.strip():
            raise ValueError("target_service cannot be empty")
        if self.delay_ms < 0:
            raise ValueError("delay_ms cannot be negative")
        if self.timeout_ms < 0:
            raise ValueError("timeout_ms cannot be negative")
        if not 0 <= self.failure_probability <= 1:
            raise ValueError(
                "failure_probability must be between 0 and 1"
            )
        if not 400 <= self.status_code <= 599:
            raise ValueError("status_code must be between 400 and 599")
        if self.retry_after_seconds < 0:
            raise ValueError("retry_after_seconds cannot be negative")
        if self.target_component is not None:
            if not self.target_component.strip():
                raise ValueError("target_component cannot be blank")


@dataclass(frozen=True, slots=True)
class FaultOutcome:
    """Describes whether a handler applied a fault."""

    applied: bool
    fault_type: FaultType
    target_service: str
    description: str
    details: Mapping[str, Any] = field(default_factory=dict)


class InjectedFaultError(RuntimeError):
    """Base exception for deliberately injected failures."""

    def __init__(
        self,
        message: str,
        *,
        fault_type: FaultType,
        status_code: int,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.fault_type = fault_type
        self.status_code = status_code
        self.details = dict(details or {})


class InjectedHTTPError(InjectedFaultError):
    """HTTP-style failure for the API integration to translate."""

    def __init__(
        self,
        message: str,
        *,
        fault_type: FaultType,
        status_code: int,
        headers: Mapping[str, str] | None = None,
    ) -> None:
        super().__init__(
            message,
            fault_type=fault_type,
            status_code=status_code,
            details={"headers": dict(headers or {})},
        )
        self.headers = dict(headers or {})


class InjectedDependencyTimeout(InjectedFaultError):
    """Simulated timeout communicating with a dependency."""


class InjectedDatabaseConnectionFailure(InjectedFaultError):
    """Simulated database connection failure."""


FaultHandler = Callable[
    [FaultConfig], Awaitable[FaultOutcome]
]


def _not_applied(config: FaultConfig, reason: str) -> FaultOutcome:
    return FaultOutcome(
        applied=False,
        fault_type=config.fault_type,
        target_service=config.target_service,
        description=reason,
    )


async def inject_latency(config: FaultConfig) -> FaultOutcome:
    """Add controlled latency to a request."""
    if not config.enabled:
        return _not_applied(config, "Fault disabled")

    await asyncio.sleep(config.delay_ms / 1000)

    return FaultOutcome(
        True,
        config.fault_type,
        config.target_service,
        f"Injected {config.delay_ms} ms latency",
        {"delay_ms": config.delay_ms},
    )


async def inject_http_500(config: FaultConfig) -> FaultOutcome:
    """Raise a simulated HTTP 500 error."""
    if not config.enabled:
        return _not_applied(config, "Fault disabled")

    raise InjectedHTTPError(
        "Injected HTTP 500 error",
        fault_type=FaultType.HTTP_500,
        status_code=500,
    )


async def inject_dependency_timeout(
    config: FaultConfig,
) -> FaultOutcome:
    """Simulate a downstream dependency timeout."""
    if not config.enabled:
        return _not_applied(config, "Fault disabled")

    raise InjectedDependencyTimeout(
        f"Injected dependency timeout after {config.timeout_ms} ms",
        fault_type=FaultType.DEPENDENCY_TIMEOUT,
        status_code=504,
        details={
            "timeout_ms": config.timeout_ms,
            "target_component": config.target_component,
        },
    )


async def inject_service_unavailable(
    config: FaultConfig,
) -> FaultOutcome:
    """Simulate a service returning HTTP 503."""
    if not config.enabled:
        return _not_applied(config, "Fault disabled")

    raise InjectedHTTPError(
        "Injected service unavailable",
        fault_type=FaultType.SERVICE_UNAVAILABLE,
        status_code=503,
    )


async def inject_slow_database(
    config: FaultConfig,
) -> FaultOutcome:
    """Delay before database work.

    This does not slow PostgreSQL itself. A later SQLAlchemy integration
    will add a database-side delay when we need to measure DB span duration.
    """
    if not config.enabled:
        return _not_applied(config, "Fault disabled")

    await asyncio.sleep(config.delay_ms / 1000)

    return FaultOutcome(
        True,
        FaultType.SLOW_DATABASE,
        config.target_service,
        f"Injected {config.delay_ms} ms delay before database work",
        {
            "delay_ms": config.delay_ms,
            "target_component": config.target_component or "database",
            "database_side_delay": False,
        },
    )


async def inject_database_connection_failure(
    config: FaultConfig,
) -> FaultOutcome:
    """Simulate a database connection failure."""
    if not config.enabled:
        return _not_applied(config, "Fault disabled")

    raise InjectedDatabaseConnectionFailure(
        "Injected database connection failure (simulated)",
        fault_type=FaultType.DATABASE_CONNECTION_FAILURE,
        status_code=503,
        details={
            "target_component": config.target_component or "database",
            "simulated": True,
        },
    )


async def inject_rate_limit(config: FaultConfig) -> FaultOutcome:
    """Simulate HTTP 429 with a Retry-After header."""
    if not config.enabled:
        return _not_applied(config, "Fault disabled")

    raise InjectedHTTPError(
        "Injected rate limit",
        fault_type=FaultType.RATE_LIMIT,
        status_code=429,
        headers={
            "Retry-After": str(config.retry_after_seconds)
        },
    )


async def inject_intermittent_failure(
    config: FaultConfig,
) -> FaultOutcome:
    """Fail a configurable fraction of requests."""
    if not config.enabled:
        return _not_applied(config, "Fault disabled")

    if random.random() >= config.failure_probability:
        return FaultOutcome(
            False,
            config.fault_type,
            config.target_service,
            "Intermittent fault did not trigger for this request",
            {
                "failure_probability": config.failure_probability
            },
        )

    raise InjectedHTTPError(
        "Injected intermittent failure",
        fault_type=FaultType.INTERMITTENT_FAILURE,
        status_code=config.status_code,
    )


# Registry: the manager will use this to dispatch faults by their stable ID.
FAULT_HANDLERS: dict[FaultType, FaultHandler] = {
    FaultType.LATENCY: inject_latency,
    FaultType.HTTP_500: inject_http_500,
    FaultType.DEPENDENCY_TIMEOUT: inject_dependency_timeout,
    FaultType.SERVICE_UNAVAILABLE: inject_service_unavailable,
    FaultType.SLOW_DATABASE: inject_slow_database,
    FaultType.DATABASE_CONNECTION_FAILURE:
        inject_database_connection_failure,
    FaultType.RATE_LIMIT: inject_rate_limit,
    FaultType.INTERMITTENT_FAILURE: inject_intermittent_failure,
}


def get_fault_handler(
    fault_type: FaultType | str,
) -> FaultHandler:
    """Return a handler or explain which fault IDs are supported."""
    try:
        normalized = (
            fault_type
            if isinstance(fault_type, FaultType)
            else FaultType(fault_type)
        )
    except ValueError as exc:
        supported = ", ".join(item.value for item in FaultType)
        raise ValueError(
            f"Unknown fault type {fault_type!r}. "
            f"Supported types: {supported}"
        ) from exc

    return FAULT_HANDLERS[normalized]


async def execute_fault(config: FaultConfig) -> FaultOutcome:
    """Execute the handler registered for this configuration."""
    return await get_fault_handler(config.fault_type)(config)


# Backward compatibility with your original latency prototype.
@dataclass(slots=True)
class LatencyFault:
    delay_ms: int
    target_service: str
    enabled: bool = True

    def __post_init__(self) -> None:
        if self.delay_ms < 0:
            raise ValueError("delay_ms cannot be negative")
        if not self.target_service.strip():
            raise ValueError("target_service cannot be empty")


async def inject_legacy_latency(fault: LatencyFault) -> None:
    """Preserve the original prototype's behavior for legacy callers."""
    if fault.enabled:
        await asyncio.sleep(fault.delay_ms / 1000)
