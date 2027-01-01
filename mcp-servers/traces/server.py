# A scoped launch bypasses all V1 fixture settings.
if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        from shira.mcp import main

        main("traces")
        raise SystemExit

import logging
import os
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

import httpx
from mcp.server.fastmcp import FastMCP


logging.basicConfig(
    level=os.getenv("SHIRA_LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)

logger = logging.getLogger("shira.traces-mcp")


SERVICES = {"gateway", "orders", "payments", "inventory"}


def bounded_env_int(
    name: str,
    default: int,
    minimum: int,
    maximum: int,
) -> int:
    raw = os.getenv(name, str(default))

    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer") from exc

    if not minimum <= value <= maximum:
        raise ValueError(
            f"{name} must be between {minimum} and {maximum}"
        )

    return value


def positive_env_float(name: str, default: float) -> float:
    raw = os.getenv(name, str(default))

    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number") from exc

    if not 0 < value <= 120:
        raise ValueError(
            f"{name} must be greater than 0 and at most 120"
        )

    return value


@dataclass(frozen=True)
class Settings:
    tempo_url: str
    timeout_seconds: float
    max_concurrent: int
    max_response_bytes: int
    max_traces: int
    max_range_minutes: int


def load_settings() -> Settings:
    url = os.getenv(
        "SHIRA_TEMPO_URL",
        "http://localhost:3200",
    ).rstrip("/")

    parsed = httpx.URL(url)

    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.host
        or parsed.path not in {"", "/"}
        or parsed.query
        or parsed.fragment
        or parsed.username
        or parsed.password
    ):
        raise ValueError(
            "SHIRA_TEMPO_URL must be an HTTP(S) origin "
            "without credentials or path"
        )

    return Settings(
        tempo_url=url,
        timeout_seconds=positive_env_float(
            "SHIRA_TEMPO_TIMEOUT_SECONDS",
            5.0,
        ),
        max_concurrent=bounded_env_int(
            "SHIRA_TEMPO_MAX_CONCURRENT",
            5,
            1,
            50,
        ),
        max_response_bytes=bounded_env_int(
            "SHIRA_TEMPO_MAX_RESPONSE_BYTES",
            1_048_576,
            1024,
            10_485_760,
        ),
        max_traces=bounded_env_int(
            "SHIRA_TEMPO_MAX_TRACES",
            100,
            1,
            500,
        ),
        max_range_minutes=bounded_env_int(
            "SHIRA_TEMPO_MAX_RANGE_MINUTES",
            60,
            1,
            1440,
        ),
    )


settings = load_settings()


@asynccontextmanager
async def lifespan(server: FastMCP):
    limits = httpx.Limits(
        max_connections=settings.max_concurrent,
        max_keepalive_connections=settings.max_concurrent,
    )

    timeout = httpx.Timeout(settings.timeout_seconds)

    async with httpx.AsyncClient(
        timeout=timeout,
        limits=limits,
        trust_env=False,
        follow_redirects=False,
        headers={"Accept": "application/json"},
    ) as client:
        import asyncio

        yield {
            "client": client,
            "semaphore": asyncio.Semaphore(
                settings.max_concurrent
            ),
        }


mcp = FastMCP(
    "Shira Traces Server",
    lifespan=lifespan,
)


def validate_service(service: str | None) -> str | None:
    if service is None:
        return None

    service = service.strip().lower()

    if service not in SERVICES:
        raise ValueError(
            "Unknown service. Choose gateway, orders, "
            "payments, or inventory."
        )

    return service


def validate_trace_id(trace_id: str) -> str:
    trace_id = trace_id.strip().lower()

    if len(trace_id) != 32:
        raise ValueError(
            "Trace ID must contain exactly 32 hexadecimal characters"
        )

    if any(char not in "0123456789abcdef" for char in trace_id):
        raise ValueError(
            "Trace ID must contain only hexadecimal characters"
        )

    if trace_id == "0" * 32:
        raise ValueError("Trace ID cannot be all zeros")

    return trace_id


def validate_limit(limit: int) -> int:
    if not 1 <= limit <= settings.max_traces:
        raise ValueError(
            f"Limit must be between 1 and {settings.max_traces}"
        )

    return limit


def validate_range_minutes(range_minutes: int) -> int:
    if not 1 <= range_minutes <= settings.max_range_minutes:
        raise ValueError(
            "Range must be between 1 and "
            f"{settings.max_range_minutes} minutes"
        )

    return range_minutes

async def read_limited_json(
    response: httpx.Response,
) -> dict[str, Any]:
    content_length = response.headers.get("content-length")

    if content_length:
        try:
            if int(content_length) > settings.max_response_bytes:
                raise ValueError(
                    "Tempo response exceeds the configured size limit"
                )
        except ValueError as exc:
            if "configured size limit" in str(exc):
                raise
            raise ValueError("Invalid Content-Length from Tempo") from exc

    chunks: list[bytes] = []
    size = 0

    async for chunk in response.aiter_bytes():
        size += len(chunk)

        if size > settings.max_response_bytes:
            raise ValueError(
                "Tempo response exceeds the configured size limit"
            )

        chunks.append(chunk)

    import json

    try:
        payload = json.loads(b"".join(chunks))
    except json.JSONDecodeError as exc:
        raise ValueError("Tempo returned invalid JSON") from exc

    if not isinstance(payload, dict):
        raise ValueError("Tempo response must be a JSON object")

    return payload


async def tempo_get(
    path: str,
    params: dict[str, str | int] | None = None,
) -> dict[str, Any]:
    context = mcp.get_context()
    lifespan_context = context.request_context.lifespan_context

    client: httpx.AsyncClient = lifespan_context["client"]
    semaphore = lifespan_context["semaphore"]

    async with semaphore:
        async with client.stream(
            "GET",
            f"{settings.tempo_url}{path}",
            params=params,
        ) as response:
            if response.status_code != 200:
                raise RuntimeError(
                    f"Tempo request failed with HTTP "
                    f"{response.status_code}"
                )

            return await read_limited_json(response)

@mcp.tool()
async def search_traces(
    service: str | None = None,
    limit: int = 20,
    range_minutes: int = 5,
    start_ns: int | None = None,
    end_ns: int | None = None,
) -> dict[str, Any]:
    """Search recent Shira traces in Tempo.

    Args:
        service: Optional Shira service filter:
            gateway, orders, payments, or inventory.
        limit: Maximum number of traces to return.
        range_minutes: Look-back window in minutes.
    """
    service = validate_service(service)
    limit = validate_limit(limit)
    range_minutes = validate_range_minutes(range_minutes)

    import time

    scoped = start_ns is not None or end_ns is not None
    if scoped:
        if (service != "gateway" or type(start_ns) is not int or type(end_ns) is not int
                or not 0 < start_ns < end_ns < 2**63 or end_ns - start_ns > 60_000_000_000):
            raise ValueError("Invalid scoped trace window")
        # Tempo search accepts seconds. Narrow the returned roots to nanoseconds below.
        start = start_ns // 1_000_000_000
        end = (end_ns + 999_999_999) // 1_000_000_000
    else:
        end = int(time.time())
        start = end - (range_minutes * 60)

    params: dict[str, str | int] = {
        "start": start,
        "end": end,
        "limit": limit,
    }

    if scoped:
        params["tags"] = 'service.name=gateway http.route=/orders'
        params["limit"] = settings.max_traces
    elif service:
        params["tags"] = f"service.name={service}"

    try:
        payload = await tempo_get("/api/search", params)
    except (httpx.TimeoutException, httpx.RequestError, RuntimeError, ValueError) as exc:
        logger.warning("Tempo trace search failed: %s", exc)
        return {
            "success": False,
            "error": str(exc),
            "traces": [],
            "result_count": 0,
        }

    traces = payload.get("traces", [])

    if not isinstance(traces, list):
        return {
            "success": False,
            "error": "Tempo returned an invalid traces field",
            "traces": [],
            "result_count": 0,
        }

    results = []

    for trace in traces[:params["limit"]]:
        if not isinstance(trace, dict):
            continue

        # Tempo can omit leading zeroes. Return the same canonical ID accepted by lookup.
        trace_id = trace.get("traceID")
        if not isinstance(trace_id, str) or not trace_id or trace_id != trace_id.strip():
            continue
        try:
            trace_id = validate_trace_id(trace_id.zfill(32))
        except ValueError:
            continue
        if scoped:
            stamp = trace.get("startTimeUnixNano")
            # An external traceparent can precede the first exported server span.
            # This admits discovery only. The collector must verify the actual chain.
            if (not isinstance(stamp, str) or not stamp.isdecimal() or len(stamp) > 19
                    or not start_ns <= int(stamp) < end_ns
                    or trace.get("rootServiceName") not in (service, "<root span not yet received>")):
                continue
        results.append(
            {
                "trace_id": trace_id,
                "root_service": trace.get("rootServiceName"),
                "root_operation": trace.get("rootTraceName"),
                "start_time_unix_nano": trace.get(
                    "startTimeUnixNano"
                ),
                "duration_ms": trace.get("durationMs"),
            }
        )

    return {
        "success": True,
        "service_filter": service,
        **({"start_ns": start_ns, "end_ns": end_ns} if scoped else {"range_minutes": range_minutes}),
        "result_count": min(len(results), limit),
        "traces": results[:limit],
    }

@mcp.tool()
async def get_trace_by_id(trace_id: str) -> dict[str, Any]:
    """Retrieve the complete trace and its spans from Tempo.

    Args:
        trace_id: A 32-character hexadecimal trace ID.
    """
    trace_id = validate_trace_id(trace_id)

    try:
        payload = await tempo_get(f"/api/traces/{trace_id}")
    except (
        httpx.TimeoutException,
        httpx.RequestError,
        RuntimeError,
        ValueError,
    ) as exc:
        logger.warning(
            "Tempo trace retrieval failed for %s: %s",
            trace_id,
            exc,
        )
        return {
            "success": False,
            "trace_id": trace_id,
            "error": str(exc),
            "batches": [],
        }

    batches = payload.get("batches")

    if not isinstance(batches, list):
        return {
            "success": False,
            "trace_id": trace_id,
            "error": "Tempo returned an invalid batches field",
            "batches": [],
        }

    return {
        "success": True,
        "trace_id": trace_id,
        "batch_count": len(batches),
        "batches": batches,
    }

@mcp.tool()
async def list_trace_services() -> dict[str, Any]:
    """List Shira services that have trace data available in Tempo."""
    try:
        payload = await tempo_get("/api/search/tag/service.name/values")
    except (
        httpx.TimeoutException,
        httpx.RequestError,
        RuntimeError,
        ValueError,
    ) as exc:
        logger.warning("Tempo service discovery failed: %s", exc)
        return {
            "success": False,
            "error": str(exc),
            "services": [],
        }

    tag_values = payload.get("tagValues")

    if not isinstance(tag_values, list):
        return {
            "success": False,
            "error": "Tempo returned an invalid tagValues field",
            "services": [],
        }

    services = sorted(
        {
            value.strip().lower()
            for value in tag_values
            if isinstance(value, str)
            and value.strip().lower() in SERVICES
        }
    )

    return {
        "success": True,
        "service_count": len(services),
        "services": services,
    }

if __name__ == "__main__":
    mcp.run()
