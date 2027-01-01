
"""Shira Prometheus MCP server.

Exposes a restricted set of Prometheus queries to MCP clients.
Designed for Shira's local Docker Compose environment.
"""

from __future__ import annotations
# A scoped launch bypasses all V1 fixture settings.
if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        from shira.mcp import main

        main("metrics")
        raise SystemExit


import asyncio
import logging
import math
import os
import re
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, AsyncIterator

import httpx
from mcp.server.fastmcp import FastMCP


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=os.getenv("SHIRA_LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("shira.mcp.metrics")


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

def positive_float_env(name: str, default: float) -> float:
    """Read a positive finite float from an environment variable."""
    raw = os.getenv(name)

    if raw is None:
        return default

    try:
        value = float(raw)
    except ValueError as exc:
        raise RuntimeError(f"{name} must be a number") from exc

    if not math.isfinite(value) or value <= 0:
        raise RuntimeError(f"{name} must be a positive finite number")

    return value


@dataclass(frozen=True)
class Settings:
    prometheus_url: str
    request_timeout_seconds: float
    max_concurrent_requests: int
    max_response_bytes: int


def load_settings() -> Settings:
    prometheus_url = os.getenv(
        "SHIRA_PROMETHEUS_URL",
        "http://localhost:9090",
    ).strip().rstrip("/")

    if not re.fullmatch(r"https?://[^/\s]+(?::\d+)?", prometheus_url):
        raise RuntimeError(
            "SHIRA_PROMETHEUS_URL must be an HTTP(S) origin "
            "without a path, query, or fragment"
        )

    try:
        max_concurrent = int(
            os.getenv("SHIRA_PROMETHEUS_MAX_CONCURRENT", "5")
        )
        max_response_bytes = int(
            os.getenv("SHIRA_PROMETHEUS_MAX_RESPONSE_BYTES", "1048576")
        )
    except ValueError as exc:
        raise RuntimeError(
            "Concurrency and response-size settings must be integers"
        ) from exc

    if max_concurrent < 1 or max_concurrent > 50:
        raise RuntimeError(
            "SHIRA_PROMETHEUS_MAX_CONCURRENT must be between 1 and 50"
        )

    if max_response_bytes < 1024 or max_response_bytes > 10485760:
        raise RuntimeError(
            "SHIRA_PROMETHEUS_MAX_RESPONSE_BYTES must be between "
            "1024 and 10485760"
        )

    return Settings(
        prometheus_url=prometheus_url,
        request_timeout_seconds=positive_float_env(
            "SHIRA_PROMETHEUS_TIMEOUT_SECONDS", 5.0
        ),
        max_concurrent_requests=max_concurrent,
        max_response_bytes=max_response_bytes,
    )


SETTINGS = load_settings()


# ---------------------------------------------------------------------------
# MCP server lifecycle
# ---------------------------------------------------------------------------

@dataclass
class Runtime:
    client: httpx.AsyncClient
    semaphore: asyncio.Semaphore


@asynccontextmanager
async def server_lifespan(server: FastMCP) -> AsyncIterator[Runtime]:
    """Create and clean up shared HTTP resources for the server lifecycle."""
    limits = httpx.Limits(
        max_connections=SETTINGS.max_concurrent_requests,
        max_keepalive_connections=SETTINGS.max_concurrent_requests,
    )

    timeout = httpx.Timeout(SETTINGS.request_timeout_seconds)

    async with httpx.AsyncClient(
        base_url=SETTINGS.prometheus_url,
        timeout=timeout,
        limits=limits,
        headers={"Accept": "application/json"},
        follow_redirects=False,
        trust_env=False,
    ) as client:
        yield Runtime(
            client=client,
            semaphore=asyncio.Semaphore(
                SETTINGS.max_concurrent_requests
            ),
        )


mcp = FastMCP(
    "Shira Metrics Server",
    lifespan=server_lifespan,
)


# ---------------------------------------------------------------------------
# Supported queries
# ---------------------------------------------------------------------------

# Keep the initial tool surface narrow and predictable. These expressions
# use Shira's existing HTTP request metrics and service labels.
#
# If a metric is absent in the current telemetry configuration, the tool
# returns an empty result rather than inventing a value.


SUPPORTED_QUERIES: dict[str, str] = {
    "request_rate": (
        'sum by (job) (rate('
        'http_requests_total{job=~"shira-(gateway|orders|payments|inventory)"}[5m]))'
    ),
    "request_count": (
        'sum by (job) (increase('
        'http_request_duration_seconds_count'
        '{job=~"shira-(gateway|orders|payments|inventory)"}[5m]))'
    ),
    "average_request_duration": (
        'sum by (job) (increase('
        'http_request_duration_seconds_sum'
        '{job=~"shira-(gateway|orders|payments|inventory)"}[5m])) '
        '/ '
        'sum by (job) (increase('
        'http_request_duration_seconds_count'
        '{job=~"shira-(gateway|orders|payments|inventory)"}[5m]))'
    ),
    "http_5xx_rate": (
        'sum by (job) (rate('
        'http_requests_total{job=~"shira-(gateway|orders|payments|inventory)",'
        'status=~"5.."}[5m]))'
    ),
}



# ---------------------------------------------------------------------------
# Prometheus API client
# ---------------------------------------------------------------------------

class MetricsError(Exception):
    """A safe, user-facing metrics query error."""


def validate_query_name(query_name: str) -> str:
    """Validate a supported query identifier."""
    if not isinstance(query_name, str):
        raise MetricsError("query_name must be a string")

    name = query_name.strip()

    if not name:
        raise MetricsError("query_name cannot be empty")

    if len(name) > 80:
        raise MetricsError("query_name cannot exceed 80 characters")

    if name not in SUPPORTED_QUERIES:
        raise MetricsError(
            "Unsupported query. Choose one of: "
            + ", ".join(sorted(SUPPORTED_QUERIES))
        )

    return name


def validate_service(service: str | None) -> str | None:
    """Validate an optional Shira service filter."""
    if service is None:
        return None

    if not isinstance(service, str):
        raise MetricsError("service must be a string or null")

    service = service.strip()

    if not service:
        raise MetricsError("service cannot be empty when supplied")

    allowed = {"gateway", "orders", "payments", "inventory"}

    if service not in allowed:
        raise MetricsError(
            "Unknown service. Choose gateway, orders, payments, inventory, "
            "or omit the service filter."
        )

    return service


def apply_service_filter(query: str, service: str | None) -> str:
    """Filter a predefined query to one Shira service"""
    if service is None:
        return query

    # Every predefined query uses a project="shira" selector.
    # Add the service matcher inside each selector.
    return query.replace(
        'job=~"shira-(gateway|orders|payments|inventory)"',
        f'job="shira-{service}"',
    )


async def read_limited_response(
    response: httpx.Response,
    max_bytes: int,
) -> dict[str, Any]:
    """Read a bounded JSON response without accepting oversized payloads."""
    content_length = response.headers.get("content-length")

    if content_length is not None:
        try:
            if int(content_length) > max_bytes:
                raise MetricsError("Prometheus response exceeded the size limit")
        except ValueError:
            raise MetricsError("Prometheus returned an invalid Content-Length")

    chunks: list[bytes] = []
    total = 0

    async for chunk in response.aiter_bytes():
        total += len(chunk)

        if total > max_bytes:
            raise MetricsError("Prometheus response exceeded the size limit")

        chunks.append(chunk)

    try:
        payload = b"".join(chunks).decode("utf-8")
        data = httpx.Response(
            status_code=response.status_code,
            content=payload,
        ).json()
    except (UnicodeDecodeError, ValueError) as exc:
        raise MetricsError("Prometheus returned invalid JSON") from exc

    if not isinstance(data, dict):
        raise MetricsError("Prometheus returned an unexpected response format")

    return data


async def execute_query(
    query_name: str,
    service: str | None,
    start_ns: int | None = None,
    end_ns: int | None = None,
) -> dict[str, Any]:
    """Execute one predefined PromQL query and normalize its response."""
    name = validate_query_name(query_name)
    service_filter = validate_service(service)

    query = apply_service_filter(
        SUPPORTED_QUERIES[name],
        service_filter,
    )

    params = {"query": query}
    if start_ns is not None or end_ns is not None:
        if (service_filter != "gateway" or type(start_ns) is not int or type(end_ns) is not int
                or not 0 < start_ns < end_ns < 2**63 or end_ns - start_ns > 60_000_000_000
                or name not in ("request_count", "average_request_duration", "http_5xx_rate")):
            raise MetricsError("Invalid scoped metric window")
        # Raw samples avoid extrapolation and preserve the actual scrape timestamps.
        metric = {"request_count": "http_request_duration_seconds_count",
                  "average_request_duration": "http_request_duration_seconds_sum",
                  "http_5xx_rate": "http_requests_total"}[name]
        labels = 'job="shira-gateway",handler="/orders",method="GET"'
        if name == "http_5xx_rate":
            labels += ',status=~"5.."'
        end_ms = end_ns // 1_000_000
        width = end_ms - start_ns // 1_000_000
        if not width:
            raise MetricsError("Invalid scoped metric window")
        params = {"query": f"{metric}{{{labels}}}[{width}ms]", "time": f"{end_ms // 1000}.{end_ms % 1000:03d}"}

    runtime = mcp.get_context().request_context.lifespan_context

    async with runtime.semaphore:
        try:
            async with runtime.client.stream(
                "GET",
                "/api/v1/query",
                params=params,
            ) as response:
                if response.status_code != 200:
                    raise MetricsError(
                        f"Prometheus returned HTTP {response.status_code}"
                    )

                payload = await read_limited_response(
                    response,
                    SETTINGS.max_response_bytes,
                )

        except httpx.TimeoutException as exc:
            raise MetricsError("Prometheus request timed out") from exc
        except httpx.RequestError as exc:
            logger.warning("Prometheus request failed: %s", type(exc).__name__)
            raise MetricsError("Could not connect to Prometheus") from exc

    if payload.get("status") != "success":
        # Do not expose arbitrary upstream error messages to the agent.
        error_type = payload.get("errorType", "query_error")
        raise MetricsError(
            f"Prometheus query failed ({str(error_type)[:80]})"
        )

    result_data = payload.get("data")

    if not isinstance(result_data, dict):
        raise MetricsError("Prometheus returned an invalid data object")

    result_type = result_data.get("resultType")
    results = result_data.get("result")

    if not isinstance(results, list):
        raise MetricsError("Prometheus returned an invalid result list")

    return {
        "success": True,
        "query_name": name,
        "service": service_filter,
        **({"start_ns": start_ns, "end_ns": end_ns} if start_ns is not None else {}),
        "result_type": result_type,
        "result_count": len(results),
        "results": results,
    }


# ---------------------------------------------------------------------------
# MCP tools
# ---------------------------------------------------------------------------

@mcp.tool()
async def list_available_metrics() -> dict[str, Any]:
    """List the predefined Prometheus queries available to Shira."""
    return {
        "success": True,
        "queries": [
            {
                "name": name,
                "description": description,
            }
            for name, description in [
                ("request_rate", "HTTP requests per second over five minutes"),
                ("request_count", "Estimated HTTP request count over five minutes"),
                (
                    "average_request_duration",
                    "Average HTTP request duration in seconds over five minutes",
                ),
                ("http_5xx_rate", "HTTP 5xx responses per second over five minutes"),
            ]
        ],
        "services": ["gateway", "orders", "payments", "inventory"],
    }


@mcp.tool()
async def query_shira_metrics(
    query_name: str,
    service: str | None = None,
    start_ns: int | None = None,
    end_ns: int | None = None,
) -> dict[str, Any]:
    """Query an approved Shira metric, optionally filtered to one service.

    query_name must be one of the names returned by list_available_metrics.
    service may be gateway, orders, payments, or inventory.
    """
    try:
        return await execute_query(query_name, service, start_ns, end_ns)
    except MetricsError as exc:
        return {
            "success": False,
            "error": str(exc),
        }


if __name__ == "__main__":
    mcp.run()
