
# A scoped launch bypasses all V1 fixture settings.
if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        from shira.mcp import main

        main("logs")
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
logger = logging.getLogger("shira.logs-mcp")


SERVICES = {"gateway", "orders", "payments", "inventory"}

LOG_QUERIES = {
    "errors": r'|~ "(?i)(error|exception|critical)"',
    "http_5xx": r'|~ " (5[0-9]{2}) "',
    "timeouts": r'|~ "(?i)(timeout|timed out|deadline exceeded)"',
    "database_connection_failures": (
        r'|~ "(?i)(database connection|connection refused|'
        r'could not connect|too many connections)"'
    ),
}


def bounded_env_int(name: str, default: int, minimum: int, maximum: int) -> int:
    raw = os.getenv(name, str(default))
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer") from exc

    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}")

    return value


def positive_env_float(name: str, default: float) -> float:
    raw = os.getenv(name, str(default))
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number") from exc

    if not 0 < value <= 120:
        raise ValueError(f"{name} must be greater than 0 and at most 120")

    return value


@dataclass(frozen=True)
class Settings:
    loki_url: str
    timeout_seconds: float
    max_concurrent: int
    max_response_bytes: int
    max_entries: int
    max_range_minutes: int


def load_settings() -> Settings:
    url = os.getenv("SHIRA_LOKI_URL", "http://localhost:3100").rstrip("/")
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
        raise ValueError("SHIRA_LOKI_URL must be an HTTP(S) origin without credentials or path")

    return Settings(
        loki_url=url,
        timeout_seconds=positive_env_float(
            "SHIRA_LOKI_TIMEOUT_SECONDS", 5.0
        ),
        max_concurrent=bounded_env_int(
            "SHIRA_LOKI_MAX_CONCURRENT", 5, 1, 50
        ),
        max_response_bytes=bounded_env_int(
            "SHIRA_LOKI_MAX_RESPONSE_BYTES", 1_048_576, 1024, 10_485_760
        ),
        max_entries=bounded_env_int("SHIRA_LOKI_MAX_ENTRIES", 100, 1, 500),
        max_range_minutes=bounded_env_int(
            "SHIRA_LOKI_MAX_RANGE_MINUTES", 60, 1, 1440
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
        yield {
            "client": client,
            "semaphore": __import__("asyncio").Semaphore(
                settings.max_concurrent
            ),
        }


mcp = FastMCP("Shira Logs Server", lifespan=lifespan)


def validate_service(service: str | None) -> str | None:
    if service is None:
        return None
    service = service.strip().lower()
    if service not in SERVICES:
        raise ValueError(
            "Unknown service. Choose gateway, orders, payments, or inventory."
        )
    return service


def validate_query_name(query_name: str) -> str:
    query_name = query_name.strip().lower()
    if query_name not in LOG_QUERIES:
        raise ValueError(
            "Unknown query. Choose errors, http_5xx, timeouts, "
            "or database_connection_failures."
        )
    return query_name


def build_logql(query_name: str, service: str | None) -> str:
    query_name = validate_query_name(query_name)
    service = validate_service(service)

    selector = '{project="shira",service=~"gateway|orders|payments|inventory"}'
    if service:
        selector = f'{{project="shira",service="{service}"}}'

    return selector + " " + LOG_QUERIES[query_name]


async def read_limited_json(response: httpx.Response) -> dict[str, Any]:
    content_length = response.headers.get("content-length")
    if content_length:
        try:
            if int(content_length) > settings.max_response_bytes:
                raise ValueError("Loki response exceeds the configured size limit")
        except ValueError as exc:
            if "configured size limit" in str(exc):
                raise
            raise ValueError("Invalid Content-Length from Loki") from exc

    chunks: list[bytes] = []
    size = 0

    async for chunk in response.aiter_bytes():
        size += len(chunk)
        if size > settings.max_response_bytes:
            raise ValueError("Loki response exceeds the configured size limit")
        chunks.append(chunk)

    try:
        payload = httpx.Response(
            status_code=response.status_code,
            content=b"".join(chunks),
        ).json()
    except (ValueError, UnicodeDecodeError) as exc:
        raise ValueError("Loki returned invalid JSON") from exc

    if not isinstance(payload, dict):
        raise ValueError("Loki returned an invalid response object")

    return payload


async def execute_query(
    query_name: str,
    service: str | None,
    limit: int,
    range_minutes: int,
    start_ns: int | None = None,
    end_ns: int | None = None,
) -> dict[str, Any]:
    scoped = start_ns is not None or end_ns is not None
    if scoped:
        if (service != "gateway" or query_name != "orders_access" or type(start_ns) is not int
                or type(end_ns) is not int or not 0 < start_ns < end_ns < 2**63
                or end_ns - start_ns > 60_000_000_000):
            raise ValueError("Invalid scoped log window")
    else:
        query_name = validate_query_name(query_name)
    service = validate_service(service)

    if not 1 <= limit <= settings.max_entries:
        raise ValueError(
            f"limit must be between 1 and {settings.max_entries}"
        )
    if not 1 <= range_minutes <= settings.max_range_minutes:
        raise ValueError(
            f"range_minutes must be between 1 and {settings.max_range_minutes}"
        )

    query = ('{project="shira",service="gateway"} |= "GET /orders HTTP/"'
             if scoped else build_logql(query_name, service))
    context = mcp.get_context()
    lifespan_context = context.request_context.lifespan_context
    client: httpx.AsyncClient = lifespan_context["client"]
    semaphore = lifespan_context["semaphore"]

    params = {
        "query": query,
        "limit": str(limit),
        "since": f"{range_minutes}m",
        "direction": "backward",
    }

    if scoped:
        del params["since"]
        params.update(start=str(start_ns), end=str(end_ns), direction="forward")
    try:
        async with semaphore:
            async with client.stream(
                "GET",
                f"{settings.loki_url}/loki/api/v1/query_range",
                params=params,
            ) as response:
                if response.status_code >= 400:
                    logger.warning("Loki returned HTTP %s", response.status_code)
                    return {
                        "success": False,
                        "error": f"Loki returned HTTP {response.status_code}",
                    }

                payload = await read_limited_json(response)

    except httpx.TimeoutException:
        return {"success": False, "error": "Loki request timed out"}
    except httpx.RequestError:
        logger.exception("Unable to reach Loki")
        return {"success": False, "error": "Unable to reach Loki"}
    except ValueError as exc:
        return {"success": False, "error": str(exc)}

    if payload.get("status") != "success":
        return {
            "success": False,
            "error": "Loki reported a query failure",
        }

    data = payload.get("data")
    if not isinstance(data, dict) or not isinstance(data.get("result"), list):
        return {
            "success": False,
            "error": "Loki returned an invalid data structure",
        }

    entries: list[dict[str, Any]] = []
    for stream in data["result"]:
        if not isinstance(stream, dict):
            continue

        labels = stream.get("stream")
        values = stream.get("values")
        if not isinstance(labels, dict) or not isinstance(values, list):
            continue

        for item in values:
            if not isinstance(item, list) or len(item) != 2:
                continue
            timestamp, line = item
            if not isinstance(timestamp, str) or not isinstance(line, str):
                continue

            entries.append({
                "timestamp_ns": timestamp,
                "service": labels.get("service", "unknown"),
                "level": labels.get("detected_level", "unknown"),
                "line": line[:4000],
            })
            if len(entries) >= limit:
                break

        if len(entries) >= limit:
            break

    return {
        "success": True,
        "query_name": query_name,
        "service": service or "all",
        **({"start_ns": start_ns, "end_ns": end_ns} if scoped else {"range_minutes": range_minutes}),
        "result_count": len(entries),
        "results": entries,
    }


@mcp.tool()
async def list_available_log_queries() -> dict[str, Any]:
    """List the predefined log searches supported by Shira."""
    return {
        "queries": [
            {
                "name": "errors",
                "description": "Lines containing error, exception, or critical.",
            },
            {
                "name": "http_5xx",
                "description": "Lines containing an HTTP 5xx status code.",
            },
            {
                "name": "timeouts",
                "description": "Lines mentioning timeouts or deadline exceeded.",
            },
            {
                "name": "database_connection_failures",
                "description": "Lines indicating database connection failures.",
            },
        ],
        "services": sorted(SERVICES),
    }


@mcp.tool()
async def query_shira_logs(
    query_name: str,
    service: str | None = None,
    limit: int = 20,
    range_minutes: int = 5,
    start_ns: int | None = None,
    end_ns: int | None = None,
) -> dict[str, Any]:
    """Search recent Shira logs using an approved query and service filter."""
    try:
        return await execute_query(query_name, service, limit, range_minutes, start_ns, end_ns)
    except ValueError as exc:
        return {"success": False, "error": str(exc)}


if __name__ == "__main__":
    mcp.run()
