
# A scoped launch bypasses all V1 fixture settings.
if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        from shira.mcp import main

        main("health")
        raise SystemExit

import time

import httpx
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("Shira Health Server")

SERVICES = {
    "gateway": "http://localhost:8000",
    "orders": "http://localhost:8001",
    "payments": "http://localhost:8002",
    "inventory": "http://localhost:8003",
}


@mcp.tool()
async def check_service_health(service: str, timed: bool = False) -> dict:
    """Check the health of a Shira microservice."""

    if service not in SERVICES:
        return {
            "service": service,
            "healthy": False,
            "error": "Unknown service. Choose gateway, orders, payments, or inventory.",
        }

    url = f"{SERVICES[service]}/health"

    try:
        async with httpx.AsyncClient(timeout=3.0, trust_env=False, follow_redirects=False) as client:
            start = time.time_ns()
            response = await client.get(url)
            end = time.time_ns()
            response.raise_for_status()

            return {
                "service": service,
                "healthy": True,
                "status_code": response.status_code,
                "details": response.json(),
                **({"start_ns": start, "end_ns": end} if timed else {}),
            }

    except httpx.HTTPError as exc:
        return {
            "service": service,
            "healthy": False,
            "error": str(exc),
        }


if __name__ == "__main__":
    mcp.run()
