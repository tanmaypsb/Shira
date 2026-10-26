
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
async def check_service_health(service: str) -> dict:
    """Check the health of a Shira microservice."""

    if service not in SERVICES:
        return {
            "service": service,
            "healthy": False,
            "error": "Unknown service. Choose gateway, orders, payments, or inventory.",
        }

    url = f"{SERVICES[service]}/health"

    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            response = await client.get(url)
            response.raise_for_status()

            return {
                "service": service,
                "healthy": True,
                "status_code": response.status_code,
                "details": response.json(),
            }

    except httpx.HTTPError as exc:
        return {
            "service": service,
            "healthy": False,
            "error": str(exc),
        }


if __name__ == "__main__":
    mcp.run()
