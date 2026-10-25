import asyncio
import json
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def main() -> None:
    server_dir = Path(__file__).resolve().parent

    server_params = StdioServerParameters(
        command="/home/tanmay/shira/mcp-servers/health/.venv/bin/python",
        args=[str(server_dir / "server.py")],
    )

    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()

            tools = await session.list_tools()
            print("Available tools:")
            for tool in tools.tools:
                print(f"- {tool.name}: {tool.description}")

            catalog = await session.call_tool("list_available_metrics", {})
            print("\nAvailable metrics:")
            for item in catalog.content:
                if hasattr(item, "text"):
                    print(item.text)

            for service in ["gateway", "orders", "payments", "inventory"]:
                for query_name in [
                    "request_rate",
                    "request_count",
                    "average_request_duration",
                    "http_5xx_rate",
                ]:

                    result = await session.call_tool(
                        "query_shira_metrics",
                        arguments={
                            "query_name": query_name,
                            "service": service,
                        },
                    )

                    print(f"\n{service.upper()} — {query_name}:")
                    for item in result.content:
                        if hasattr(item, "text"):
                            print(item.text)


if __name__ == "__main__":
    asyncio.run(main())
