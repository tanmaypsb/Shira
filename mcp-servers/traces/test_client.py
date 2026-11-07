import asyncio
import json

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


PYTHON = "/home/tanmay/shira/mcp-servers/health/.venv/bin/python"
SERVER_SCRIPT = "/home/tanmay/shira/mcp-servers/traces/server.py"

KNOWN_TRACE_ID = "7b88726f12aadc454c957686e1a3d819"


def extract_result(result):
    if result.isError:
        raise RuntimeError("MCP tool returned an error")

    if not result.content:
        raise RuntimeError("MCP tool returned empty content")

    text = result.content[0].text
    return json.loads(text)


async def main():
    server_params = StdioServerParameters(
        command=PYTHON,
        args=[SERVER_SCRIPT],
        env=None,
    )

    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            tools_result = await session.list_tools()
            tool_names = {tool.name for tool in tools_result.tools}

            expected_tools = {
                "search_traces",
                "get_trace_by_id",
                "list_trace_services",
            }

            assert expected_tools.issubset(tool_names), (
                f"Missing MCP tools: {expected_tools - tool_names}"
            )

            print("Registered tools:", sorted(tool_names))

            # 1. Discover trace services
            services_result = await session.call_tool(
                "list_trace_services",
                arguments={},
            )
            services = extract_result(services_result)

            print("\nService discovery:")
            print(json.dumps(services, indent=2))

            assert services["success"]
            assert "payments" in services["services"]

            # 2. Search recent traces
            search_result = await session.call_tool(
                "search_traces",
                arguments={
                    "service": "payments",
                    "limit": 10,
                    "range_minutes": 60,
                },
            )
            search = extract_result(search_result)

            print("\nTrace search:")
            print(json.dumps(search, indent=2))

            assert search["success"]
            assert search["service_filter"] == "payments"

            # 3. Retrieve a known trace
            trace_result = await session.call_tool(
                "get_trace_by_id",
                arguments={"trace_id": KNOWN_TRACE_ID},
            )
            trace = extract_result(trace_result)

            print("\nTrace retrieval:")
            print(
                json.dumps(
                    {
                        "success": trace["success"],
                        "trace_id": trace["trace_id"],
                        "batch_count": trace["batch_count"],
                    },
                    indent=2,
                )
            )

            assert trace["success"]
            assert trace["trace_id"] == KNOWN_TRACE_ID
            assert trace["batch_count"] > 0

            print("\nAll Traces MCP integration checks passed.")


if __name__ == "__main__":
    asyncio.run(main())