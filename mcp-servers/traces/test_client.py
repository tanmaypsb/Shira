import asyncio
import json
from pathlib import Path
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


SERVER_SCRIPT = Path(__file__).with_name("server.py")


def extract_result(result):
    if result.isError:
        raise RuntimeError("MCP tool returned an error")

    if not result.content:
        raise RuntimeError("MCP tool returned empty content")

    text = result.content[0].text
    return json.loads(text)


def validate_lookup(trace, trace_id):
    if trace.get("success") is not True:
        raise RuntimeError("Trace lookup failed")
    assert trace["trace_id"] == trace_id
    assert trace["batch_count"] > 0
    assert len(trace["batches"]) == trace["batch_count"]


async def main():
    server_params = StdioServerParameters(
        command=sys.executable,
        args=[str(SERVER_SCRIPT)],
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

            assert services["success"]
            assert "payments" in services["services"]

            # 2. Search recent traces
            for attempt in range(3):
                search_result = await session.call_tool(
                    "search_traces",
                    arguments={"service": "payments", "limit": 10, "range_minutes": 60},
                )
                search = extract_result(search_result)
                assert search["success"]
                assert search["service_filter"] == "payments"
                assert search["result_count"] == len(search["traces"])
                if search["traces"]:
                    break
                if attempt < 2:
                    await asyncio.sleep(1)
            if not search["traces"]:
                raise RuntimeError("No recent payment traces available for lookup")
            print("Trace search count:", search["result_count"])

            # 3. Retrieve a current trace returned by this search.
            trace_id = search["traces"][0]["trace_id"]
            trace_result = await session.call_tool(
                "get_trace_by_id",
                arguments={"trace_id": trace_id},
            )
            trace = extract_result(trace_result)
            validate_lookup(trace, trace_id)
            print("Trace retrieval batches:", trace["batch_count"])

            print("\nAll Traces MCP integration checks passed.")


if __name__ == "__main__":
    asyncio.run(main())
