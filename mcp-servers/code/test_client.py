
import asyncio
import json
import sys
import unittest
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


SERVER_PATH = Path(__file__).resolve().parent / "server.py"


def parse_result(result):
    if result.isError:
        raise AssertionError(f"Unexpected MCP error: {result.content}")

    for item in result.content:
        if hasattr(item, "text"):
            return json.loads(item.text)

    raise AssertionError("No text content returned by MCP tool")


class TestCodeMCPIntegration(unittest.TestCase):

    def test_code_mcp_integration(self):
        asyncio.run(self.run_integration_checks())

    async def run_integration_checks(self):
        server_params = StdioServerParameters(
            command=sys.executable,
            args=[str(SERVER_PATH)],
        )

        # Context managers are opened and closed in the same task.
        async with stdio_client(server_params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()

                # 1. Tool discovery
                tools_result = await session.list_tools()
                tool_names = {tool.name for tool in tools_result.tools}

                expected_tools = {
                    "list_code_files",
                    "read_code_file",
                    "search_code",
                }

                assert expected_tools.issubset(tool_names), (
                    f"Missing tools: {expected_tools - tool_names}"
                )

                print("[PASS] MCP tool discovery")

                # 2. List source files
                result = await session.call_tool(
                    "list_code_files",
                    {"service": "gateway"},
                )
                data = parse_result(result)

                assert data["success"] is True
                assert data["service"] == "gateway"
                assert data["file_count"] > 0
                assert "main.py" in data["files"]

                print(
                    f"[PASS] List code files "
                    f"({data['file_count']} files found)"
                )

                # 3. Read source file
                result = await session.call_tool(
                    "read_code_file",
                    {
                        "service": "gateway",
                        "file_path": "main.py",
                    },
                )
                data = parse_result(result)

                assert data["success"] is True
                assert data["service"] == "gateway"
                assert data["file_path"] == "main.py"
                assert data["size_bytes"] > 0
                assert "FastAPI" in data["content"]

                print(
                    f"[PASS] Read code file "
                    f"({data['size_bytes']} bytes)"
                )

                # 4. Search source code
                result = await session.call_tool(
                    "search_code",
                    {
                        "search_term": "FastAPI",
                        "service": "gateway",
                        "case_sensitive": False,
                        "limit": 20,
                    },
                )
                data = parse_result(result)

                assert data["success"] is True
                assert data["match_count"] > 0
                assert any(
                    match["service"] == "gateway"
                    and match["file_path"] == "main.py"
                    for match in data["matches"]
                )

                print(
                    f"[PASS] Search code "
                    f"({data['match_count']} matches found)"
                )

                # 5. Invalid service handling
                result = await session.call_tool(
                    "list_code_files",
                    {"service": "unknown"},
                )
                data = parse_result(result)

                assert data["success"] is False
                assert "error" in data
                assert data["files"] == []

                print("[PASS] Invalid service rejected safely")


if __name__ == "__main__":
    unittest.main(verbosity=2)
