
import asyncio
import os
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


# Resolve paths relative to this file, not the current terminal directory.
SCRIPT_DIR = Path(__file__).absolute().parent
SERVER_FILE = SCRIPT_DIR / "server.py"

# Reuse the working virtual environment from the Health MCP server.
VENV_DIR = SCRIPT_DIR.parent / "health" / ".venv"
PYTHON_PATH = VENV_DIR / "bin" / "python"


def build_server_parameters() -> StdioServerParameters:
    """Configure the Logs MCP server subprocess."""

    if not SERVER_FILE.is_file():
        raise FileNotFoundError(
            f"Logs MCP server not found: {SERVER_FILE}"
        )

    if not PYTHON_PATH.is_file():
        raise FileNotFoundError(
            f"Python executable not found: {PYTHON_PATH}"
        )

    child_env = os.environ.copy()
    child_env["VIRTUAL_ENV"] = str(VENV_DIR)
    child_env["PATH"] = (
        f"{VENV_DIR / 'bin'}:{child_env.get('PATH', '')}"
    )
    child_env.pop("PYTHONHOME", None)

    return StdioServerParameters(
        # Important: do not call resolve() on this Python path.
        # It follows the venv symlink to the system interpreter.
        command=str(PYTHON_PATH),
        args=[str(SERVER_FILE)],
        env=child_env,
    )


def print_result(title: str, result) -> None:
    """Print MCP tool results in a readable format."""

    print(f"\n--- {title} ---")

    if getattr(result, "isError", False):
        print("Tool reported an error.")

    content = getattr(result, "content", [])

    if not content:
        print("(No content returned)")
        return

    for item in content:
        if hasattr(item, "text"):
            print(item.text)
        else:
            print(item)


async def main() -> None:
    server_params = build_server_parameters()

    print("Starting Logs MCP client...")
    print(f"Python: {PYTHON_PATH}")
    print(f"Server: {SERVER_FILE}")

    async with stdio_client(server_params) as (
        read_stream,
        write_stream,
    ):
        async with ClientSession(
            read_stream,
            write_stream,
        ) as session:
            await session.initialize()
            print("\nMCP connection initialized successfully.")

            # First, verify that the server exposes its tools.
            tools_result = await session.list_tools()

            print("\nAvailable MCP tools:")
            for tool in tools_result.tools:
                print(f"- {tool.name}: {tool.description}")

            # Test the query catalogue.
            catalogue = await session.call_tool(
                "list_available_log_queries",
                {},
            )
            print_result("Available log queries", catalogue)

            # Test every approved query against the Orders service.
            query_names = [
                "errors",
                "http_5xx",
                "timeouts",
                "database_connection_failures",
            ]

            for query_name in query_names:
                result = await session.call_tool(
                    "query_shira_logs",
                    {
                        "query_name": query_name,
                        "service": "orders",
                        "limit": 5,
                        "range_minutes": 5,
                    },
                )

                print_result(
                    f"Query: {query_name} | Service: orders",
                    result,
                )

    print("\nLogs MCP client finished.")


if __name__ == "__main__":
    asyncio.run(main())
