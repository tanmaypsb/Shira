"""Application-bound stdio interfaces. The operator selects scope before MCP starts."""

import argparse
import sqlite3

from mcp.server.fastmcp import FastMCP

from .backend import Backend
from .registry import Registry

SERVERS = ("health", "metrics", "logs", "traces", "code", "git")


class ScopedMCP(FastMCP):
    async def call_tool(self, name, arguments):
        # FastMCP otherwise silently discards unknown arguments on zero-argument tools.
        if arguments != {}:
            raise ValueError("Scoped tools accept no arguments")
        return await super().call_tool(name, arguments)

    async def list_tools(self):
        tools = await super().list_tools()
        for tool in tools:
            tool.inputSchema["additionalProperties"] = False
        return tools


def server(backend, source, app_id, service):
    if source not in SERVERS:
        raise ValueError("Unknown server")
    record = backend.registry.get(app_id)
    target = record.application.service(service)
    if not any(backend.adapters.get(i).source == source for i in target.integrations):
        raise ValueError("Unavailable integration")
    mcp = ScopedMCP("Shira " + source)

    @mcp.tool(name="read_" + source)
    async def read_scope() -> list[dict]:
        """Read only the configured service's bounded observations."""
        try:
            rows = await backend.collect(app_id, service, source=source, expected_revision=record.revision)
            return [row.model_dump(mode="json") for row in rows]
        except (OSError, ValueError, sqlite3.Error, TimeoutError):
            raise ValueError("Scoped observation unavailable") from None

    return mcp


def main(source=None):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    if source is None:
        parser.add_argument("source", choices=SERVERS)
    parser.add_argument("--application", required=True)
    parser.add_argument("--service", required=True)
    parser.add_argument("--state")
    args = parser.parse_args()
    try:
        instance = server(Backend(Registry(args.state)), source or args.source, args.application, args.service)
    except (ValueError, OSError, sqlite3.Error):
        parser.exit(1, "Invalid or unavailable application scope.\n")
    instance.run(transport="stdio")


if __name__ == "__main__":
    main()
