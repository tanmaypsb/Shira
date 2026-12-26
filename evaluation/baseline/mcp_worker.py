"""Four actual FastMCP sessions in a networkless subprocess. The only HTTP path is the lab broker."""

import asyncio
from contextlib import AsyncExitStack
from functools import partial
import importlib.util
import json
import os
import sys

import httpx
from mcp.shared.memory import create_connected_server_and_client_session

SERVERS = {"health": "check_service_health", "metrics": "query_shira_metrics",
           "logs": "query_shira_logs", "traces": "search_traces"}


def send(obj):
    print(json.dumps(obj, allow_nan=False, separators=(",", ":")), flush=True)


def receive():
    data = sys.stdin.buffer.readline(1024 * 1024 + 1)
    if len(data) > 1024 * 1024 or not data.endswith(b"\n"):
        raise ValueError("Invalid broker frame")
    return json.loads(data)


class LabHTTP(httpx.AsyncBaseTransport):
    async def handle_async_request(self, request):
        if request.method != "GET" or request.url.scheme != "http":
            raise ValueError("Not a lab observation")
        send({"get": str(request.url)})
        response = receive()
        return httpx.Response(response["status"], content=response["body"].encode())


async def serve():
    if any(os.path.exists(path) for path in ("/home", "/run", "/var/run/docker.sock", "/app/.git", "/app/private")):
        raise ValueError("Unsafe MCP namespace")
    with open("/proc/net/dev") as net:
        if [row.split(":")[0].strip() for row in net.readlines()[2:]] != ["lo"]:
            raise ValueError("Unsafe MCP network")
    os.environ.update(SHIRA_PROMETHEUS_URL="http://prometheus:9090", SHIRA_LOKI_URL="http://loki:3100",
                      SHIRA_TEMPO_URL="http://tempo:3200")
    httpx.AsyncClient = partial(httpx.AsyncClient, transport=LabHTTP())
    sessions = {}
    async with AsyncExitStack() as stack:
        for name, tool in SERVERS.items():
            spec = importlib.util.spec_from_file_location(name, f"/app/{name}.py")
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
            if name == "health":
                module.SERVICES = {"gateway": "http://gateway:8000"}
            session = await stack.enter_async_context(create_connected_server_and_client_session(module.mcp))
            tools = {entry.name for entry in (await session.list_tools()).tools}
            if tool not in tools or (name == "traces" and "get_trace_by_id" not in tools):
                raise ValueError("Unexpected MCP interface")
            sessions[name] = session
        send({"ready": True})
        while True:
            call = receive()
            if call == {"stop": True}:
                return
            name, operation = call["source"], call["operation"]
            if operation != SERVERS[name] and (name, operation) != ("traces", "get_trace_by_id"):
                raise ValueError("Denied MCP operation")
            result = await sessions[name].call_tool(operation, arguments=call["args"])
            if result.isError:
                raise ValueError("Invalid MCP response")
            content = result.structuredContent
            if content is None and len(result.content) == 1 and result.content[0].type == "text":
                # Health's bare dict return annotation produces a single JSON text block.
                content = json.loads(result.content[0].text)
            if type(content) is not dict:
                raise ValueError("Invalid MCP content")
            send({"result": content})


if __name__ == "__main__":
    asyncio.run(serve())
