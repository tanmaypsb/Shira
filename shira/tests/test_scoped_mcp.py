"""Run with the MCP environment, independently of the agent environment."""

import asyncio
from unittest.mock import AsyncMock

import pytest
from mcp.server.fastmcp.exceptions import ToolError

from shira.backend import Backend
from shira.contracts import Application, Integration, Service
from shira.mcp import SERVERS, server
from shira.registry import Registry


@pytest.mark.parametrize("source", SERVERS)
def test_scoped_tool(tmp_path, source, monkeypatch):
    root = tmp_path / "project"
    root.mkdir()
    (root / "requirements.txt").touch()
    url = "http://127.0.0.1:9876"
    integrations = (
        Integration(adapter="http", url=url + "/check"),
        Integration(adapter="prometheus", url=url, label="api"),
        Integration(adapter="loki", url=url, label="api"),
        Integration(adapter="tempo", url=url, label="api"),
        Integration(adapter="code"), Integration(adapter="git"),
    )
    app = Application(name="sample", root=str(root), services=(
        Service(name="api", language="python", integrations=integrations),))
    backend = Backend(Registry(tmp_path / "state", create=True))
    record = backend.register(app)
    instance = server(backend, source, record.id, "api")
    tool, = asyncio.run(instance.list_tools())
    assert tool.name == "read_" + source
    assert tool.inputSchema["additionalProperties"] is False
    probe = AsyncMock()
    monkeypatch.setattr(backend, "_observe", probe)
    for args in ({"service": "other"}, {"url": url}, {"query": "anything"}, {"application": "other"}):
        with pytest.raises(ValueError):
            asyncio.run(instance.call_tool(tool.name, args))
    backend.register(app, replace=record.id)
    with pytest.raises(ToolError, match="Scoped observation unavailable"):
        asyncio.run(instance.call_tool(tool.name, {}))
    probe.assert_not_called()
