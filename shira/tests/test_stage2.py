"""Offline Stage 2 checks. No provider or telemetry network connections."""

import asyncio
from datetime import UTC, datetime, timedelta
import json
from unittest.mock import AsyncMock

import httpx
import pytest

from agent.contracts import LLMError, Reply, Usage
from agent.offline import MockProvider
from shira.backend import Backend
from shira.contracts import Application, Evidence, Incident, Observation
from shira.investigation import Investigator, Limits
from shira.monitor import Monitor, Incidents
from shira.providers import ChatProvider, Model
from shira.registry import Registry
from shira.telemetry import Logs, trace_summary, correlate


@pytest.fixture
def setup(tmp_path):
    root = tmp_path / "src"
    root.mkdir()
    (root / "requirements.txt").touch()
    backend = Backend(Registry(tmp_path / "state", create=True))
    app = Application.model_validate_json(json.dumps({
        "name": "sample", "root": str(root), "services": [{
            "name": "api", "language": "python", "thresholds": {"consecutive": 1, "cooldown_seconds": 30},
            "integrations": [{"adapter": "http", "url": "http://127.0.0.1:8012/status"},
                             {"adapter": "code"}, {"adapter": "git"}]}]}))
    return backend, backend.register(app)


def sample(record, end, status):
    incident = Incident(application=record.id, revision=record.revision, service="api",
                        start=end - timedelta(seconds=30), end=end)
    return (Evidence(incident=incident, source="health", adapter="http", recorded=end,
                     observation=Observation(kind="http_status", status="observed", value=status)),)


def reply(next=None, ref="e1"):
    return Reply(finish="stop", text=json.dumps({
        "hypotheses": [{"explanation": "Traffic saturation", "supporting": [ref], "opposing": []},
                       {"explanation": "Upstream latency", "supporting": [], "opposing": []}],
        "next": next, "limitations": ["No dependency evidence"]}),
        usage=Usage(prompt=300, completion=120, total=420, reasoning=30))


def test_deduplication_and_cooldown(setup):
    backend, app = setup
    store = Incidents(backend.registry)
    start = datetime.now(UTC) - timedelta(minutes=2)
    def record(offset, status):
        return store.record(sample(app, start + timedelta(seconds=offset), status))
    assert record(0, 503)
    assert not record(1, 503)
    store = Incidents(backend.registry)
    assert not record(2, 200)
    assert not record(3, 503)
    assert record(31, 503)
    assert not record(32, 503)
    assert len(store.list(app.id)) == 2


def test_no_llm_on_normal_poll(setup, monkeypatch):
    backend, app = setup
    monitor = Monitor(backend)
    investigator = AsyncMock()
    monkeypatch.setattr(backend, "collect", AsyncMock(return_value=sample(app, datetime.now(UTC), 200)))
    asyncio.run(monitor.run(app.id, once=True, investigator=investigator))
    investigator.run.assert_not_called()


def test_investigation(setup):
    backend, app = setup
    store = Incidents(backend.registry)
    detection = store.record(sample(app, datetime.now(UTC), 503))
    model = MockProvider(reply("code"), reply())
    run = Investigator(backend, model)
    report = asyncio.run(run.run(store, app.id, detection.incident.id))
    assert report.calls == 2 and report.tools == 1 and report.reasoning == 60 and report.charged == 840
    assert report.outcome == "suspected" and not report.repair_eligible
    assert store.report(app.id, detection.incident.id) == report
    with pytest.raises(ValueError):
        store.claim(app.id, detection.incident.id)


@pytest.mark.parametrize("bad", [reply("metrics"), reply(ref="ctx_123"), reply(ref="e55")])
def test_invalid_decision(setup, bad):
    backend, app = setup
    store = Incidents(backend.registry)
    detection = store.record(sample(app, datetime.now(UTC), 503))
    with pytest.raises(LLMError):
        asyncio.run(Investigator(backend, MockProvider(bad)).run(store, app.id, detection.incident.id))
    assert store.list(app.id)[0][1] == "failed"


def test_reservation_limit(setup):
    backend, app = setup
    store = Incidents(backend.registry)
    detection = store.record(sample(app, datetime.now(UTC), 503))
    report = asyncio.run(Investigator(backend, MockProvider(), limits=Limits(tokens=2048)).run(
        store, app.id, detection.incident.id))
    assert report.calls == 0 and report.outcome == "inconclusive"


def test_correlated_logs(setup):
    _, app = setup
    incident = sample(app, datetime.now(UTC), 503)[0].incident
    logs = Logs(incident)
    ids = ["a" * 32, "b" * 32]
    for trace in ids:
        logs.add(json.dumps({"trace_id": trace, "level": "ERROR", "message": "private text"}))
    traces = tuple(trace_summary(incident, {"traceID": trace, "durationMs": 50}) for trace in ids)
    evidence = [Evidence(incident=incident, source="logs", adapter="loki", recorded=incident.end,
                         observation=logs.result()),
                Evidence(incident=incident, source="traces", adapter="tempo", recorded=incident.end,
                         observation=Observation(kind="trace_count", status="observed", value=2, traces=traces))]
    assert len(correlate(evidence)) == 2
    assert "private text" not in str(evidence) and ids[0] not in str(evidence)


@pytest.mark.parametrize("name", ["groq", "openai-compatible"])
def test_provider_request(monkeypatch, name):
    from agent.contracts import Message, Request
    from shira.investigation import Decision
    model = Model(provider=name, model="offline", key_env="SHIRA_LLM_TEST_KEY", context_tokens=8192,
                  strict_json_schema=True, endpoint=None if name == "groq" else "https://example.invalid/chat/completions")
    monkeypatch.setenv(model.key_env, "synthetic")
    calls = []

    def response(request):
        calls.append(request)
        return httpx.Response(200, stream=httpx.ByteStream(json.dumps({
            "model": "offline", "choices": [{"message": {"role": "assistant", "content": reply().text},
                                             "finish_reason": "stop"}]}).encode()))

    client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: client(transport=httpx.MockTransport(response), **kw))
    result = asyncio.run(ChatProvider(model).attempt(Request((Message("user", "test"),), schema=Decision)))
    assert result.finish == "stop" and len(calls) == 1
    assert "tools" not in json.loads(calls[0].content) and b"synthetic" not in calls[0].content
