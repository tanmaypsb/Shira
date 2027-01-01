"""Offline checks for the V2 registry, scoped reads and approved storage."""

import asyncio
from datetime import UTC, datetime, timedelta
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3

import httpx
import pytest

from shira import adapters, retrieval
from shira.backend import Backend
from shira.contracts import Application, Integration, Report
from shira.projects import discover
from shira.registry import Registry, _decode, database


@pytest.fixture
def backend(tmp_path):
    return Backend(Registry(tmp_path / "state", create=True))


def project(path, *integrations, name="app", language="python"):
    path.mkdir(exist_ok=True)
    if language == "python":
        (path / "pyproject.toml").write_text("[project]\nname='test'")
    else:
        (path / "package.json").write_text("{}")
    return Application.model_validate_json(json.dumps({
        "name": name, "root": str(path), "services": [
            {"name": "api", "language": language, "integrations": integrations or [{"adapter": "code"}]}
        ]
    }))


def approval(path):
    return retrieval.Approval(files=(retrieval.ApprovedFile(
        path=path.name, sha256=sha256(path.read_bytes()).hexdigest()),))


def run(backend, record):
    return asyncio.run(backend.investigate(record.id, "api"))


@pytest.mark.parametrize("language", ["python", "node"])
def test_project(tmp_path, backend, language):
    root = tmp_path / "project"
    app = project(root, language=language)
    (root / ("app.py" if language == "python" else "index.js")).write_text("raise")
    (root / "node_modules").mkdir()
    (root / "node_modules/package.json").write_text("{}")
    assert discover(root) == [{"directory": ".", "languages": [language]}]
    record = backend.register(app)
    assert Registry(backend.registry.directory).get(record.id) == record
    assert run(backend, record).evidence[0].observation.value == 1
    assert backend.registry.path.stat().st_mode & 0o777 == 0o600


def test_revisions_and_cache(tmp_path, backend):
    app = project(tmp_path / "app")
    old = backend.register(app)
    assert backend.registry.get(old.id) == old
    updated = backend.register(app, replace=old.id)
    assert updated.revision == 2
    assert backend.registry.get(old.id) == updated
    with pytest.raises(ValueError):
        backend.registry.save(app, previous=old)
    with pytest.raises(ValueError):
        asyncio.run(backend.collect(old.id, "api", expected_revision=1))
    assert _decode.cache_info().maxsize == 32
    with database(backend.registry.path) as db, pytest.raises(sqlite3.OperationalError):
        db.execute("DELETE FROM applications")


def test_application_boundaries(tmp_path, backend):
    root = tmp_path / "project"
    record = backend.register(project(root))
    with pytest.raises(ValueError):
        backend.register(project(root / "sub", name="nested"))
    with pytest.raises(ValueError):
        asyncio.run(backend.collect(record.id, "other"))
    root.rename(tmp_path / "old")
    project(root)
    with pytest.raises(ValueError):
        backend.registry.get(record.id)


@pytest.mark.parametrize("bad", ["../x.log", "/x.log", ".hidden/x.log", "a/../x.log", "x.txt"])
def test_disallowed_logs(backend, tmp_path, bad):
    with pytest.raises(ValueError):
        backend.register(project(tmp_path / "app", {"adapter": "local_logs", "file": bad}))


@pytest.mark.parametrize("mode", ["symlink", "hardlink", "directory", "fifo"])
def test_file_substitution(backend, tmp_path, mode):
    root = tmp_path / "app"
    app = project(root, {"adapter": "local_logs", "file": "api.log"})
    path = root / "api.log"
    path.touch()
    record = backend.register(app)
    path.unlink()
    other = tmp_path / "other"
    other.write_text("private")
    if mode == "symlink":
        path.symlink_to(other)
    elif mode == "hardlink":
        os.link(other, path)
    elif mode == "directory":
        path.mkdir()
    else:
        os.mkfifo(path)
    assert run(backend, record).evidence[0].observation.status in ("rejected", "unavailable")


def test_private_state(tmp_path, backend):
    link = tmp_path / "link"
    link.symlink_to(backend.registry.directory)
    with pytest.raises(ValueError):
        Registry(link / "extra", create=True)
    assert not (link / "extra").exists()
    backend.registry.path.chmod(0o644)
    with pytest.raises(ValueError):
        backend.registry.list()


@pytest.mark.parametrize("url", [
    "http://localhost:9000/a", "http://example.org:9000/a", "http://127.0.0.1:9000/a?token=123",
    "http://127.0.0.1:9000/a#x", "http://user:pass@127.0.0.1:9000/a", "http://127.0.0.1:9000/%2e",
    "http://127.0.0.1:9000/../a", "http://127.0.0.1/a", "file:///tmp/file", "http://127.0.0.1:0/a",
])
def test_endpoint_rejected(url):
    with pytest.raises(ValueError):
        adapters.defaults().get(Integration(adapter="http", url=url))


@pytest.mark.parametrize("label", ['x"} or {job="x', "foo/bar", "a\nb"])
def test_selector_injection(label):
    with pytest.raises(ValueError):
        Integration(adapter="loki", url="http://127.0.0.1:9000", label=label)


def test_credentials_and_redirect(backend, tmp_path, monkeypatch):
    token = "private-test-token"
    key = "SHIRA_SOURCE_API_TOKEN"
    record = backend.register(project(tmp_path / "app", {
        "adapter": "http", "url": "http://127.0.0.1:9000/check", "token_env": key}))
    monkeypatch.delenv(key, raising=False)
    assert run(backend, record).evidence[0].observation.status == "rejected"
    monkeypatch.setenv(key, token)
    sent = []

    def respond(request):
        sent.append(request)
        return httpx.Response(302, headers={"Location": "https://example.org/"}, text=token)

    monkeypatch.setattr(httpx, "AsyncHTTPTransport", lambda **kw: httpx.MockTransport(respond))
    report = run(backend, record)
    assert len(sent) == 1 and sent[0].method == "GET"
    assert sent[0].headers["authorization"] == "Bearer " + token
    assert report.evidence[0].observation.status == "rejected"
    assert token not in report.model_dump_json() and token.encode() not in backend.registry.path.read_bytes()
    with pytest.raises(ValueError):
        Integration(adapter="http", token_env="GROQ_API_KEY")


@pytest.mark.parametrize("value", [b'{"data":{},"data":{}}', b'{"traces":NaN}', b'x' * 262145])
def test_invalid_response(backend, tmp_path, monkeypatch, value):
    record = backend.register(project(tmp_path / "app", {
        "adapter": "tempo", "url": "http://127.0.0.1:9000", "label": "api"}))
    monkeypatch.setattr(httpx, "AsyncHTTPTransport", lambda **kw: httpx.MockTransport(
        lambda req: httpx.Response(200, stream=httpx.ByteStream(value))))
    assert run(backend, record).evidence[0].observation.status == "rejected"


@pytest.mark.parametrize("source", ["loki", "prometheus", "tempo"])
@pytest.mark.parametrize("problem", ["foreign", "stale"])
def test_telemetry_scope(backend, tmp_path, monkeypatch, source, problem):
    record = backend.register(project(tmp_path / "app", {
        "adapter": source, "url": "http://127.0.0.1:9000", "label": "api"}))
    label = "other" if problem == "foreign" else "api"
    stamp = (datetime.now(UTC) - timedelta(seconds=120 if problem == "stale" else 2)).timestamp()
    ns = str(int(stamp * 1e9))
    result = {
        "tempo": {"traces": [{"traceID": "a" * 32, "rootServiceName": label, "startTimeUnixNano": ns}]},
        "prometheus": {"status": "success", "data": {"resultType": "vector", "result": [
            {"metric": {"job": label}, "value": [stamp, "1"]}]}},
        "loki": {"status": "success", "data": {"resultType": "streams", "result": [
            {"stream": {"service": label}, "values": [[ns, "private"]]}]}}
    }

    async def get(*args, **kwargs):
        return result[source]

    monkeypatch.setattr(adapters, "get", get)
    assert run(backend, record).evidence[0].observation.status == "rejected"


def test_docker_identity(backend, tmp_path, monkeypatch):
    record = backend.register(project(tmp_path / "app", {"adapter": "docker", "container": "a" * 64}))
    calls = []

    async def get(config, path, *, socket):
        calls.append((path, socket))
        return {"Id": "b" * 64, "State": {"Status": "exited", "Running": False}}

    monkeypatch.setattr(adapters, "get", get)
    assert run(backend, record).evidence[0].observation.status == "rejected"
    assert calls == [("/containers/" + "a" * 64 + "/json", "/var/run/docker.sock")]


def test_local_log_and_citations(backend, tmp_path):
    root = tmp_path / "app"
    app = project(root, {"adapter": "local_logs", "file": "api.log"})
    now = datetime.now(UTC)
    (root / "api.log").write_text(f"{now.isoformat()} secret\n{(now - timedelta(hours=2)).isoformat()} old")
    report = run(backend, backend.register(app))
    assert report.evidence[0].observation.value == 1 and "secret" not in report.model_dump_json()
    with pytest.raises(ValueError):
        Report.model_validate_json(report.model_dump_json().replace('"citations":[]', '"citations":["ctx_fake"]'))


def test_retrieval_isolation(backend, tmp_path):
    registry = backend.registry
    for name in ("alpha", "beta"):
        app = project(tmp_path / name, name=name)
        record = backend.register(app)
        path = Path(app.root) / "app.py"
        path.write_text(name)
        retrieval.index(registry, record.id, "api", approval(path))
        assert retrieval.search(registry, record.id, "api", name)[0]["excerpt"] == name
    assert not retrieval.search(registry, record.id, "api", "alpha")
    old = approval(path)
    path.write_text("token = 'private'")
    for item in (old, approval(path)):
        with pytest.raises(ValueError):
            retrieval.index(registry, record.id, "api", item)
    backend.register(app, replace=record.id)
    with pytest.raises(OSError):
        retrieval.search(registry, record.id, "api", "beta")


@pytest.mark.parametrize("seconds", [True, 0, 901])
def test_window(backend, tmp_path, seconds):
    record = backend.register(project(tmp_path / "app"))
    with pytest.raises(ValueError):
        asyncio.run(backend.collect(record.id, "api", seconds))
