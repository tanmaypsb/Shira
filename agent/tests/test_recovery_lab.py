"""The controller and wire paths use memory-only Engine and probes."""

import asyncio
from datetime import timedelta
import errno
import json
import socket
from uuid import uuid4

import httpx
import pytest

from agent.baseline.contracts import BoundaryError
from agent.recovery import controller as ctl, docker, evidence as ev, probe
from agent.recovery.storage import _write
from agent.tests.test_recovery import Fake, pin, lab, outage


class Engine:
    def __init__(self, plan):
        self.plan = plan
        self.containers = {}
        self.network = None
        self.calls = []
        self.lost = None

    def handle(self, request):
        method, path = request.method, request.url.path
        self.calls.append((method, path))
        if path == "/info":
            return httpx.Response(200, json={"ID": self.plan.engine, "OSType": "linux",
                                             "SecurityOptions": ["name=rootless"]})
        if path == "/volumes":
            return httpx.Response(200, json={"Volumes": []})
        if path == "/networks":
            return httpx.Response(200, json=[self.network] if self.network else [])
        if path == "/containers/json":
            return httpx.Response(200, json=list(self.containers.values()))
        if path.startswith("/images/"):
            return httpx.Response(200, json={"Id": path.split("/")[2], "Os": "linux"})
        if path == "/networks/create":
            self.network = json.loads(request.content) | {"Id": "a" * 64, "Containers": {}}
            return httpx.Response(201, json={"Id": self.network["Id"]})
        if path == "/containers/create":
            name = request.url.params["name"]
            ident = uuid4().hex * 2
            data = json.loads(request.content)
            self.containers[ident] = {"Id": ident, "Name": "/" + name, "Image": data["Image"],
                                      "Config": {"Labels": data["Labels"]}, "HostConfig": data["HostConfig"],
                                      "Mounts": [], "State": {"Status": "created"}}
            if self.lost == "create":
                raise httpx.ReadTimeout("lost")
            return httpx.Response(201, json={"Id": ident})
        ident = path.split("/")[2]
        if method == "GET":
            return httpx.Response(200, json=self.network if path.startswith("/networks/") else self.containers[ident])
        if method == "DELETE":
            if path.startswith("/networks/"):
                assert not self.containers
                self.network = None
            else:
                del self.containers[ident]
            return httpx.Response(204)
        if path.endswith("/start"):
            self.containers[ident]["State"] = {"Status": "running", "Running": True, "Health": {"Status": "healthy"}}
        elif path.endswith("/stop"):
            assert self.containers[ident]["Config"]["Labels"]["com.docker.compose.service"] == "orders"
            if self.lost == "stop":
                raise httpx.ReadTimeout("lost")
        else:
            raise AssertionError(path)
        return httpx.Response(204)


@pytest.fixture
def controller(tmp_path, monkeypatch):
    root, pins = tmp_path / "root", tmp_path / "pins"
    session = uuid4().hex
    directory = root / ("lifecycle-" + session)
    for path in (root, pins, directory, root / session):
        path.mkdir(mode=0o700)
    plan = ctl.Plan(session=session, engine="isolated-rootless", production_engine="production-engine",
                    issued=ctl.now(), expires=ctl.now() + timedelta(minutes=30), images=ctl.IMAGES,
                    fixture=ev.ORDERS_DIGEST, probe_sha256=ctl.PROBE_SHA, tempo_sha256=ctl.TEMPO_SHA)
    _write(directory / "plan.json", plan)
    for kind, value in (("plan", ev.digest(plan)), ("fixture", plan.fixture)):
        path = pins / f"{session}-{kind}.sha256"
        path.write_text(value + "\n")
        path.chmod(0o600)
    journal = ctl.Journal(root, pins, session)
    mock = Engine(plan)
    monkeypatch.setattr(docker, "_socket", lambda socket: tmp_path)
    monkeypatch.setattr(ctl, "_execute", lambda *args: b"")
    async def inspect(self, owner):
        fake = Fake(owner)
        fake.running = True
        return await fake.inspect(owner)

    monkeypatch.setattr(docker._Docker, "inspect", inspect)
    monkeypatch.setattr(docker._Engine, "_engine", lambda self, lab: httpx.AsyncClient(
        transport=httpx.MockTransport(mock.handle), base_url="http://localhost", trust_env=False))
    return ctl.Controller(journal), mock


def baseline(controller, monkeypatch):
    control, mock = controller
    lab = asyncio.run(control.prepare())
    pin(type("Owner", (), {"pins": control.journal.pins, "lab": lab})(), "lab", ev.digest(lab))
    fake = Fake(lab)
    fake.running = True

    async def inspect(self, owner):
        return await fake.inspect(owner)

    async def workload(self, owner):
        fake.body = json.dumps(ev.FIXTURE).encode()
        return await fake.workload(owner)

    monkeypatch.setattr(docker._Docker, "inspect", inspect)
    monkeypatch.setattr(docker._Docker, "workload", workload)
    assert asyncio.run(control.baseline()).body_sha256 == ev.ORDERS_DIGEST
    return lab, fake


def test_lifecycle_and_scoped_cleanup(controller, monkeypatch):
    control, mock = controller
    lab, fake = baseline(controller, monkeypatch)
    with pytest.raises(BoundaryError):
        asyncio.run(control.prepare())
    # Docker's stopped timestamp must be after the durable stop intent.
    async def inspect(self, owner):
        if control.journal.events[-1].step == "stopping":
            fake.finished = ctl.now()
            fake.running = False
        else:
            fake.running = True
            fake.finished = lab.issued
        return await fake.inspect(owner)

    monkeypatch.setattr(docker._Docker, "inspect", inspect)
    assert asyncio.run(control.stop()).state == "exited"
    with pytest.raises(BoundaryError):
        asyncio.run(control.stop())
    assert [path for method, path in mock.calls if path.endswith("/stop")] == [
        "/containers/" + lab.orders.container + "/stop"]
    asyncio.run(control.cleanup())
    assert not mock.containers and mock.network is None
    control.journal.load()
    assert control.journal.events[-1].step == "clean"
    assert len([p for m, p in mock.calls if m == "DELETE"]) == 8


@pytest.mark.parametrize("fault", ["foreign", "wrong_image", "wrong_label", "network", "replacement", "volume"])
def test_cleanup_refuses_unowned_resource(controller, fault):
    control, mock = controller
    lab = asyncio.run(control.prepare())
    obj = mock.containers[lab.orders.container]
    if fault == "foreign":
        mock.containers["b" * 64] = {"Id": "b" * 64}
    elif fault == "wrong_image":
        obj["Image"] = "sha256:" + "1" * 64
    elif fault == "wrong_label":
        obj["Config"]["Labels"]["shira.c4.session"] = uuid4().hex
    elif fault == "network":
        mock.network["Internal"] = False
    elif fault == "replacement":
        obj["Id"] = "b" * 64
    else:
        obj["Mounts"] = [{"Type": "volume"}]
    with pytest.raises(BoundaryError):
        asyncio.run(control.cleanup())
    assert not any(m == "DELETE" for m, _ in mock.calls)


def test_lost_creation_quarantined(controller):
    control, mock = controller
    mock.lost = "create"
    with pytest.raises(httpx.ReadTimeout):
        asyncio.run(control.prepare())
    assert control.journal.events[-1].step == "creating"
    for action in (control.prepare, control.cleanup):
        with pytest.raises(BoundaryError):
            asyncio.run(action())
    assert not any(m == "DELETE" for m, _ in mock.calls)


def test_reject_wrong_pin_and_stop_without_baseline(controller):
    control, mock = controller
    journal = control.journal
    with pytest.raises(BoundaryError):
        asyncio.run(control.stop())
    pin_file = journal.pins / (journal.plan.session + "-fixture.sha256")
    pin_file.write_text("0" * 64 + "\n")
    with pytest.raises(BoundaryError):
        asyncio.run(control.prepare())
    assert not mock.calls


def test_reject_changed_journal_and_concurrent_claim(controller):
    control, mock = controller
    asyncio.run(control.prepare())
    with control.journal.lock():
        with pytest.raises(BlockingIOError):
            asyncio.run(control.cleanup())
    path = control.journal.path / "00.json"
    path.write_bytes(path.read_bytes().replace(b"prepare", b"cleanup"))
    with pytest.raises(BoundaryError):
        asyncio.run(control.cleanup())
    assert not any(m == "DELETE" for m, _ in mock.calls)


def test_two_record_fixture_exact():
    data = json.dumps(ev.FIXTURE[::-1], indent=2)
    assert ev.fixture_digest(data) == ev.ORDERS_DIGEST
    assert ev.fixture_digest(json.dumps(ev.FIXTURE[:1])) != ev.ORDERS_DIGEST
    assert ev.fixture_digest(data.replace("synthetic-a", "synthetic-b")) != ev.ORDERS_DIGEST
    with pytest.raises(ValueError):
        ev.fixture_digest(data.replace('"quantity": 2', '"quantity": 2, "quantity": 2'))


def test_fixed_probe_ignores_external_targets(monkeypatch):
    monkeypatch.setattr(probe.http.client, "HTTPConnection", lambda *a, **k: pytest.fail("Unexpected network"))
    for action, trace_id in (("http://example.org", None), ("trace", "../private"), ("gateway", None),
                             ("orders", "other")):
        with pytest.raises((ValueError, KeyError, TypeError)):
            probe.read(action, trace_id)


@pytest.mark.parametrize("errno, expected", [
    (socket.EAI_NONAME, "name_unavailable"), (socket.EAI_AGAIN, None),
])
def test_dns_outcomes_remain_distinct(monkeypatch, errno, expected):
    def fail(*args, **kwargs):
        raise socket.gaierror(errno, "synthetic")

    monkeypatch.setattr(probe.http.client.HTTPConnection, "request", fail)
    if expected:
        assert probe.read("orders", None) == {"failure": expected}
    else:
        with pytest.raises(socket.gaierror):
            probe.read("orders", None)


@pytest.mark.parametrize("error, expected", [
    (ConnectionRefusedError, "connection_refused"), (TimeoutError, "connect_timeout"),
])
def test_direct_connection_only(monkeypatch, error, expected):
    def fail(self):
        assert self.host == "172.18.0.3" and self.port == 8000
        raise error()

    monkeypatch.setattr(probe.http.client.HTTPConnection, "connect", fail)
    assert probe.read("orders", None, "172.18.0.3") == {"failure": expected}
    for action, address in (("gateway", "172.18.0.3"), ("orders", "8.8.8.8"), ("orders", "127.0.0.1")):
        with pytest.raises(ValueError):
            probe.read(action, None, address)


def test_response_timeout_is_not_connect_timeout(monkeypatch):
    monkeypatch.setattr(probe.http.client.HTTPConnection, "connect", lambda self: None)

    def fail(*args, **kwargs):
        raise TimeoutError

    monkeypatch.setattr(probe.http.client.HTTPConnection, "request", fail)
    with pytest.raises(TimeoutError):
        probe.read("orders", None, "172.18.0.3")


@pytest.mark.parametrize("number", [errno.EHOSTUNREACH, errno.ENETUNREACH])
def test_only_host_unreachable_is_classified_at_connect(monkeypatch, number):
    def fail(self):
        raise OSError(number, "synthetic")

    monkeypatch.setattr(probe.http.client.HTTPConnection, "connect", fail)
    if number == errno.EHOSTUNREACH:
        assert probe.read("orders", None, "172.18.0.3") == {"failure": "host_unreachable"}
    else:
        with pytest.raises(OSError):
            probe.read("orders", None, "172.18.0.3")


def bridge():
    owner = ev.Lab.parse(lab().model_copy(update={"version": "c4-isolated-lab-v2"}))
    name = owner.project + "_lab"
    net = {"Id": owner.network, "Internal": True, "Name": name, "Driver": "bridge",
           "IPAM": {"Config": [{"Subnet": "172.18.0.0/16"}]}, "Containers": {}}
    objects = {}
    for index, service in enumerate(ev.SERVICES, 2):
        resource = getattr(owner, service)
        ip, endpoint = f"172.18.0.{index}", f"{index:064x}"
        info = {"IPAddress": ip, "EndpointID": endpoint, "NetworkID": owner.network, "Aliases": [service]}
        objects[service] = {"Id": resource.container, "Image": "sha256:" + resource.image,
                            "State": {"Running": True, "Status": "running"},
                            "NetworkSettings": {"Networks": {name: info}}}
        net["Containers"][resource.container] = {"Name": owner.project + "-" + service,
                                                "IPv4Address": ip + "/16", "EndpointID": endpoint}
    return owner, net, objects


def removed():
    owner, net, objects = bridge()
    previous = docker._endpoint(owner, net, objects, None)
    del net["Containers"][owner.orders.container]
    orders = objects["orders"]
    orders["State"] = {"Running": False, "Status": "exited"}
    orders["NetworkSettings"]["Networks"][net["Name"]].update(IPAddress="", EndpointID="")
    return owner, net, objects, previous


def test_verified_endpoint_removal_and_reassignment():
    owner, net, objects, prior = removed()
    assert docker._endpoint(owner, net, objects, prior) == prior
    with pytest.raises(BoundaryError):
        docker._endpoint(owner, net, objects, None)
    orders = objects["orders"]
    orders["State"] = {"Running": True, "Status": "running"}
    endpoint, address = "f" * 64, "172.18.0.21"
    orders["NetworkSettings"]["Networks"][net["Name"]].update(IPAddress=address, EndpointID=endpoint)
    net["Containers"][owner.orders.container] = {"Name": owner.project + "-orders",
                                                  "IPv4Address": address + "/16", "EndpointID": endpoint}
    updated = docker._endpoint(owner, net, objects, prior)
    assert updated.endpoint_id == endpoint and updated.address == address and updated.target == prior.target


@pytest.mark.parametrize("fault", ["stale_ip", "foreign", "replacement", "running", "network", "old_endpoint",
                                   "changed_image", "wrong_prior", "alias"])
def test_endpoint_rejects_contradictory_inventory(fault):
    owner, net, objects, prior = removed()
    orders = objects["orders"]
    peer = objects["gateway"]["NetworkSettings"]["Networks"][net["Name"]]
    member = net["Containers"][owner.gateway.container]
    if fault == "stale_ip":
        peer["IPAddress"] = prior.address
        member["IPv4Address"] = prior.address + "/16"
    elif fault == "foreign":
        net["Containers"]["f" * 64] = member
    elif fault == "replacement":
        orders["Id"] = "f" * 64
    elif fault == "running":
        orders["State"]["Status"] = "running"
    elif fault == "network":
        net["Id"] = "f" * 64
    elif fault == "old_endpoint":
        orders["NetworkSettings"]["Networks"][net["Name"]]["EndpointID"] = prior.endpoint_id
    elif fault == "changed_image":
        orders["Image"] = "sha256:" + "f" * 64
    elif fault == "wrong_prior":
        prior = prior.model_copy(update={"lab_sha256": "f" * 64})
    elif fault == "alias":
        peer["Aliases"].append("orders")
    with pytest.raises(BoundaryError):
        docker._endpoint(owner, net, objects, prior)


def test_timeout_needs_bound_stopped_endpoint():
    owner, _, _, prior = removed()
    fake = Fake(owner)
    fake.changes = {"readiness": "removed_endpoint_timeout", "endpoint": prior}
    evidence = outage(fake)
    assert evidence.version == "c4-outage-v2" and evidence.inspection.stopped()
    for change in ({"endpoint": None}, {"state": "running"}, {"readiness": "healthy"},
                   {"readiness": "name_unavailable"}, {"target": owner.gateway}):
        with pytest.raises(ValueError):
            ev.Outage.parse(evidence.model_copy(update={
                "inspection": evidence.inspection.model_copy(update=change)}))


def test_unreachable_requires_v3_and_the_same_verified_stop():
    owner, _, _, prior = removed()
    fake = Fake(owner)
    fake.changes = {"readiness": "removed_endpoint_unreachable", "endpoint": prior}
    with pytest.raises(ValueError, match="C4 contract rejected"):
        outage(fake)
    owner = ev.Lab.parse(owner.model_copy(update={"version": "c4-isolated-lab-v3"}))
    fake = Fake(owner)
    fake.changes = {"readiness": "removed_endpoint_timeout"}
    first = outage(fake).inspection
    fake.changes = {"readiness": "removed_endpoint_unreachable"}
    later = outage(fake).inspection
    assert later.same_stop(first) and first.same_stop(later)
    assert not first.same_stop(later.model_copy(update={"finished": first.finished + timedelta(seconds=1)}))
    assert not first.same_stop(later.model_copy(update={"endpoint": None}))


def test_reject_unattested_engine(controller):
    control, mock = controller
    mock.plan = mock.plan.model_copy(update={"engine": mock.plan.production_engine})
    with pytest.raises(BoundaryError):
        asyncio.run(control.prepare())
    assert not any(m == "POST" for m, _ in mock.calls)


def test_interrupted_stop_is_never_reissued(controller, monkeypatch):
    control, mock = controller
    lab, fake = baseline(controller, monkeypatch)
    mock.lost = "stop"
    with pytest.raises(httpx.ReadTimeout):
        asyncio.run(control.stop())
    assert control.journal.events[-1].step == "stopping"
    with pytest.raises(BoundaryError):
        asyncio.run(control.stop())
    assert sum(path.endswith("/stop") for method, path in mock.calls) == 1
    asyncio.run(control.cleanup())
    assert not mock.containers and mock.network is None


def test_preparation_configuration_has_no_exposed_ports_or_shared_database(controller):
    control, _ = controller
    for name in ctl.ORDER:
        spec = ctl.config(control.lab, name, "synthetic")
        host = spec["HostConfig"]
        assert "PortBindings" not in host and not host.get("Privileged")
        assert host["RestartPolicy"] == {"Name": "no"}
        assert "VolumesFrom" not in host
        assert spec["Image"] == "sha256:" + ctl.IMAGES[name]
        assert host["NetworkMode"] == control.lab.project + "_lab"
        if name == "postgres":
            assert list(host["Tmpfs"]) == ["/var/lib/postgresql/data"]
        if name == "orders":
            assert "app.operational:app" in spec["Cmd"]
        if name == "tempo":
            assert spec["Cmd"] == ["-config.file=/etc/tempo/tempo.yaml", "-reporting.enabled=false"]


def test_exited_tempo_blocks_seeding_and_ready(controller, monkeypatch):
    control, mock = controller
    original = mock.handle
    seeded = []
    monkeypatch.setattr(ctl, "_execute", lambda *args: seeded.append(args))

    def handle(request):
        reply = original(request)
        if request.url.path.endswith("/start"):
            container = mock.containers[request.url.path.split("/")[2]]
            if container["Config"]["Labels"]["com.docker.compose.service"] == "tempo":
                container["State"] = {"Running": False, "Status": "exited", "ExitCode": 2}
        return reply

    monkeypatch.setattr(mock, "handle", handle)
    with pytest.raises(BoundaryError):
        asyncio.run(control.prepare())
    assert not seeded and not (control.journal.session / "lab.json").exists()
    assert control.journal.events[-1].name == "tempo"
    asyncio.run(control.cleanup())
    assert not mock.containers and mock.network is None


def test_unavailable_telemetry_before_seeding_blocks_publication(controller, monkeypatch):
    control, _ = controller
    seeded = []
    monkeypatch.setattr(ctl, "_execute", lambda *args: seeded.append(args))

    async def unavailable(self, owner):
        raise BoundaryError("Unavailable telemetry")

    monkeypatch.setattr(docker._Docker, "inspect", unavailable)
    with pytest.raises(BoundaryError):
        asyncio.run(control.prepare())
    assert not seeded and not (control.journal.session / "lab.json").exists()
    assert not any(event.step == "ready" for event in control.journal.events)
    asyncio.run(control.cleanup())


def test_tempo_warmup_is_read_only_and_precedes_seeding(controller, monkeypatch):
    control, mock = controller
    checks = []
    inspect = docker._Docker.inspect

    async def warming(self, owner):
        checks.append(control.journal.events[-1].step)
        if len(checks) == 1:
            raise docker.TempoStarting("not ready")
        return await inspect(self, owner)

    monkeypatch.setattr(docker._Docker, "inspect", warming)
    asyncio.run(control.prepare())
    assert checks == ["started", "started"]
    assert sum(entry.step == "seeding" for entry in control.journal.events) == 1
    assert sum(path.endswith("/start") for _, path in mock.calls) == 7
    assert control.journal.events[-1].step == "ready"
    asyncio.run(control.cleanup())


def test_client_error_event_must_be_timed_and_consistent():
    from agent.tests.test_recovery import sample

    def event(trace, client, rows):
        client["attributes"].pop()
        client["events"] = [{"name": "exception", "timeUnixNano": client["endTimeUnixNano"],
                             "attributes": [{"key": "exception.type", "value": {"stringValue": "httpx.ConnectError"}}]}]

    assert sample(edit=event).client_result == "connection_error"

    def stale(trace, client, rows):
        event(trace, client, rows)
        client["events"][0]["timeUnixNano"] = "0"

    with pytest.raises(BoundaryError):
        sample(edit=stale)
