"""Private C4 lab lifecycle. The only fault is a single owned Orders stop."""

import asyncio
from contextlib import asynccontextmanager, contextmanager
from datetime import UTC, datetime, timedelta
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
from secrets import token_hex
from typing import Literal

from pydantic import AwareDatetime, Field, model_validator

from agent.baseline.contracts import Digest, IncidentId, Record
from agent.contracts import _unique
from evaluation.capture.runtime import _execute
from .docker import PROBE_SHA, TempoStarting, _Docker, _Engine
from .evidence import ORDERS_DIGEST, SERVICES, Inspection, Lab, Resource, Workload, digest, require, utc
from .storage import _private, _read as read_private, _record, _write, roots

# Reviewed local image IDs. No tag resolution, registry, pull or build.
IMAGES = {
    "postgres": "b0f9560a2de083e2cc7382e75f808c7381a32852a7ec49117deedb300e552b24",
    "tempo": "65a5789759435f1ef696f1953258b9bbdb18eb571d5ce711ff812d2e128288a4",
    "gateway": "ae14eb0b48521f95eb9c54a867d45b71e76bf612d5c70700a2a1bd872da3ca84",
    "orders": "c01efa46f874e8d86072277661dadf79d1014815e6aa8054ac012d0ee34232e4",
    "inventory": "9d5709812ae62689cd2640342efc1cd905ae64f0a714aba3440be95d887ae11b",
    "payments": "62ee084ffdf07dca41d3a70e5bfda6f5d9320f0ccb32c0fe0d434ab2e501debb",
}
IMAGES["probe"] = IMAGES["gateway"]
ORDER = ("postgres", "tempo", "probe", "inventory", "payments", "orders", "gateway")
TEMPO = Path(__file__).resolve().parents[2] / "infrastructure/tempo/tempo.yaml"
TEMPO_SHA = sha256(TEMPO.read_bytes()).hexdigest()
PRIVATE = {"PATH": "/usr/bin:/bin", "HOME": str(Path.home())}
SQL = """BEGIN;
INSERT INTO orders (order_id,product_name,quantity,unit_price,status,created_at)
VALUES ('00000000-0000-4000-8000-000000000001','synthetic-a',2,1.25,'created','2026-01-01T00:00:00Z'),
       ('00000000-0000-4000-8000-000000000002','synthetic-b',3,2.50,'created','2026-01-02T00:00:00Z');
COMMIT;"""


def now():
    return datetime.now(UTC)


class Plan(Record):
    version: Literal["c4-lab-plan-v1", "c4-lab-plan-v2", "c4-lab-plan-v3"] = "c4-lab-plan-v3"
    session: IncidentId
    engine: str = Field(pattern=r"^[A-Za-z0-9:-]{12,128}$")
    production_engine: str = Field(pattern=r"^[A-Za-z0-9:-]{12,128}$")
    issued: AwareDatetime
    expires: AwareDatetime
    images: dict[str, Digest]
    fixture: Digest
    probe_sha256: Digest
    tempo_sha256: Digest
    fault: Literal["one_orders_stop"] = "one_orders_stop"
    cleanup: Literal["owned_resources_only"] = "owned_resources_only"

    @property
    def project(self):
        return "shira-c4-" + self.session

    @property
    def socket(self):
        return f"unix:///run/user/{os.getuid()}/{self.project}.sock"

    @model_validator(mode="after")
    def check(self):
        utc(self.issued)
        utc(self.expires)
        # Historical probes are admitted only for reading their original pinned journals.
        expected = {
            "c4-lab-plan-v1": "7eedbbe2e8446a38fdf98c36ef16e1af40c75f86619c791cb84845bd5acff660",
            "c4-lab-plan-v2": "52c849e6ba387a809698fddc912a2dabede2fd94c7f407025ee58a8e96d25131",
            "c4-lab-plan-v3": PROBE_SHA,
        }[self.version]
        require(self.engine != self.production_engine and self.images == IMAGES
                and self.fixture == ORDERS_DIGEST and self.probe_sha256 == expected
                and self.tempo_sha256 == TEMPO_SHA and timedelta(0) < self.expires - self.issued <= timedelta(hours=1))
        return self

    def lab(self, resources):
        require(set(resources) == {*SERVICES, "network"})
        version = self.version.replace("c4-lab-plan-", "c4-isolated-lab-")
        return Lab(version=version, mode="owner_authorized_isolated_recovery", session=self.session, socket=self.socket,
                   engine=self.engine, production_engine=self.production_engine, network=resources["network"],
                   issued=self.issued, expires=self.expires, fixture=self.fixture,
                   **{name: Resource(container=resources[name], image=self.images[name]) for name in SERVICES})


def labels(plan, name):
    values = {"com.docker.compose.project": plan.project, "shira.c4.session": plan.session}
    if name != "network":
        values.update({"com.docker.compose.service": name, "shira.c4.administration": "enabled"})
    return values


def config(plan, name, secret):
    """Fixed service definitions with no published ports, named volumes or host sockets."""
    network = plan.project + "_lab"
    host = {"NetworkMode": network, "RestartPolicy": {"Name": "no"}, "Memory": 512 * 1024**2,
            "PidsLimit": 128, "LogConfig": {"Type": "json-file", "Config": {"max-size": "2m", "max-file": "1"}}}
    obj = {"Image": "sha256:" + plan.images[name], "Labels": labels(plan, name), "HostConfig": host,
           "NetworkingConfig": {"EndpointsConfig": {network: {"Aliases": [name]}}}}
    health = ["CMD", "python", "-IB", "-c",
              "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=1)"]
    if name == "postgres":
        obj["Env"] = ["POSTGRES_USER=shira", "POSTGRES_DB=shira", "POSTGRES_PASSWORD=" + secret]
        host["Tmpfs"] = {"/var/lib/postgresql/data": "size=256m"}
        health = ["CMD", "pg_isready", "-U", "shira", "-d", "shira"]
    elif name == "tempo":
        require(TEMPO.resolve() == TEMPO and sha256(TEMPO.read_bytes()).hexdigest() == plan.tempo_sha256)
        obj["Cmd"] = ["-config.file=/etc/tempo/tempo.yaml", "-reporting.enabled=false"]
        host["Binds"] = [str(TEMPO) + ":/etc/tempo/tempo.yaml:ro"]
        host["Tmpfs"] = {"/var/tempo": "size=256m,uid=10001,gid=10001"}
        return obj
    elif name == "probe":
        obj["Cmd"] = ["python", "-IB", "-c", "import time; time.sleep(3600)"]
        return obj
    elif name == "gateway":
        obj["Env"] = ["ORDERS_URL=http://orders:8000", "PAYMENTS_URL=http://payments:8000",
                      "INVENTORY_URL=http://inventory:8000",
                      "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT=http://tempo:4318/v1/traces"]
    else:
        obj["Env"] = [f"DATABASE_URL=postgresql+psycopg://shira:{secret}@postgres:5432/shira"]
        if name == "orders":
            obj["Env"] += ["OTEL_SERVICE_NAME=orders", "OTEL_EXPORTER_OTLP_ENDPOINT=http://tempo:4318",
                           "OTEL_EXPORTER_OTLP_PROTOCOL=http/protobuf", "OTEL_TRACES_EXPORTER=otlp",
                           "OTEL_METRICS_EXPORTER=none", "OTEL_LOGS_EXPORTER=none"]
            obj["Cmd"] = ["opentelemetry-instrument", "uvicorn", "app.operational:app",
                          "--host", "0.0.0.0", "--port", "8000"]
    obj["Healthcheck"] = {"Test": health, "Interval": 2_000_000_000, "Timeout": 2_000_000_000, "Retries": 5}
    return obj


class Event(Record):
    plan: Digest
    previous: Digest | None
    at: AwareDatetime
    step: Literal["prepare", "creating", "created", "starting", "started", "seeding", "seeded", "ready",
                  "baseline", "stopping", "stopped", "cleanup", "removing", "removed", "clean"]
    name: Literal["postgres", "tempo", "probe", "inventory", "payments", "orders", "gateway", "network"] | None
    identity: Digest | None
    workload: Workload | None
    inspection: Inspection | None


class Journal:
    """An interrupted operation remains pending. Cleanup uses only recorded full IDs."""

    def __init__(self, root, pins, session):
        self.root, self.pins = root, pins
        require(len(session) == 32 and all(c in "0123456789abcdef" for c in session))
        self.path = root / ("lifecycle-" + session)
        self.session = root / session
        for path in (root, pins, self.path, self.session):
            _private(path, directory=True)
        self.plan = _record(self.path / "plan.json", Plan)
        require(self.plan.session == session)
        for kind, value in (("plan", digest(self.plan)), ("fixture", self.plan.fixture)):
            require(read_private(pins / f"{session}-{kind}.sha256") == (value + "\n").encode())

    @classmethod
    def local(cls, session):
        return cls(*roots(), session)

    @contextmanager
    def lock(self):
        fd = os.open(self.root, os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            require(not any(self.root.glob(".pending-*")))
            require(Journal(self.root, self.pins, self.plan.session).plan == self.plan)
            self.load()
            yield
        finally:
            os.close(fd)

    def load(self):
        self.events, self.ids = [], {}
        files = {path.name for path in self.path.iterdir()}
        files.remove("plan.json")
        require(len(files) <= 64)
        for i in range(len(files)):
            event = _record(self.path / f"{i:02d}.json", Event)
            self._accept(event)

    def _accept(self, event):
        prev = self.events[-1] if self.events else None
        require(event.plan == digest(self.plan) and event.previous == (digest(prev) if prev else None)
                and (not prev or prev.at <= event.at))
        step, name, identity = event.step, event.name, event.identity
        require((event.workload is not None) == (step == "baseline")
                and (event.inspection is not None) == (step in ("baseline", "stopped")))
        if step in ("creating", "created", "starting", "started", "removing", "removed"):
            require(name is not None and (identity is not None) == (step != "creating"))
        else:
            require(name is identity is None)
        if step == "prepare":
            require(prev is None)
        elif prev is None:
            require(False)
        elif step == "creating":
            require(prev.step in ("prepare", "created", "started") and name == ("network", *ORDER)[len(self.ids)])
            require(prev.step != "created" or prev.name == "network")
        elif step == "created":
            require(prev.step == "creating" and name == prev.name and identity not in self.ids.values())
            self.ids[name] = identity
        elif step in ("starting", "started"):
            require(name != "network" and name == prev.name and identity == self.ids[name]
                    and prev.step == ("created" if step == "starting" else "starting"))
        elif step in ("seeding", "seeded", "ready", "baseline", "stopping", "stopped"):
            expected = {"seeding": "started", "seeded": "seeding", "ready": "seeded", "baseline": "ready",
                        "stopping": "baseline", "stopped": "stopping"}
            require(prev.step == expected[step] and set(self.ids) == {*SERVICES, "network"})
            if step == "seeding":
                require(prev.name == "gateway")
            if event.inspection:
                lab = self.plan.lab(self.ids)
                event.inspection.bind(lab)
                require(prev.at <= event.inspection.start < event.inspection.end <= event.at)
                if step == "baseline":
                    sample = event.workload
                    require(event.inspection.state == "running" and event.inspection.readiness == "healthy"
                            and sample.status == 200 and sample.body_sha256 == lab.fixture
                            and sample.lab_sha256 == digest(lab)
                            and event.inspection.end <= sample.start < sample.end <= event.at)
                else:
                    require(event.inspection.stopped() and event.inspection.finished >= prev.at
                            and event.inspection.endpoint == self.events[-2].inspection.endpoint)
        elif step == "cleanup":
            require(prev and prev.step not in ("clean", "cleanup", "removing", "removed", "creating"))
        elif step == "removing":
            require(prev.step in ("cleanup", "removed") and name == next(reversed(self.ids))
                    and identity == self.ids[name])
        elif step == "removed":
            require(prev.step == "removing" and prev.name == name and identity == self.ids.pop(name))
        elif step == "clean":
            require(not self.ids and prev.step in ("cleanup", "removed"))
        self.events.append(event)

    def add(self, step, name=None, identity=None, *, inspection=None, workload=None):
        event = Event(plan=digest(self.plan), previous=digest(self.events[-1]) if self.events else None,
                      at=now(), step=step, name=name, identity=identity, inspection=inspection, workload=workload)
        self._accept(event)
        _write(self.path / f"{len(self.events)-1:02d}.json", event)


class Controller(_Engine):
    """One exclusive rootless engine. Every mutating call follows a durable obligation."""

    def __init__(self, journal):
        self.journal = journal
        super().__init__(journal.plan)

    @asynccontextmanager
    async def _phase(self, seconds):
        with self.journal.lock():
            async with asyncio.timeout(seconds):
                yield

    async def _change(self, client, method, path, expected, body=None):
        require(self._socket_id() == self.inode)
        response = await client.send(client.build_request(method, path, json=body), stream=True)
        try:
            require(response.status_code == expected)
            if expected == 201:
                data = bytearray()
                require(response.headers.get("content-encoding", "identity") == "identity")
                async for chunk in response.aiter_bytes():
                    require(len(data) + len(chunk) <= 8192)
                    data.extend(chunk)
                obj = json.loads(data, object_pairs_hook=_unique)
                require(not obj.get("Warnings"))
                return obj["Id"]
        finally:
            await response.aclose()

    async def _inventory(self, client):
        await self._attest(client)
        containers = await self._get(client, "/containers/json?all=1")
        networks = await self._get(client, "/networks")
        volumes = await self._get(client, "/volumes")
        require(not volumes.get("Volumes"))
        require({c["Id"] for c in containers} == {v for k, v in self.journal.ids.items() if k != "network"})
        require({n["Id"] for n in networks if n["Name"] not in ("bridge", "none", "host")}
                == ({self.journal.ids["network"]} if "network" in self.journal.ids else set()))
        for name, identity in self.journal.ids.items():
            if name == "network":
                obj = await self._get(client, "/networks/" + identity)
                require(obj["Id"] == identity and obj["Name"] == self.lab.project + "_lab"
                        and obj["Internal"] is True and obj["Driver"] == "bridge"
                        and obj["Labels"] == labels(self.lab, name)
                        and set(obj["Containers"]) <= set(self.journal.ids.values()))
            else:
                obj = await self._get(client, "/containers/" + identity + "/json")
                require(obj["Id"] == identity and obj["Image"] == "sha256:" + self.lab.images[name]
                        and obj["Name"] == "/" + self.lab.project + "-" + name
                        and obj["HostConfig"]["NetworkMode"] == self.lab.project + "_lab"
                        and not obj["HostConfig"].get("PortBindings")
                        and all(obj["Config"]["Labels"].get(k) == v for k, v in labels(self.lab, name).items()))
                host = obj["HostConfig"]
                require(not host.get("Privileged") and not host.get("Devices") and not host.get("VolumesFrom")
                        and not host.get("PublishAllPorts") and not host.get("CapAdd")
                        and host.get("PidMode") != "host" and host.get("IpcMode") != "host")
                expected = {"postgres": "/var/lib/postgresql/data", "tempo": "/var/tempo"}.get(name)
                require(set(host.get("Tmpfs") or {}) == ({expected} if expected else set()))
                for mount in obj["Mounts"]:
                    require((mount["Type"] == "tmpfs" and mount["Destination"] == expected)
                            or (name == "tempo" and mount["Type"] == "bind" and not mount["RW"]
                                and mount["Source"] == str(TEMPO) and mount["Destination"] == "/etc/tempo/tempo.yaml"))

    async def prepare(self):
        j = self.journal
        async with self._phase(120):
            require(self.lab.version == "c4-lab-plan-v3" and not j.events and self.lab.issued <= now() < self.lab.expires)
            require(not any(j.session.iterdir()))
            async with self._engine(self.lab) as client:
                await self._inventory(client)
                for image in sorted(set(IMAGES.values())):
                    info = await self._get(client, "/images/sha256:" + image + "/json")
                    require(info["Id"] == "sha256:" + image and info["Os"] == "linux")
                j.add("prepare")
                j.add("creating", "network")
                network = await self._change(client, "POST", "/networks/create", 201, {
                    "Name": self.lab.project + "_lab", "Driver": "bridge", "Internal": True,
                    "Labels": labels(self.lab, "network")})
                j.add("created", "network", network)
                secret = token_hex(24)
                for name in ORDER:
                    require(now() < self.lab.expires)
                    j.add("creating", name)
                    identity = await self._change(client, "POST", "/containers/create?name=" + self.lab.project
                                                  + "-" + name, 201, config(self.lab, name, secret))
                    j.add("created", name, identity)
                    await self._inventory(client)
                    obj = await self._get(client, "/containers/" + identity + "/json")
                    require(obj["State"]["Status"] == "created")
                    j.add("starting", name, identity)
                    await self._change(client, "POST", "/containers/" + identity + "/start", 204)
                    j.add("started", name, identity)
                    if name in ("postgres", "orders", "gateway", "inventory", "payments"):
                        await self._ready(client, identity)
                    else:
                        obj = await self._get(client, "/containers/" + identity + "/json")
                        require(obj["State"]["Running"] is True)
                await self._inventory(client)
                # A start acknowledgement can precede process exit. Require the actual
                # Tempo and Orders probes before seeding or publishing a ready lab.
                lab = self.lab.lab(j.ids)
                docker = _Docker(lab)
                async with asyncio.timeout(25):
                    while True:
                        try:
                            inspection = await docker.inspect(lab)
                            break
                        except TempoStarting:
                            await asyncio.sleep(0.5)
                require(inspection.state == "running" and inspection.readiness == "healthy")
                j.add("seeding")
                require(self._socket_id() == self.inode)
                _execute(["docker", "--host", self.lab.socket, "exec", "-i", j.ids["postgres"],
                          "psql", "-X", "-v", "ON_ERROR_STOP=1", "-U", "shira", "-d", "shira"], PRIVATE, 5,
                         SQL.encode())
                j.add("seeded")
                _write(j.session / "lab.json", lab)
                j.add("ready")
                return lab

    async def _ready(self, client, identity):
        async with asyncio.timeout(25):
            while True:
                obj = await self._get(client, "/containers/" + identity + "/json")
                require(obj["State"]["Running"] is True)
                status = obj["State"]["Health"]["Status"]
                if status == "healthy":
                    return
                require(status == "starting")
                await asyncio.sleep(0.5)

    def _bound_lab(self):
        from .storage import Ledger

        lab = self.lab.lab(self.journal.ids)
        require(Ledger(self.journal.root, self.journal.pins, lab.session).lab == lab)
        require(now() < lab.expires)
        return lab

    async def baseline(self):
        j = self.journal
        async with self._phase(30):
            require(j.events and j.events[-1].step == "ready")
            lab = self._bound_lab()
            docker = _Docker(lab)
            inspection = await docker.inspect(lab)
            require(inspection.state == "running" and inspection.readiness == "healthy")
            sample = await docker.workload(lab)
            j.add("baseline", inspection=inspection, workload=sample)
            return sample

    async def stop(self):
        j = self.journal
        async with self._phase(20):
            require(j.events and j.events[-1].step == "baseline" and now() - j.events[-1].at <= timedelta(minutes=2))
            lab = self._bound_lab()
            prior = j.events[-1].inspection.endpoint
            require(prior is not None)
            docker = _Docker(lab, prior=prior)
            async with self._engine(self.lab) as client:
                await self._inventory(client)
                check = await docker.inspect(lab)
                require(check.state == "running" and check.readiness == "healthy" and check.endpoint == prior
                        and now() < lab.expires)
                j.add("stopping")
                await self._change(client, "POST", "/containers/" + lab.orders.container + "/stop?t=5", 204)
                stopped = await docker.inspect(lab)
                j.add("stopped", inspection=stopped)
                return stopped

    async def cleanup(self):
        j = self.journal
        async with self._phase(75):
            require(j.events and j.events[-1].step not in ("clean", "creating", "removing"))
            async with self._engine(self.lab) as client:
                await self._inventory(client)
                if j.events[-1].step not in ("cleanup", "removed"):
                    j.add("cleanup")
                for name, identity in reversed(tuple(j.ids.items())):
                    await self._inventory(client)
                    j.add("removing", name, identity)
                    path = "/networks/" + identity if name == "network" else "/containers/" + identity + "?force=true"
                    await self._change(client, "DELETE", path, 204)
                    j.add("removed", name, identity)
                await self._inventory(client)
                j.add("clean")


def verify_stop(lab):
    """Requires the original controller's pre-fault baseline and single stop receipt."""
    journal = Journal.local(lab.session)
    journal.load()
    require(journal.events[-1].step == "stopped" and journal.plan.lab(journal.ids) == lab
            and journal.plan.version == "c4-lab-plan-v3")
    return journal.events[-1].inspection
