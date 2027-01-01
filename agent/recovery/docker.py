"""Private C4 lab adapter. The only write is an exact-ID Engine start."""

import asyncio
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from ipaddress import IPv4Interface, IPv4Network
import json
from pathlib import Path
from uuid import uuid4

import httpx

from agent.baseline.collection import _ns
from agent.baseline.contracts import BoundaryError, Incident
from agent.contracts import _unique
from evaluation.capture.runtime import _socket, _execute
from evaluation.capture.sources import timestamp
from .evidence import PEERS, SERVICES, Endpoint, Inspection, digest, require, workload
from .storage import Ledger, _write
from .workflow import IdentityChanged

PROBE = Path(__file__).with_name("probe.py")
PROBE_SHA = sha256(PROBE.read_bytes()).hexdigest()


class TempoStarting(BoundaryError):
    """The process is running but its readiness endpoint still returns 503."""


def _now():
    return datetime.now(UTC)


async def _read(client, url, *, limit=262144):
    async with client.stream("GET", url) as response:
        require(response.headers.get("content-encoding", "identity") == "identity")
        data = bytearray()
        async for chunk in response.aiter_bytes():
            require(len(data) + len(chunk) <= limit)
            data.extend(chunk)
        return response.status_code, bytes(data)


def _identity(lab, name, obj):
    resource = getattr(lab, name)
    host, config = obj["HostConfig"], obj["Config"]
    labels = config["Labels"]
    network = lab.project + "_lab"
    networks = obj["NetworkSettings"]["Networks"]
    if not (obj["Id"] == resource.container and obj["Image"] == "sha256:" + resource.image
            and labels["com.docker.compose.project"] == lab.project
            and labels["com.docker.compose.service"] == name and labels["shira.c4.session"] == lab.session
            and labels["shira.c4.administration"] == "enabled"
            and host["NetworkMode"] == network and set(networks) == {network}
            and networks[network]["NetworkID"] == lab.network
            and name in networks[network]["Aliases"]):
        raise IdentityChanged("Lab binding changed")
    require(not host.get("PortBindings") and not host["Privileged"]
            and not host.get("Devices") and not host.get("PublishAllPorts") and not host.get("CapAdd")
            and not host.get("VolumesFrom") and not host.get("SecurityOpt")
            and host.get("RestartPolicy", {}).get("Name") in ("", "no", None)
            and host.get("PidMode") != "host" and host.get("IpcMode") != "host")
    if name in ("orders", "probe", "gateway", "inventory", "payments"):
        require(not obj["Mounts"] and not host.get("Binds") and not host.get("Tmpfs"))
    state = obj["State"]
    require(not state["Paused"] and not state["Restarting"] and not state["Dead"])
    if name != "orders":
        require(state["Running"] is True and state["Status"] == "running")
        if name in PEERS:
            require(state["Health"]["Status"] == "healthy")
    return state


class _Engine:
    """Common socket and engine identity checks for the isolated controller and executor."""

    def __init__(self, lab):
        self.lab = lab
        self.socket = _socket(lab.socket)
        self.inode = self._socket_id()

    def _socket_id(self):
        info = _socket(self.lab.socket).lstat()
        return info.st_dev, info.st_ino

    def _engine(self, lab):
        require(lab == self.lab and self._socket_id() == self.inode)
        transport = httpx.AsyncHTTPTransport(uds=str(self.socket), retries=0, trust_env=False)
        return httpx.AsyncClient(base_url="http://localhost", transport=transport, trust_env=False,
                                 follow_redirects=False, timeout=3, headers={"Accept-Encoding": "identity"})

    async def _get(self, client, path):
        require(self._socket_id() == self.inode)
        status, data = await _read(client, path, limit=1048576)
        require(status == 200)
        return json.loads(data, object_pairs_hook=_unique)

    async def _attest(self, client):
        info = await self._get(client, "/info")
        require(info["ID"] == self.lab.engine and info["ID"] != self.lab.production_engine
                and info["OSType"] == "linux" and any("name=rootless" in opt.split(",")
                                                      for opt in info["SecurityOptions"]))


def _endpoint(lab, network, objects, prior):
    """Match Docker's network membership to each container's independently inspected endpoint."""
    require(network["Id"] == lab.network and network["Internal"] is True
            and network["Name"] == lab.project + "_lab" and set(objects) == set(SERVICES))
    subnet, = (IPv4Network(cfg["Subnet"]) for cfg in network["IPAM"]["Config"] if ":" not in cfg["Subnet"])
    members = network["Containers"]
    require(set(members) == {getattr(lab, name).container for name, obj in objects.items()
                             if obj["State"]["Running"]})
    ips, endpoints = set(), set()
    target = None
    for name, obj in objects.items():
        container = getattr(lab, name).container
        info = obj["NetworkSettings"]["Networks"][lab.project + "_lab"]
        require(obj["Id"] == container and obj["Image"] == "sha256:" + getattr(lab, name).image
                and info["NetworkID"] == lab.network and name in info["Aliases"])
        if name != "orders":
            require("orders" not in info["Aliases"])
        if not obj["State"]["Running"]:
            require(name == "orders" and obj["State"]["Status"] == "exited"
                    and container not in members and not info["IPAddress"] and not info["EndpointID"])
            continue
        member = members[container]
        ip = IPv4Interface(member["IPv4Address"])
        endpoint = member["EndpointID"]
        require(obj["State"]["Status"] == "running" and ip.network == subnet and str(ip.ip) == info["IPAddress"]
                and endpoint == info["EndpointID"] and endpoint and endpoint not in endpoints
                and str(ip.ip) not in ips and member["Name"] == lab.project + "-" + name)
        ips.add(str(ip.ip))
        endpoints.add(endpoint)
        if name == "orders":
            target = Endpoint(lab_sha256=digest(lab), target=lab.orders, network=lab.network,
                              endpoint_id=endpoint, address=str(ip.ip), subnet=str(subnet))
    if target is not None:
        return target
    prior = Endpoint.parse(prior)
    prior.bind(lab)
    require(prior.subnet == str(subnet) and prior.address not in ips and prior.endpoint_id not in endpoints)
    return prior


class _Docker(_Engine):
    """Constructed for a canonical owner session by Workflow.local."""

    def __init__(self, lab, *, prior=None):
        super().__init__(lab)
        self.prior = prior

    async def inspect(self, lab):
        start = _now()
        require(lab.version == "c4-isolated-lab-v3")
        async with self._engine(lab) as client:
            await self._attest(client)
            network = await self._get(client, "/networks/" + lab.network)
            require(network["Id"] == lab.network and network["Name"] == lab.project + "_lab"
                    and network["Labels"]["com.docker.compose.project"] == lab.project
                    and network["Labels"]["shira.c4.session"] == lab.session
                    and network["Driver"] == "bridge" and network["Internal"] is True)
            members = set(network["Containers"])
            require({getattr(lab, name).container for name in SERVICES if name != "orders"} <= members
                    <= {getattr(lab, name).container for name in SERVICES})
            objects = {}
            for name in SERVICES:
                obj = await self._get(client, "/containers/" + getattr(lab, name).container + "/json")
                objects[name] = obj
                state = _identity(lab, name, obj)
                if name == "orders":
                    orders = state
            require(orders["Status"] in ("running", "exited")
                    and orders["Running"] is (orders["Status"] == "running"))
            require(not orders["Running"] or lab.orders.container in members)
            endpoint = _endpoint(lab, network, objects, self.prior)
        tempo = self._probe("tempo")["status"]
        if tempo == 503:
            raise TempoStarting("Tempo is not ready")
        require(tempo == 200)
        ready = self._probe("orders", endpoint=endpoint)
        if "failure" in ready:
            require(set(ready) == {"failure"} and ready["failure"] in (
                "connection_refused", "connect_timeout", "host_unreachable"))
            readiness = ready["failure"]
            if readiness in ("connect_timeout", "host_unreachable"):
                require(orders["Status"] == "exited")
                readiness = ("removed_endpoint_timeout" if readiness == "connect_timeout"
                             else "removed_endpoint_unreachable")
        else:
            require(orders["Status"] == "running")
            readiness = "healthy" if ready["status"] == 200 and json.loads(
                ready["body"], object_pairs_hook=_unique) == {"service": "orders", "status": "healthy"} else "failed"
        finished = datetime.fromisoformat(orders["FinishedAt"].replace("Z", "+00:00"))
        return Inspection(start=start, end=_now(), lab_sha256=digest(self.lab), target=lab.orders,
                          network=lab.network, state=orders["Status"], finished=finished,
                          readiness=readiness, endpoint=endpoint, healthy=PEERS, administration="unexpected")

    def _probe(self, action, trace_id=None, *, endpoint=None):
        require(self._socket_id() == self.inode and PROBE.resolve() == PROBE)
        require(action in ("tempo", "orders", "gateway", "trace"))
        script = PROBE.read_bytes()
        require(sha256(script).hexdigest() == PROBE_SHA)
        require((action == "orders") == (endpoint is not None))
        if endpoint:
            endpoint.bind(self.lab)
        data = json.dumps({"action": action, "trace_id": trace_id,
                           "address": endpoint.address if endpoint else None}).encode()
        raw = _execute(["docker", "--host", self.lab.socket, "exec", "-i", self.lab.probe.container,
                        "python", "-IB", "-c", script.decode()],
                       {"PATH": "/usr/bin:/bin", "HOME": str(Path.home())}, 5, data)
        return json.loads(raw, object_pairs_hook=_unique)

    def _access(self, start, end):
        require(self._socket_id() == self.inode)
        raw = _execute(["docker", "--host", self.lab.socket, "logs", "--timestamps",
                        "--since", start.isoformat(), "--until", end.isoformat(), self.lab.gateway.container],
                       {"PATH": "/usr/bin:/bin", "HOME": str(Path.home())}, 4, logs=True)
        rows = []
        for line in raw.decode().splitlines():
            if "GET /orders " in line:
                stamp, event = line.split(" ", 1)
                rows.append({"timestamp_ns": str(_ns(datetime.fromisoformat(stamp))), "line": event})
        return rows

    async def _start(self, flow, check, dispatch):
        """Recheck the durable claim and consume a separate exclusive wire permit."""
        lab = self.lab
        owner = Ledger.local(lab.session)
        require(flow.ledger.root == owner.root and flow.ledger.pins == owner.pins and owner.lab == lab)
        case, approval, entries = flow._load()
        require(entries[-1] == dispatch and dispatch.state == "dispatching" and case.proposal.lab == lab
                and dispatch.backend == "isolated_docker" and flow.backend is self)
        owner.pin("approval", digest(approval))
        check = Inspection.parse(check)
        check.bind(lab)
        require(check.same_stop(case.evidence.inspection)
                and entries[-2].at <= check.start < check.end <= dispatch.at)
        _write(owner.root / ("wire-" + lab.orders.container + ".json"), dispatch)
        async with self._engine(lab) as client:
            now = _now()
            require(dispatch.at <= now < approval.expires and now - check.end <= timedelta(seconds=2))
            response = await client.send(client.build_request(
                "POST", "/containers/" + lab.orders.container + "/start"), stream=True)
            try:
                return response.status_code == 204
            finally:
                await response.aclose()

    async def workload(self, lab):
        """Bind the exact host-issued GET to a fresh trace and a single scoped access row."""
        require(lab == self.lab)
        start = _now()
        trace_id = uuid4().hex
        result = self._probe("gateway", trace_id)
        status, body = result["status"], result["body"].encode()
        require(start <= timestamp(result["start"]) < timestamp(result["end"]) <= _now())
        if status not in (200, 502):
            return None
        # Read only the same trace after export. Never repeat the measured GET.
        await asyncio.sleep(6)
        trace = self._probe("trace", trace_id)
        require(trace["status"] == 200)
        scope = Incident(incident_id=uuid4().hex, start=start, end=_now(), service="gateway",
                         alert="review", method="GET", route="/orders")
        require(scope.end - start <= timedelta(seconds=20))
        return workload(lab=lab, scope=scope, status=status, body=body, trace_json=trace["body"],
                        discovered_id=trace_id, access_rows=self._access(start, scope.end))
