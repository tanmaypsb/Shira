"""C4 host evidence. Only the typed projection crosses the investigator boundary."""

from datetime import datetime, timedelta
from hashlib import sha256
import json
from ipaddress import IPv4Address, IPv4Network
from types import SimpleNamespace
from typing import Literal
from uuid import uuid4

from pydantic import AwareDatetime, Field, model_validator

from agent.baseline.contracts import BoundaryError, Digest, EvidenceId, IncidentId, Record, Window
from agent.causal.contracts import new_id
from agent.contracts import _unique
from agent.operational_evidence import Collection, _ACCESS, _operational_trace, _view
from evaluation.capture.contracts import CaptureError
from evaluation.capture.sources import timestamp
from evaluation.causal import evidence as trace_checks

ACTION = "start_stopped_orders_container"
FAMILY = "orders_process_unavailable"
PEERS = ("postgres", "gateway", "inventory", "payments")
SERVICES = (*PEERS, "orders", "tempo", "probe")
EMPTY_ORDERS = sha256(b"[]").hexdigest()
FIXTURE = (
    dict(order_id="00000000-0000-4000-8000-000000000001", product_name="synthetic-a",
         quantity=2, unit_price=1.25, total_price=2.5, status="created", created_at="2026-01-01T00:00:00Z"),
    dict(order_id="00000000-0000-4000-8000-000000000002", product_name="synthetic-b",
         quantity=3, unit_price=2.50, total_price=7.5, status="created", created_at="2026-01-02T00:00:00Z"),
)


def fixture_digest(body):
    """Normalize only JSON formatting and list order. Preserve every field and value."""
    rows = json.loads(body, object_pairs_hook=_unique)
    require(type(rows) is list and len(rows) <= 2)
    ordered = sorted(rows, key=lambda row: row["order_id"])
    return sha256(json.dumps(ordered, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def canonical(record: Record) -> bytes:
    return json.dumps(record.model_dump(mode="json"), sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode()


def digest(record: Record) -> str:
    return sha256(canonical(record)).hexdigest()


def require(condition):
    if not condition:
        raise BoundaryError("C4 contract rejected")


ORDERS_DIGEST = fixture_digest(json.dumps(FIXTURE))


def utc(value: datetime):
    require(isinstance(value, datetime) and value.utcoffset() == timedelta(0))


class Resource(Record):
    container: Digest
    image: Digest


class Lab(Record):
    version: Literal["c4-isolated-lab-v1", "c4-isolated-lab-v2", "c4-isolated-lab-v3"] = "c4-isolated-lab-v1"
    mode: Literal["owner_authorized_isolated_recovery"]
    session: IncidentId
    engine: str = Field(pattern=r"^[A-Za-z0-9:-]{12,128}$")
    production_engine: str = Field(pattern=r"^[A-Za-z0-9:-]{12,128}$")
    socket: str = Field(pattern=r"^unix:///run/user/[0-9]+/shira-c4-[a-f0-9]{32}\.sock$")
    network: Digest
    orders: Resource
    postgres: Resource
    gateway: Resource
    inventory: Resource
    payments: Resource
    tempo: Resource
    probe: Resource
    fixture: Digest
    issued: AwareDatetime
    expires: AwareDatetime

    @property
    def project(self):
        return "shira-c4-" + self.session

    @model_validator(mode="after")
    def check(self):
        utc(self.issued)
        utc(self.expires)
        require(self.engine != self.production_engine and self.socket.endswith("/" + self.project + ".sock"))
        require(timedelta(0) < self.expires - self.issued <= timedelta(hours=1))
        require(len({getattr(self, name).container for name in SERVICES}) == len(SERVICES))
        require(self.fixture in (EMPTY_ORDERS, ORDERS_DIGEST))
        return self


class Endpoint(Record):
    """A verified Orders endpoint on this lab's private bridge, never a model input."""
    lab_sha256: Digest
    target: Resource
    network: Digest
    endpoint_id: Digest
    address: str
    subnet: str
    service: Literal["orders"] = "orders"
    port: Literal[8000] = 8000
    route: Literal["/health"] = "/health"

    @model_validator(mode="after")
    def check(self):
        address = IPv4Address(self.address)
        subnet = IPv4Network(self.subnet)
        require(str(address) == self.address and str(subnet) == self.subnet
                and any(subnet.subnet_of(IPv4Network(block)) for block in
                        ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16"))
                and address in subnet and address not in (subnet.network_address, subnet.broadcast_address))
        return self

    def bind(self, lab):
        require((self.lab_sha256, self.target, self.network) == (digest(lab), lab.orders, lab.network))


REMOVED = ("removed_endpoint_timeout", "removed_endpoint_unreachable")


class Inspection(Window):
    """One trusted host inspection, including direct readiness and peer checks."""
    lab_sha256: Digest
    target: Resource
    network: Digest
    state: Literal["exited", "running"]
    readiness: Literal["connection_refused", "name_unavailable", "removed_endpoint_timeout",
                       "removed_endpoint_unreachable", "healthy", "failed"]
    endpoint: Endpoint | None = Field(default=None, exclude_if=lambda value: value is None)
    healthy: tuple[Literal["postgres", "gateway", "inventory", "payments"], ...]
    administration: Literal["unexpected", "disabled", "unknown"]
    finished: AwareDatetime

    @model_validator(mode="after")
    def check(self):
        utc(self.finished)
        require(self.finished <= self.start and self.end - self.start <= timedelta(seconds=10))
        require(self.healthy == PEERS and self.administration == "unexpected")
        if self.endpoint:
            require((self.endpoint.lab_sha256, self.endpoint.target, self.endpoint.network)
                    == (self.lab_sha256, self.target, self.network))
            if self.state == "exited":
                require(self.readiness in ("connection_refused", *REMOVED))
            else:
                require(self.readiness in ("healthy", "failed", "connection_refused"))
        else:
            require(self.readiness not in REMOVED)
        return self

    def bind(self, lab):
        require((self.lab_sha256, self.target, self.network) == (digest(lab), lab.orders, lab.network))
        require((self.endpoint is not None) == (lab.version != "c4-isolated-lab-v1"))
        require(self.readiness != "removed_endpoint_unreachable" or lab.version == "c4-isolated-lab-v3")

    def stopped(self):
        return self.state == "exited" and self.readiness in (
            "connection_refused", "name_unavailable", *REMOVED)

    def same_stop(self, other):
        """Transport outcomes may vary only on the same verified, removed endpoint."""
        return (self.stopped() and other.stopped() and self.finished == other.finished
                and self.endpoint == other.endpoint and self.lab_sha256 == other.lab_sha256
                and self.target == other.target and self.network == other.network
                and (self.readiness == other.readiness or
                     self.readiness in REMOVED and other.readiness in REMOVED))


class Workload(Window):
    """Normalized measurements from a single host-issued GET, not a model assertion."""
    lab_sha256: Digest
    status: Literal[502, 200]
    trace: str = Field(pattern=r"^[a-f0-9]{32}$")
    access: AwareDatetime
    client_start: AwareDatetime
    client_end: AwareDatetime
    upstream: Literal["http://orders:8000/orders"]
    client_result: Literal["connection_error", "read_ok"]
    body_sha256: Digest
    http_ref: EvidenceId
    client_ref: EvidenceId

    @model_validator(mode="after")
    def check(self):
        for value in (self.access, self.client_start, self.client_end):
            utc(value)
        require(self.trace != "0" * 32 and self.http_ref != self.client_ref)
        require(self.start <= self.client_start < self.client_end <= self.end
                and self.client_end <= self.access < self.end + timedelta(milliseconds=500))
        require((self.status, self.client_result) in ((502, "connection_error"), (200, "read_ok")))
        return self


def workload(*, lab, scope, status, body, trace_json, access_rows, discovered_id):
    """The trusted collector supplies the measured status/body and its sole discovered trace."""
    try:
        require((scope.service, scope.method, scope.route) == ("gateway", "GET", "/orders")
                and lab.issued <= scope.start < scope.end <= lab.expires
                and scope.end - scope.start <= timedelta(seconds=45))
        require(type(body) is bytes and len(body) <= 16384 and len(trace_json) <= 1_048_576)
        trace = _operational_trace(json.loads(trace_json, object_pairs_hook=_unique))
        trace["trace_id"] = discovered_id
        spans = trace_checks._spans(trace, SimpleNamespace(trace_id=discovered_id, start=scope.start,
                                                            end=scope.end), scope.end)
        ((server_id, server),) = [(k, s) for k, s in spans.items()
                                  if s[0] == "gateway" and s[1] in (2, "SPAN_KIND_SERVER")]
        client, = (s for s in spans.values() if s[1] in (3, "SPAN_KIND_CLIENT"))
        require(client[0] == "gateway" and client[2] == server_id and server[2] not in spans
                and server[3] <= client[3] < client[4] <= server[4])
        attrs = client[5]
        urls = [attrs[k]["stringValue"] for k in ("http.url", "url.full") if k in attrs]
        require(urls and all(u == "http://orders:8000/orders" for u in urls))
        trace_checks._http(server[5], "gateway", status, server=True)
        row, = access_rows
        require(len(row["line"]) <= 512)
        match = _ACCESS.fullmatch(row["line"])
        access = timestamp(int(row["timestamp_ns"]))
        require(match and match[1] == trace_checks._peers(spans)["gateway"]
                and int(match[2]) == status and access <= scope.end)
        if status == 502:
            # The same real trace cannot enter the C1 investigator. Its missing
            # Orders server span must stop collection before model inference.
            limited = Collection(scope)
            require(_view(limited, trace, server[3], access_rows, None) is None
                    and limited.gap == "http_chain")
            trace_checks._http(attrs, "orders", 502, server=False, allow_missing_status=True)
            require(not {"http.response.status_code", "http.status_code"} & attrs.keys())
            require(client[6]["status"]["code"] in (2, "STATUS_CODE_ERROR")
                    and type(client[6]["status"]["code"]) in (str, int))
            errors = []
            if "error.type" in attrs:
                errors.append(attrs["error.type"]["stringValue"])
            for event in client[6].get("events", []):
                require(event["name"] == "exception" and client[3] <=
                        timestamp(int(event["timeUnixNano"])) <= client[4])
                errors.append(trace_checks._attributes(event)["exception.type"]["stringValue"])
            require(errors and all(error in ("httpx.ConnectError", "ConnectError") for error in errors))
            for sid, span in spans.items():
                if sid not in (server_id,):
                    require(span is client or (span[0] == "gateway" and span[2] == server_id
                            and span[1] in (1, "SPAN_KIND_INTERNAL") and
                            span[5]["asgi.event.type"]["stringValue"] in
                            ("http.request", "http.response.start", "http.response.body")))
                    for key in ("http.response.status_code", "http.status_code"):
                        if key in span[5]:
                            require(int(span[5][key]["intValue"]) == 502)
            result = "connection_error"
        else:
            require(status == 200 and _view(Collection(scope), trace, server[3], access_rows, None))
            result = "read_ok"
        return Workload(lab_sha256=digest(lab), start=server[3], end=server[4], status=status,
                        trace=discovered_id, access=access,
                        client_start=client[3], client_end=client[4], upstream=urls[0], client_result=result,
                        body_sha256=fixture_digest(body) if status == 200 else sha256(body).hexdigest(),
                        http_ref=new_id(), client_ref=new_id())
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError, RecursionError, CaptureError):
        raise BoundaryError("Invalid C4 workload") from None


class Outage(Window):
    version: Literal["c4-outage-v1", "c4-outage-v2", "c4-outage-v3"] = "c4-outage-v1"
    incident: IncidentId
    lab: Lab
    request: Workload
    inspection: Inspection
    readiness_ref: EvidenceId
    state_ref: EvidenceId

    @model_validator(mode="after")
    def check(self):
        lab, request, inspection = self.lab, self.request, self.inspection
        inspection.bind(lab)
        require(self.version == lab.version.replace("c4-isolated-lab-", "c4-outage-"))
        require(lab.issued <= self.start <= request.start and self.end <= lab.expires
                and self.end - self.start <= timedelta(seconds=45))
        require(request.lab_sha256 == digest(lab) and request.status == 502 and inspection.finished <= request.start
                and max(request.access, request.end) <= inspection.start <= inspection.end <= self.end)
        require(inspection.stopped())
        require(len({request.http_ref, request.client_ref, self.readiness_ref, self.state_ref}) == 4)
        return self


def observe(lab, scope, request, inspection):
    version = lab.version.replace("c4-isolated-lab-", "c4-outage-")
    return Outage(version=version, lab=lab, incident=uuid4().hex, start=scope.start, end=scope.end,
                  request=request, inspection=inspection, readiness_ref=new_id(), state_ref=new_id())
