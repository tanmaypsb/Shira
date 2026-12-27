"""B6 host-only authority. Receipts are private audit records, never reusable credentials."""

from dataclasses import dataclass
import json
import time
from uuid import UUID

from agent.baseline.contracts import Incident
from evaluation.baseline.parity import Bridge
from evaluation.capture import run
from evaluation.capture.contracts import RequestSample, digest
from evaluation.capture.runtime import MOUNTS
from .evidence import _TAIL, _require, _retrieve, _scope


_PINS = {
    "capture": "966d5560f665e4f70266eacb732564100e8c062c3ba0c43f838347052346cb00",
    "tempo": "bed46dceaff0a2a3f10dba20a0447ff91012411d1ef4b6018e1f769ad49c8a14",
}


@dataclass(frozen=True)
class _Grant:
    sample: RequestSample
    incident: Incident
    source: str
    receipt: str
    request_sha256: str
    expires: float


class MeasuredCapture(run.Capture):
    """Only the fixed host probe can mint a grant. No public registration takes a trace ID."""

    __pending = None

    def _source(self):
        runtime = self.runtime
        owned, _ = runtime._owned()
        manifest = runtime.manifest
        _require(runtime.journal.private == self.store.private
                 and runtime.journal.record.manifest == manifest
                 and manifest.engine_id == runtime.lab.engine_id
                 and owned == manifest.resources and not manifest.cleaned)
        for key, expected in _PINS.items():
            path = MOUNTS[key][0]
            _require(path.resolve() == path and digest(path.read_bytes()) == expected)
        source = {"engine": manifest.engine_id, "socket": runtime.identity, "incident": manifest.incident_id,
                  "resources": owned, "images": manifest.images, "mounts": _PINS, "endpoint": "tempo:3200"}
        return digest(json.dumps(source, sort_keys=True).encode())

    def measured_probe(self, deadline):
        """Issue exactly one Gateway GET /orders using the existing UUID4 capture helper."""
        self.__pending = None
        source = self._source()
        sample = super().probe("gateway", deadline)
        entry = self.store.events[-1]
        _require(UUID(sample.trace_id).version == 4 and sample.status in (200, 500)
                 and entry["action"] == "get" and entry["outcome"] == "observed"
                 and entry["service"] == "gateway" and entry["request"] == sample.model_dump(mode="json")
                 and not any(e.get("request", {}).get("trace_id") == sample.trace_id
                             for e in self.store.events[:-1]))
        ref = entry["reference"]
        _require(digest((self.store.private / ref).read_bytes()) == entry["sha256"])
        healthy = sample.status == 200
        incident = Incident(incident_id=self.runtime.manifest.incident_id, method="GET", route="/orders",
                            service="gateway" if healthy else "orders", alert="review" if healthy else "http_error",
                            observed_status=None if healthy else 500, start=sample.start, end=sample.end + _TAIL)
        expires = min(deadline, time.monotonic() + 20)
        run._timeout(expires)
        self.__pending = _Grant(sample, incident, source, ref, entry["sha256"], expires)
        self.store.record("trace_registration", "observed")
        self.store.events[-1].update(version="b6-trace-grant-v1", source_sha256=source,
                                     request_reference=ref, request_sha256=entry["sha256"],
                                     incident=incident.model_dump(mode="json"), lookup_limit=4)
        return sample

    def measured_lookup(self, bridge, incident, sample, peers, start):
        grant = self.__pending
        self.__pending = None
        _require(grant is not None and grant.sample is sample and type(bridge) is Bridge
                 and bridge.runtime is self.runtime
                 and grant.incident == Incident.parse(incident) and set(peers) == {"gateway", "orders"}
                 and sample.start <= start < sample.end)
        run._timeout(grant.expires)
        _require(grant.source == self._source())
        receipt = [e for e in self.store.events if e.get("reference") == grant.receipt]
        _require(len(receipt) == 1 and receipt[0]["action"] == "get" and receipt[0]["service"] == "gateway"
                 and receipt[0]["request"] == sample.model_dump(mode="json")
                 and receipt[0]["sha256"] == grant.request_sha256
                 and grant.request_sha256 == digest((self.store.private / grant.receipt).read_bytes()))
        _scope(grant.incident, sample)
        return _retrieve(bridge, self.store, grant.incident, grant.sample, grant.expires, peers, start)
