"""Immutable V2 records. Configuration is written only by the local operator."""

from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from typing import Annotated, Literal
from uuid import uuid4
import re

from pydantic import ConfigDict, Field, model_validator

from agent.contracts import Schema

Name = Annotated[str, Field(pattern=r"^[a-zA-Z][a-zA-Z0-9_-]{0,62}$")]
Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Identifier = Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]
Source = Literal["health", "metrics", "logs", "traces", "code", "git", "runtime"]
Language = Literal["python", "node"]


class Record(Schema):
    model_config = ConfigDict(frozen=True, revalidate_instances="always", allow_inf_nan=False)

    def digest(self):
        return sha256(self.model_dump_json().encode()).hexdigest()


def relative(value: str) -> str:
    if value != "." and (not re.fullmatch(r"[A-Za-z0-9_./@+-]{1,240}", value)
                         or any(p in ("", ".", "..") for p in value.split("/"))):
        raise ValueError("Invalid relative path")
    return value


class SourceRange(Record):
    path: str
    sha256: Digest
    first: int = Field(ge=1, le=65536)
    last: int = Field(ge=1, le=65536)

    @model_validator(mode="after")
    def check(self):
        relative(self.path)
        if not 0 <= self.last - self.first < 40:
            raise ValueError("Invalid approved lines")
        return self


class CommitDiff(Record):
    path: str
    before: Annotated[str, Field(pattern=r"^[0-9a-f]{40}$")]
    after: Annotated[str, Field(pattern=r"^[0-9a-f]{40}$")]
    before_sha256: Digest
    after_sha256: Digest


class Excerpt(Record):
    citation: str = Field(pattern=r"^ctx_[0-9a-f]{64}$")
    text: str = Field(min_length=1, max_length=1600)


class Integration(Record):
    adapter: Name
    ranges: tuple[SourceRange, ...] | None = Field(default=None, min_length=1, max_length=3)
    diff: CommitDiff | None = None
    trace_details: bool | None = None
    url: str | None = Field(default=None, max_length=300)
    label: Name | None = None
    file: str | None = None
    container: Digest | None = None
    pid: int | None = Field(default=None, gt=0, le=4194304)
    start_ticks: int | None = Field(default=None, gt=0)
    token_env: str | None = Field(default=None, pattern=r"^SHIRA_SOURCE_[A-Z0-9_]{1,40}_TOKEN$")


class Thresholds(Record):
    http_status: int = Field(default=500, ge=400, le=599)
    error_logs: int = Field(default=5, ge=1, le=200)
    failed_traces: int = Field(default=2, ge=1, le=20)
    slow_ms: int = Field(default=2000, ge=1, le=86400000)
    slow_traces: int = Field(default=3, ge=1, le=20)
    consecutive: int = Field(default=2, ge=1, le=20)
    cooldown_seconds: int = Field(default=300, ge=0, le=86400)


class Service(Record):
    name: Name
    directory: str = "."
    language: Language
    thresholds: Thresholds = Thresholds()
    integrations: tuple[Integration, ...] = Field(min_length=1, max_length=8)

    @model_validator(mode="after")
    def check(self):
        relative(self.directory)
        if len({i.adapter for i in self.integrations}) != len(self.integrations):
            raise ValueError("Duplicate adapter")
        return self


class Application(Record):
    name: Name
    root: str = Field(min_length=1, max_length=1024)
    services: tuple[Service, ...] = Field(min_length=1, max_length=16)

    @model_validator(mode="after")
    def check(self):
        path = Path(self.root)
        if (not path.is_absolute() or path == Path("/") or str(path) != self.root
                or ".." in path.parts or any(ord(c) < 32 for c in self.root)):
            raise ValueError("Expected absolute project directory")
        if len({s.name for s in self.services}) != len(self.services):
            raise ValueError("Duplicate service")
        return self

    def service(self, name: str) -> Service:
        for service in self.services:
            if service.name == name:
                return service
        raise ValueError("Unknown service")


class Registration(Record):
    id: Identifier
    revision: int = Field(ge=1)
    application: Application
    device: int
    inode: int


class Incident(Record):
    id: Identifier = Field(default_factory=lambda: uuid4().hex)
    application: Identifier
    revision: int = Field(ge=1)
    service: Name
    start: datetime
    end: datetime

    @model_validator(mode="after")
    def check(self):
        if (any(t.utcoffset() != timedelta(0) for t in (self.start, self.end))
                or not timedelta(0) < self.end - self.start <= timedelta(minutes=15)
                or self.end > datetime.now(UTC)):
            raise ValueError("Invalid observation window")
        return self


class Failure(Record):
    trace: Digest
    span: Digest
    dependency: Digest
    start_ns: int = Field(gt=0)
    end_ns: int = Field(gt=0)

    @model_validator(mode="after")
    def check(self):
        if self.start_ns > self.end_ns:
            raise ValueError("Invalid failure interval")
        return self


class Trace(Record):
    ref: Digest
    duration_ms: int | None = Field(ge=0, le=86400000)
    failed: bool | None
    failure: Failure | None = None

    @model_validator(mode="after")
    def check(self):
        if self.failure and (self.failed is not True or self.ref != self.failure.trace):
            raise ValueError("Invalid failed trace")
        return self


class LogGroup(Record):
    ref: Digest | None
    count: int = Field(ge=1, le=200)
    errors: int = Field(ge=0, le=200)


class Observation(Record):
    status: Literal["observed", "empty", "unavailable", "rejected", "timeout"]
    kind: Literal["http_status", "process_state", "container_state", "up", "log_count",
                  "trace_count", "source_count", "revision"]
    value: int | Literal["running", "stopped"] | str | None = None
    traces: tuple[Trace, ...] = Field(default=(), max_length=20)
    groups: tuple[LogGroup, ...] = Field(default=(), max_length=50)
    failures: tuple[Failure, ...] = Field(default=(), max_length=20)
    excerpts: tuple[Excerpt, ...] = Field(default=(), max_length=3)

    @model_validator(mode="after")
    def check(self):
        if self.excerpts and (self.kind not in ("source_count", "revision") or self.status != "observed"):
            raise ValueError("Unexpected excerpts")
        if self.failures and (self.kind != "log_count" or self.status != "observed"
                              or any(f.trace not in {g.ref for g in self.groups if g.errors}
                                     for f in self.failures)):
            raise ValueError("Invalid log evidence")
        if self.traces and (self.kind != "trace_count" or len(self.traces) != self.value
                            or len({t.ref for t in self.traces}) != len(self.traces)):
            raise ValueError("Invalid trace set")
        if self.groups and (self.kind != "log_count" or sum(g.count for g in self.groups) != self.value
                            or any(g.errors > g.count for g in self.groups)
                            or len({g.ref for g in self.groups}) != len(self.groups)):
            raise ValueError("Invalid log groups")
        if self.status != "observed":
            if self.value is not None:
                raise ValueError("Unexpected observation")
        elif self.kind == "revision":
            if not isinstance(self.value, str) or not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", self.value):
                raise ValueError("Invalid revision")
        elif self.kind.endswith("_state"):
            if self.value not in ("running", "stopped"):
                raise ValueError("Invalid state")
        elif (type(self.value) is not int or not 0 <= self.value <= 1000
              or self.kind == "http_status" and not 100 <= self.value <= 599
              or self.kind == "up" and self.value > 1):
            raise ValueError("Invalid measurement")
        return self


class Evidence(Record):
    incident: Incident
    source: Source
    adapter: Name
    recorded: datetime
    observation: Observation

    @model_validator(mode="after")
    def check(self):
        failures = list(self.observation.failures) + [t.failure for t in self.observation.traces if t.failure]
        if any(not self.incident.start.timestamp() * 1e9 <= f.start_ns <= f.end_ns <= self.incident.end.timestamp() * 1e9
               for f in failures):
            raise ValueError("Out-of-window failure")
        if self.recorded.utcoffset() != timedelta(0) or self.recorded < self.incident.end:
            raise ValueError("Invalid recording time")
        if self.observation.kind not in {
            "health": {"http_status"}, "runtime": {"process_state", "container_state"},
            "metrics": {"up"}, "logs": {"log_count"}, "traces": {"trace_count"},
            "code": {"source_count"}, "git": {"revision"},
        }[self.source]:
            raise ValueError("Invalid evidence source")
        return self

    @property
    def citation(self):
        return "ev_" + self.digest()

    def supports_symptom(self):
        obs = self.observation
        return obs.status == "observed" and (
            obs.value == "stopped" or obs.kind == "http_status" and obs.value >= 400)


class Report(Record):
    version: Literal["shira-investigation-v2"] = "shira-investigation-v2"
    incident: Incident
    evidence: tuple[Evidence, ...] = Field(min_length=1, max_length=8)
    outcome: Literal["symptom", "inconclusive"]
    citations: tuple[str, ...]
    cause: None = None

    @model_validator(mode="after")
    def check(self):
        if (any(e.incident != self.incident for e in self.evidence)
                or len({e.adapter for e in self.evidence}) != len(self.evidence)):
            raise ValueError("Inconsistent scope")
        supported = tuple(e.citation for e in self.evidence if e.supports_symptom())
        if self.citations != supported or self.outcome != ("symptom" if supported else "inconclusive"):
            raise ValueError("Unsupported conclusion")
        return self
