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


class Integration(Record):
    adapter: Name
    url: str | None = Field(default=None, max_length=300)
    label: Name | None = None
    file: str | None = None
    container: Digest | None = None
    pid: int | None = Field(default=None, gt=0, le=4194304)
    start_ticks: int | None = Field(default=None, gt=0)
    token_env: str | None = Field(default=None, pattern=r"^SHIRA_SOURCE_[A-Z0-9_]{1,40}_TOKEN$")


class Service(Record):
    name: Name
    directory: str = "."
    language: Language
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


class Observation(Record):
    status: Literal["observed", "empty", "unavailable", "rejected", "timeout"]
    kind: Literal["http_status", "process_state", "container_state", "up", "log_count",
                  "trace_count", "source_count", "revision"]
    value: int | Literal["running", "stopped"] | str | None = None

    @model_validator(mode="after")
    def check(self):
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
