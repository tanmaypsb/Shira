"""Single-call C4 investigation. Only pinned isolated lab sessions can use its results."""

import asyncio
import json
from pathlib import Path
import subprocess
from time import monotonic
from typing import Literal

from pydantic import Field, model_validator

from agent.baseline.contracts import BoundaryError, Digest, IncidentId, Record
from agent.baseline.investigator import _command
from agent.budget import Budget, estimate
from agent.causal.investigator import SETTINGS, validate_usage
from agent.contracts import LLMError, Usage, _unique
from agent.llm import LLM
from agent.offline import MockProvider, ReplayProvider, fingerprint
from .evidence import Outage, digest, require
from .worker import Answer, Projection


def project(evidence):
    evidence = Outage.parse(evidence)
    return Projection(http_ref=evidence.request.http_ref, client_ref=evidence.request.client_ref,
                      readiness_ref=evidence.readiness_ref, state_ref=evidence.state_ref,
                      readiness=evidence.inspection.readiness)


def _isolated(projection, request, deadline):
    path = Path(__file__).with_name("worker.py")
    require(path.resolve() == path)
    command = _command()[:-1]
    command[1:1] = ["--ro-bind", str(path), "/app/agent/recovery/worker.py"]
    command.append("import sys;sys.path[:0]=['/app','/packages'];from agent.recovery.worker import worker;worker()")
    remaining = deadline - monotonic()
    if remaining <= 0:
        raise TimeoutError
    result = subprocess.run(command, input=projection.model_dump_json().encode(), env={},
                            stderr=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            timeout=min(5, remaining), check=True)
    require(len(result.stdout) <= 65536 and
            json.loads(result.stdout, object_pairs_hook=_unique) == request.payload())


class Investigation(Record):
    version: Literal["c4-investigation-v1", "c5-investigation-v1"] = "c4-investigation-v1"
    incident: IncidentId
    evidence_sha256: Digest
    request_sha256: Digest
    projection: Projection
    provider: Literal["mock", "replay", "groq"]
    attempts: Literal[1]
    wire_sends: Literal[0, 1]
    isolation: Literal["verified"]
    usage: Usage
    charged: int = Field(gt=0, le=16096)
    answer: Answer

    @model_validator(mode="after")
    def check(self):
        live = self.version == "c5-investigation-v1"
        require((self.provider == "groq") == live and self.wire_sends == int(live))
        if live:
            require(self.usage.prompt and self.usage.completion and self.usage.total
                    and self.usage.completion <= SETTINGS.max_completion_tokens)
        require(self.projection.accepts(self.answer))
        request = self.projection.request()
        require(fingerprint(request) == self.request_sha256)
        validate_usage(self.usage)
        budget = Budget(SETTINGS)
        require(budget.reconcile(budget.reserve(request), self.usage) == self.charged)
        return self

    def bind(self, evidence):
        require(self.incident == evidence.incident and self.evidence_sha256 == digest(evidence)
                and self.projection == project(evidence))
        if self.provider == "groq":
            require(evidence.version == "c4-outage-v3")


async def investigate(evidence, provider):
    """Return validated reports only. A failed call cannot supply a proposal input."""
    require(type(provider) in (MockProvider, ReplayProvider))
    return await _investigate(evidence, provider)


async def _investigate(evidence, provider):
    evidence = Outage.parse(evidence)
    projection = project(evidence)
    request = projection.request()
    require(estimate(request) <= 12000)
    deadline = monotonic() + SETTINGS.timeout_seconds
    session = LLM(provider, SETTINGS)
    try:
        _isolated(projection, request, deadline)
        remaining = deadline - monotonic()
        require(remaining > 0)
        async with asyncio.timeout(remaining):
            response = await session.complete(request)
        require(monotonic() < deadline)
        live = provider.name == "groq"
        return Investigation(version="c5-investigation-v1" if live else "c4-investigation-v1",
                             incident=evidence.incident, evidence_sha256=digest(evidence),
                             request_sha256=fingerprint(request), projection=projection, provider=provider.name,
                             attempts=response.attempts, wire_sends=provider.wire_sends if live else 0,
                             isolation="verified",
                             usage=response.usage, charged=session.budget.totals.charged, answer=response.content)
    except (LLMError, ValueError, OSError, subprocess.SubprocessError, TimeoutError, RecursionError):
        raise BoundaryError("C4 investigation rejected") from None
