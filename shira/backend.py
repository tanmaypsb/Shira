"""Onboarding, scoped evidence collection and deterministic symptom reporting."""

import asyncio
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx

from .adapters import Scope, defaults
from .contracts import Application, Evidence, Incident, Observation, Report
from .projects import discover, opened
from .registry import Registry
from .reviewed import permitted


class Backend:
    def __init__(self, registry: Registry, adapters=None):
        self.registry = registry
        self.adapters = adapters or defaults()

    def register(self, app: Application, *, replace=None):
        app = Application.model_validate(app)
        projects = {p["directory"]: p["languages"] for p in discover(app.root)}
        for service in app.services:
            if service.language not in projects.get(service.directory, ()):
                raise ValueError("Unrecognized project")
            if any(p.startswith(".") for p in service.directory.split("/") if p != "."):
                raise ValueError("Hidden service directory")
            for config in service.integrations:
                self.adapters.get(config)
                for item in (config.ranges or ()) + ((config.diff,) if config.diff else ()):
                    permitted(Path(app.root), service.directory, item.path)
                if config.file:
                    with opened(app.root, str(Path(service.directory) / config.file), directory=False):
                        pass
        previous = self.registry.get(replace) if replace else None
        return self.registry.save(app, previous=previous)

    async def _observe(self, scope, config):
        adapter = self.adapters.get(config)
        try:
            async with asyncio.timeout(4):
                observation = Observation.model_validate(await adapter.observe(scope, config))
                if observation.kind != adapter.kind:
                    raise ValueError("Unexpected evidence")
        except TimeoutError:
            observation = Observation(kind=adapter.kind, status="timeout")
        except (httpx.HTTPError, OSError):
            observation = Observation(kind=adapter.kind, status="unavailable")
        except (ValueError, TypeError, KeyError, IndexError, OverflowError, RecursionError):
            observation = Observation(kind=adapter.kind, status="rejected")
        return Evidence(incident=scope.incident, source=adapter.source, adapter=config.adapter,
                        recorded=datetime.now(UTC), observation=observation)

    async def collect(self, app_id, service, seconds=60, *, source=None, expected_revision=None,
                      incident=None, monitoring=False):
        if type(seconds) is not int or not 1 <= seconds <= 900:
            raise ValueError("Expected 1–900 seconds")
        record = self.registry.get(app_id)
        if expected_revision is not None and record.revision != expected_revision:
            raise ValueError("Registration changed")
        target = record.application.service(service)
        with opened(record.application.root, target.directory):
            pass
        if incident is None:
            end = datetime.now(UTC)
            incident = Incident(application=record.id, revision=record.revision, service=target.name,
                                start=end - timedelta(seconds=seconds), end=end)
        elif (incident.application, incident.revision, incident.service) != (record.id, record.revision, target.name):
            raise ValueError("Incident scope changed")
        scope = Scope(Path(record.application.root), target, incident)
        configs = [i for i in target.integrations if (source is None or self.adapters.get(i).source == source)
                   and (not monitoring or self.adapters.get(i).source not in ("git", "code"))]
        if not configs:
            raise ValueError("Source not configured")
        if monitoring:
            configs = [i.model_copy(update={"trace_details": False}) if i.adapter == "tempo" else i
                       for i in configs]
        async with asyncio.timeout(5):
            records = await asyncio.gather(*(self._observe(scope, config) for config in configs))
        if self.registry.get(app_id) != record:
            raise ValueError("Registration changed")
        return tuple(records)

    async def validate(self, app_id, service):
        """Check reachability and identity without promoting a probe to a diagnosis."""
        evidence = await self.collect(app_id, service)
        return {e.adapter: e.observation for e in evidence}

    async def investigate(self, app_id, service, seconds=60):
        evidence = await self.collect(app_id, service, seconds)
        citations = tuple(e.citation for e in evidence if e.supports_symptom())
        return Report(incident=evidence[0].incident, evidence=evidence, citations=citations,
                      outcome="symptom" if citations else "inconclusive")
