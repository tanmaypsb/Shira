"""Deterministic monitoring and durable incident lifecycle. No model calls on normal polls."""

import asyncio
import fcntl
import os
import stat
from typing import Literal

from pydantic import Field, model_validator

from .contracts import Evidence, Incident, Record, Thresholds
from .registry import database

Signal = Literal["http_error", "stopped", "scrape_down", "log_errors", "failed_traces", "slow_traces"]


def signals(evidence, policy):
    found = set()
    for row in evidence:
        obs = row.observation
        if obs.status != "observed":
            continue
        if obs.kind == "http_status" and obs.value >= policy.http_status:
            found.add("http_error")
        if obs.value == "stopped":
            found.add("stopped")
        if obs.kind == "up" and obs.value == 0:
            found.add("scrape_down")
        if sum(g.errors for g in obs.groups) >= policy.error_logs:
            found.add("log_errors")
        if sum(t.failed is True for t in obs.traces) >= policy.failed_traces:
            found.add("failed_traces")
        if sum((t.duration_ms or 0) >= policy.slow_ms for t in obs.traces) >= policy.slow_traces:
            found.add("slow_traces")
    return tuple(sorted(found))


class Detection(Record):
    incident: Incident
    policy: Thresholds
    evidence: tuple[Evidence, ...] = Field(min_length=1, max_length=8)
    signals: tuple[Signal, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def check(self):
        if (any(e.incident != self.incident for e in self.evidence)
                or len({e.adapter for e in self.evidence}) != len(self.evidence)
                or signals(self.evidence, self.policy) != self.signals):
            raise ValueError("Invalid detection")
        return self


class Incidents:
    def __init__(self, registry):
        self.registry = registry
        self.path = registry.directory / "incidents.sqlite3"
        self._claim = None
        with database(self.path, write=True) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS polls(
                scope TEXT PRIMARY KEY, observed REAL, streak INTEGER, active TEXT, last_alert REAL)""")
            db.execute("""CREATE TABLE IF NOT EXISTS incidents(
                id TEXT PRIMARY KEY, scope TEXT, detected REAL, detection TEXT, state TEXT, report TEXT)""")
            db.execute("CREATE UNIQUE INDEX IF NOT EXISTS single_run ON incidents(state) WHERE state='running'")
        # A dead process releases its lock. Preserve the failed outcome and never replay the call.
        try:
            fd = self._lock()
        except BlockingIOError:
            return
        try:
            with database(self.path, write=True) as db:
                db.execute("UPDATE incidents SET state='interrupted' WHERE state='running'")
        finally:
            os.close(fd)

    def _lock(self):
        fd = os.open(self.path.with_suffix(".lock"), os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
        try:
            info = os.fstat(fd)
            if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                    or info.st_nlink != 1 or info.st_mode & 0o077):
                raise ValueError("Unsafe investigation lock")
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return fd
        except BaseException:
            os.close(fd)
            raise

    def record(self, evidence):
        incident = evidence[0].incident
        record = self.registry.get(incident.application)
        service = record.application.service(incident.service)
        if incident.revision != record.revision or any(e.incident != incident for e in evidence):
            raise ValueError("Stale observation")
        scope = f"{record.id}:{record.revision}:{service.name}"
        policy = service.thresholds
        found = signals(evidence, policy)
        now = incident.end.timestamp()
        with database(self.path, write=True) as db:
            prior = db.execute("SELECT observed,streak,active,last_alert FROM polls WHERE scope=?",
                               (scope,)).fetchone()
            stamp, streak, active, last = prior or (0, 0, None, None)
            if now <= stamp:
                return None
            detected = None
            if found:
                streak = min(streak + 1, policy.consecutive)
                if not active and streak >= policy.consecutive and (last is None or now - last >= policy.cooldown_seconds):
                    detected = Detection(incident=incident, evidence=evidence, signals=found, policy=policy)
                    active, last = incident.id, now
                    db.execute("INSERT INTO incidents VALUES (?,?,?,?,?,NULL)",
                               (active, scope, now, detected.model_dump_json(), "pending"))
            else:
                streak = 0
                # Missing or ambiguous observations never clear an active alarm.
                if all(e.observation.status in ("observed", "empty") for e in evidence):
                    active = None
            db.execute("INSERT OR REPLACE INTO polls VALUES (?,?,?,?,?)", (scope, now, streak, active, last))
            return detected

    def report(self, app_id, incident_id):
        from .investigation import Diagnosis
        record = self.registry.get(app_id)
        with database(self.path) as db:
            row = db.execute("SELECT report FROM incidents WHERE id=? AND state='finished'",
                             (incident_id,)).fetchone()
        if not row:
            raise ValueError("Report unavailable")
        report = Diagnosis.model_validate_json(row[0])
        if (report.incident.id, report.incident.application, report.incident.revision) != (
                incident_id, record.id, record.revision):
            raise ValueError("Wrong report scope")
        return report

    def list(self, app_id):
        record = self.registry.get(app_id)
        with database(self.path) as db:
            return db.execute("""SELECT id,state,detected FROM incidents
                WHERE scope LIKE ? ORDER BY detected DESC LIMIT 100""",
                              (f"{record.id}:{record.revision}:%",)).fetchall()

    def claim(self, app_id, incident_id):
        try:
            fd = self._lock()
        except BlockingIOError:
            raise ValueError("Investigation busy") from None
        try:
            detected = self._claim_record(app_id, incident_id)
        except BaseException:
            os.close(fd)
            raise
        self._claim = (incident_id, fd)
        return detected

    def _claim_record(self, app_id, incident_id):
        record = self.registry.get(app_id)
        with database(self.path, write=True) as db:
            row = db.execute("SELECT detection,state FROM incidents WHERE id=?", (incident_id,)).fetchone()
            if not row or row[1] != "pending" or db.execute(
                    "SELECT 1 FROM incidents WHERE state='running'").fetchone():
                raise ValueError("Incident unavailable or investigation busy")
            detected = Detection.model_validate_json(row[0])
            incident = detected.incident
            if (incident.application != record.id or incident.revision != record.revision
                    or incident.id != incident_id or detected.policy != record.application.service(incident.service).thresholds):
                raise ValueError("Invalid incident binding")
            db.execute("UPDATE incidents SET state='running' WHERE id=?", (incident_id,))
            return detected

    def finish(self, incident_id, report=None):
        if not self._claim or self._claim[0] != incident_id:
            raise ValueError("Missing claim")
        try:
            self._finish_record(incident_id, report)
        finally:
            os.close(self._claim[1])
            self._claim = None

    def _finish_record(self, incident_id, report):
        if report and report.incident.id != incident_id:
            raise ValueError("Wrong report")
        with database(self.path, write=True) as db:
            result = db.execute("UPDATE incidents SET state=?,report=? WHERE id=? AND state='running'",
                                ("finished" if report else "failed", report.model_dump_json() if report else None,
                                 incident_id))
            if result.rowcount != 1:
                raise ValueError("Missing claim")


class Monitor:
    def __init__(self, backend, *, concurrency=4, seconds=60):
        if type(concurrency) is not int or not 1 <= concurrency <= 16 or not 1 <= seconds <= 900:
            raise ValueError("Invalid monitor limits")
        self.backend = backend
        self.store = Incidents(backend.registry)
        self.slots = asyncio.Semaphore(concurrency)
        self.seconds = seconds

    async def poll(self, app_id, service):
        async with self.slots:
            evidence = await self.backend.collect(app_id, service, self.seconds, monitoring=True)
            return self.store.record(evidence)

    async def run(self, app_id, *, interval=30, once=False, investigator=None, emit=print):
        if not 1 <= interval <= 3600:
            raise ValueError("Invalid polling interval")
        record = self.backend.registry.get(app_id)
        targets = [s.name for s in record.application.services
                   if any(self.backend.adapters.get(i).source not in ("code", "git") for i in s.integrations)]
        if not targets:
            raise ValueError("No monitoring inputs")
        queue = asyncio.Queue(maxsize=len(targets))

        async def consume():
            while True:
                incident_id = await queue.get()
                try:
                    report = await investigator.run(self.store, app_id, incident_id)
                    emit(report.model_dump(mode="json"))
                except Exception:
                    emit({"incident": incident_id, "status": "investigation_failed"})
                finally:
                    queue.task_done()

        worker = asyncio.create_task(consume()) if investigator else None
        try:
            while True:
                if self.backend.registry.get(app_id) != record:
                    raise ValueError("Registration changed")
                results = await asyncio.gather(*(self.poll(app_id, name) for name in targets), return_exceptions=True)
                for name, result in zip(targets, results):
                    if isinstance(result, Exception):
                        emit({"service": name, "status": "poll_failed"})
                    elif result:
                        incident_id = result.incident.id
                        emit({"service": name, "incident": incident_id, "signals": result.signals})
                        if worker and not queue.full():
                            queue.put_nowait(incident_id)
                if once:
                    await queue.join()
                    return
                await asyncio.sleep(interval)
        finally:
            if worker:
                worker.cancel()
                await asyncio.gather(worker, return_exceptions=True)
