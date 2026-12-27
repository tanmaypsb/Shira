"""Single private ownership journal for B6. Reconciliation never replays a workload."""

from dataclasses import replace
from datetime import datetime, timedelta
import json
import time
from typing import Literal

from pydantic import Field, model_validator

from agent.baseline.contracts import Record
from evaluation.capture import run
from evaluation.capture.contracts import CaptureError, Manifest, ResourceId, now
from evaluation.capture.runtime import COMPOSE, Runtime, SERVICES, TMPFS
from . import images

Scenario = Literal["database", "serialization"]
LEASE_SECONDS = 45
_LABEL = "shira.b6.owner"
_REVERSAL = {"database": "reinitialize_empty_database", "serialization": "restore_reference"}


class Ownership(Record):
    version: Literal["b6-ownership-v1"] = "b6-ownership-v1"
    base: ResourceId
    manifest: Manifest
    scenario: Scenario
    reference_only: bool = False
    reversal: Literal["reinitialize_empty_database", "restore_reference"]
    phase: Literal["preparing", "ready", "activating", "active", "recovering", "recovered",
                   "cleaning", "quarantined", "reference_verified", "complete"] = "preparing"
    variants: dict[Literal["reference", "variant"], ResourceId | None] = Field(default_factory=dict)
    variant_pending: bool = False
    variant_id: ResourceId | None = None
    lease_end: datetime | None = None
    storage: dict[str, str] = Field(default_factory=lambda: TMPFS.copy())
    patch: str = images.PATCH_SHA
    sources: tuple[str, ...] = images.REVIEWED

    @model_validator(mode="after")
    def check(self):
        ids = [v for v in self.variants.values() if v]
        if (self.reversal != _REVERSAL[self.scenario] or self.storage != TMPFS
                or (self.reference_only and (self.scenario != "database" or self.lease_end is not None))
                or (self.phase == "reference_verified" and not (self.reference_only and self.manifest.cleaned))
                or self.patch != images.PATCH_SHA or self.sources != images.REVIEWED
                or self.base in ids or len(ids) != len(set(ids))
                or self.manifest.images.get("orders") not in (self.base, self.variants.get("reference"))
                or (self.manifest.creation_started and self.manifest.images["orders"] != self.variants.get("reference"))
                or (self.variant_pending and (self.scenario != "serialization" or not self.variants.get("variant")))
                or (self.variant_id and not self.variant_pending)
                or (self.lease_end and self.lease_end.utcoffset() != timedelta(0))
                or (self.phase in ("activating", "active", "recovering") and not self.lease_end)
                or (self.phase == "complete" and self.manifest.state != "complete")):
            raise ValueError("Invalid ownership")
        return self


class Journal:
    def __init__(self, store, record):
        self.private = store.private
        self.path = self.private / "manifest.json"
        self.record = Ownership.parse(record)

    def update(self, **changes):
        new = Ownership.parse(self.record.model_copy(update=changes))
        run._atomic(self.path, new.model_dump_json().encode())
        self.record = new

    def save(self, manifest):
        self.update(manifest=manifest)

    def image(self, role, identity):
        self.update(variants={**self.record.variants, role: identity})


class CausalRuntime(Runtime):
    deadline = None

    def _call(self, *args, timeout=5, data=b"", logs=False):
        if self.deadline is not None:
            timeout = min(timeout, run._timeout(self.deadline))
        return super()._call(*args, timeout=timeout, data=data, logs=logs)

    def __init__(self, lab, journal):
        record = journal.record
        manifest = record.manifest
        if (record.base != lab.images["orders"]
                or manifest.images != {**lab.images, "orders": manifest.images["orders"]}):
            raise CaptureError("wrong_lab", "rejected")
        self.journal = journal
        super().__init__(replace(lab, images=manifest.images), manifest, journal.save)

    def prepare(self, deadline):
        self.deadline = deadline
        images.build(self, self.journal.private, self.journal.image)
        inventory = {**self.lab.images, "orders": self.journal.record.variants["reference"]}
        self.lab = replace(self.lab, images=inventory)
        self.images.update(inventory)
        self.manifest = self.manifest.model_copy(update={"images": inventory})
        self.save(self.manifest)
        self.start(deadline)
        if self.journal.record.scenario == "serialization":
            self._create_variant()

    def _create_variant(self):
        self._owned()
        scope = self.manifest
        images.check_image(self, "variant", self.journal.record.variants["variant"])
        config = json.loads(COMPOSE.read_bytes())["services"]["orders"]
        flags = []
        for key, value in config["environment"].items():
            self.env[key] = value.replace("${B2_PASSWORD:?}", self.env["B2_PASSWORD"])
            flags.extend(["--env", key])
        self.journal.update(variant_pending=True)
        try:
            identity = self._call(
                "create", "--pull=never", "--name", scope.project + "-variant",
                "--label", _LABEL + "=" + scope.incident_id, "--network", scope.project + "_lab",
                "--network-alias", "orders", *flags, "sha256:" + self.journal.record.variants["variant"],
                *config["command"], timeout=10,
            ).decode().strip()
        finally:
            for key in config["environment"]:
                self.env.pop(key, None)
        self.journal.update(variant_id=identity)
        self._owned()

    def _variant(self, found):
        record = self.journal.record
        matches = self._call("container", "ls", "-aq", "--no-trunc", "--filter",
                             "label=" + _LABEL + "=" + self.manifest.incident_id).decode().splitlines()
        if not matches:
            return None
        if (len(matches) != 1 or not record.variant_pending or not found.get("orders")
                or record.variant_id not in (None, matches[0])):
            raise CaptureError("variant_ownership", "rejected")
        obj = self._inspect("container", matches[0])
        self._check_container("orders", obj)
        ref = self._inspect("container", found["orders"])
        config = obj["Config"]
        if (obj["Name"] != "/" + self.manifest.project + "-variant"
                or obj["Image"] != "sha256:" + record.variants["variant"]
                or config["Labels"].get(_LABEL) != self.manifest.incident_id
                or any(config[k] != ref["Config"][k] for k in ("Cmd", "Entrypoint", "User"))
                or sorted(config["Env"]) != sorted(ref["Config"]["Env"])
                or "orders" not in obj["NetworkSettings"]["Networks"][self.manifest.project + "_lab"]["Aliases"]):
            raise CaptureError("variant_identity", "rejected")
        if not record.variant_id:
            self.journal.update(variant_id=matches[0])
        return matches[0]

    def _owned(self, *, partial=False):
        self._check_engine()
        found = self._discover()
        if not partial and (set(found) != {*SERVICES, "lab"} or found != self.manifest.resources):
            raise CaptureError("incomplete_ownership", "rejected")
        variant = self._variant(found)
        if not partial and self.journal.record.variant_pending and not variant:
            raise CaptureError("missing_variant", "rejected")
        self.verify_resources({**found, "variant": variant} if variant else found)
        return found, variant

    def change(self, action, service, deadline):
        record = self.journal.record
        allowed = {
            ("database", "activating"): {("stop", "postgres")},
            ("database", "recovering"): {("start", "postgres"), ("stop", "orders"), ("start", "orders")},
            ("serialization", "activating"): {("stop", "orders"), ("start", "variant")},
            ("serialization", "recovering"): {("stop", "variant"), ("start", "orders")},
        }
        if (record.reference_only or not record.lease_end
                or (action, service) not in allowed.get((record.scenario, record.phase), set())):
            raise CaptureError("unapproved_operation", "rejected")
        found, variant = self._owned()
        identity = variant if service == "variant" else found[service]
        if not identity or self._inspect("container", identity)["State"]["Running"] != (action == "stop"):
            raise CaptureError("unexpected_state", "rejected")
        args = ("--time", "3") if action == "stop" else ()
        self._call(action, *args, identity, timeout=run._timeout(deadline))
        # The variant readiness gate checks process state, including an immediate exit,
        # after recording the acknowledged start so reversal remains possible.
        if action == "start" and service == "variant":
            return
        if self._inspect("container", identity)["State"]["Running"] != (action == "start"):
            raise CaptureError("state_change_failed")

    def activate(self, deadline):
        if self.journal.record.phase != "ready" or self.journal.record.reference_only:
            raise CaptureError("already_activated", "rejected")
        deadline = min(deadline, time.monotonic() + LEASE_SECONDS)
        run._timeout(deadline)
        self.deadline = deadline
        self.journal.update(phase="activating", lease_end=now() + timedelta(seconds=LEASE_SECONDS))
        if self.journal.record.scenario == "database":
            self.change("stop", "postgres", deadline)
        else:
            self.change("stop", "orders", deadline)
            self.change("start", "variant", deadline)
        self.journal.update(phase="active")

    def reverse(self, deadline):
        self.deadline = deadline
        self.journal.update(phase="recovering")
        if self.journal.record.scenario == "database":
            self.change("start", "postgres", deadline)
            self.wait_pg(deadline)
            # Recreate the schema against the fresh tmpfs, dropping stale pooled connections.
            self.change("stop", "orders", deadline)
        else:
            _, variant = self._owned()
            state = self._inspect("container", variant)["State"]
            if state["Running"]:
                self.change("stop", "variant", deadline)
            elif state.get("Status") not in ("exited", "dead"):
                raise CaptureError("unknown_variant_state", "rejected")
        self.change("start", "orders", deadline)

    def wait_pg(self, deadline):
        while True:
            try:
                self._call("exec", self.manifest.resources["postgres"], "pg_isready", "-h", "postgres", "-U", "shira",
                           "-d", "shira", timeout=run._timeout(deadline))
                return
            except CaptureError:
                time.sleep(min(0.25, run._timeout(deadline)))

    def cleanup(self):
        """Destroy only verified resources. A lost acknowledgment requires a fresh discovery."""
        self.deadline = time.monotonic() + 45
        self.journal.update(phase="cleaning")
        if self.manifest.creation_started:
            found, variant = self._owned(partial=True)
            if variant:
                self._call("container", "rm", "-f", variant)
            for service in reversed(SERVICES):
                if service in found:
                    current, extra = self._owned(partial=True)
                    if extra or current.get(service) != found[service]:
                        raise CaptureError("changed_ownership", "rejected")
                    self._call("container", "rm", "-f", current[service])
            current, extra = self._owned(partial=True)
            if extra or set(current) - {"lab"}:
                raise CaptureError("cleanup_incomplete")
            if "lab" in current:
                self._call("network", "rm", current["lab"])
            if self._owned(partial=True) != ({}, None):
                raise CaptureError("cleanup_incomplete")
        for role, identity in self.journal.record.variants.items():
            self._check_engine()
            name = "shira-b6-" + self.manifest.incident_id + ":" + role
            found = self._call("image", "ls", "-q", "--no-trunc", "--filter", "reference=" + name)
            if not found:
                continue
            if not identity or found.decode().strip() != "sha256:" + identity:
                raise CaptureError("unconfirmed_image", "rejected")
            images.check_image(self, role, identity)
            if self._call("container", "ls", "-aq", "--filter", "ancestor=sha256:" + identity):
                raise CaptureError("image_in_use", "rejected")
            self._call("image", "rm", "--no-prune", name)
            if self._call("image", "ls", "-q", "--filter", "reference=" + name):
                raise CaptureError("image_cleanup_incomplete")
        self.manifest = self.manifest.model_copy(update={"cleaned": True, "state": "quarantined"})
        self.journal.update(phase="quarantined", manifest=self.manifest)
