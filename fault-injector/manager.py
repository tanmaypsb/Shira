
"""Lifecycle manager for Shira's fault injector."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timezone
from uuid import uuid4

from faults import FaultConfig
from ground_truth import GroundTruthRecorder


@dataclass(frozen=True, slots=True)
class ActiveFault:
    fault_id: str
    config: FaultConfig
    activated_at: datetime


class FaultManager:
    def __init__(
        self,
        recorder: GroundTruthRecorder | None = None,
    ) -> None:
        self._active: dict[str, ActiveFault] = {}
        self._recorder = recorder or GroundTruthRecorder()

    def activate(self, config: FaultConfig) -> ActiveFault:
        """Register a fault and create its ground-truth record."""

        for active in self._active.values():
            if (
                active.config.fault_type == config.fault_type
                and active.config.target_service == config.target_service
            ):
                raise ValueError(
                    "This fault type is already active on this service"
                )

        fault_id = config.fault_id or str(uuid4())
        if fault_id in self._active:
            raise ValueError(f"Fault ID already active: {fault_id}")

        registered_config = replace(config, fault_id=fault_id)
        active = ActiveFault(
            fault_id=fault_id,
            config=registered_config,
            activated_at=datetime.now(timezone.utc),
        )

        # Write ground truth before exposing the activation as successful.
        self._recorder.start(fault_id, registered_config)
        self._active[fault_id] = active
        return active

    def deactivate(self, fault_id: str) -> ActiveFault:
        """Deactivate a registered fault and close its ground-truth record."""

        try:
            active = self._active[fault_id]
        except KeyError as exc:
            raise KeyError(f"No active fault found: {fault_id}") from exc

        self._recorder.stop(fault_id)
        del self._active[fault_id]
        return active

    def get(self, fault_id: str) -> ActiveFault:
        try:
            return self._active[fault_id]
        except KeyError as exc:
            raise KeyError(f"No active fault found: {fault_id}") from exc

    def list_active(
        self,
        target_service: str | None = None,
    ) -> list[ActiveFault]:
        active = list(self._active.values())
        if target_service is not None:
            active = [
                item for item in active
                if item.config.target_service == target_service
            ]
        return active

    def deactivate_all(self) -> list[ActiveFault]:
        removed = list(self._active.values())
        for item in removed:
            self.deactivate(item.fault_id)
        return removed
