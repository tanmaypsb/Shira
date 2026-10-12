"""HTTP control API for Shira's fault injector."""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from faults import FaultConfig, FaultType
from manager import FaultManager

logger = logging.getLogger(__name__)
manager = FaultManager()

SERVICE_URLS = {
    "orders": os.getenv("ORDERS_CONTROL_URL", "http://127.0.0.1:8001"),
}


class ActivateFaultRequest(BaseModel):
    fault_type: FaultType
    target_service: str = Field(min_length=1)
    delay_ms: int = Field(default=500, ge=0, le=30000)
    timeout_ms: int = Field(default=1000, ge=0)
    failure_probability: float = Field(default=0.5, ge=0, le=1)
    status_code: int = Field(default=500, ge=400, le=599)
    retry_after_seconds: int = Field(default=1, ge=0)
    target_component: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


def serialize_fault(active: Any) -> dict[str, Any]:
    config = active.config
    return {
        "fault_id": active.fault_id,
        "fault_type": config.fault_type.value,
        "target_service": config.target_service,
        "target_component": config.target_component,
        "configuration": {
            "delay_ms": config.delay_ms,
            "timeout_ms": config.timeout_ms,
            "failure_probability": config.failure_probability,
            "status_code": config.status_code,
            "retry_after_seconds": config.retry_after_seconds,
            "enabled": config.enabled,
        },
        "activated_at": active.activated_at.isoformat(),
    }


async def send_to_service(
    service: str,
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Send a fault-control request to an integrated service."""
    url = SERVICE_URLS[service] + path
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            response = await client.request(method, url, json=payload)
            response.raise_for_status()
            return response.json()
    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Could not control {service}: {exc}",
        ) from exc


async def disable_on_service(active: Any) -> None:
    await send_to_service(
        active.config.target_service,
        "DELETE",
        "/__faults",
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    for active in manager.list_active():
        try:
            await disable_on_service(active)
            manager.deactivate(active.fault_id)
            logger.info("Cleaned up fault %s during shutdown", active.fault_id)
        except Exception:
            logger.exception(
                "Failed to clean up fault %s during shutdown",
                active.fault_id,
            )


app = FastAPI(
    title="Shira Fault Injector",
    description="Control and track fault-injection experiments.",
    version="0.3.0",
    lifespan=lifespan,
)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "healthy", "service": "fault-injector"}


@app.get("/fault-types")
async def list_fault_types() -> dict[str, list[str]]:
    return {"fault_types": [fault.value for fault in FaultType]}


@app.post("/faults", status_code=201)
async def activate_fault(request: ActivateFaultRequest) -> dict[str, Any]:
    service = request.target_service.strip().lower()

    if service not in SERVICE_URLS:
        raise HTTPException(
            status_code=400,
            detail=f"Service {service!r} is not integrated yet. "
                   f"Supported services: {list(SERVICE_URLS)}",
        )

    config = FaultConfig(
        fault_type=request.fault_type,
        target_service=service,
        delay_ms=request.delay_ms,
        timeout_ms=request.timeout_ms,
        failure_probability=request.failure_probability,
        status_code=request.status_code,
        retry_after_seconds=request.retry_after_seconds,
        target_component=request.target_component,
        metadata=request.metadata,
    )

    try:
        active = manager.activate(config)
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    payload = {
        "fault_id": active.fault_id,
        "fault_type": active.config.fault_type.value,
        "delay_ms": active.config.delay_ms,
        "timeout_ms": active.config.timeout_ms,
        "failure_probability": active.config.failure_probability,
        "status_code": active.config.status_code,
        "retry_after_seconds": active.config.retry_after_seconds,
        "target_component": active.config.target_component,
    }

    try:
        service_result = await send_to_service(
            service,
            "POST",
            "/__faults",
            payload,
        )
    except HTTPException:
        try:
            manager.deactivate(active.fault_id)
        except Exception:
            logger.exception(
                "Failed to roll back fault registration %s",
                active.fault_id,
            )
        raise

    return {
        "message": "Fault activated on target service",
        "fault": serialize_fault(active),
        "service_result": service_result,
    }


@app.get("/faults")
async def list_active_faults() -> dict[str, Any]:
    return {
        "active_faults": [
            serialize_fault(active) for active in manager.list_active()
        ]
    }


@app.delete("/faults/{fault_id}")
async def deactivate_fault(fault_id: str) -> dict[str, Any]:
    try:
        active = manager.get(fault_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    # Only close ground truth after the service confirms deactivation.
    await disable_on_service(active)
    manager.deactivate(fault_id)

    return {
        "message": "Fault deactivated on target service",
        "fault_id": fault_id,
    }


@app.delete("/faults")
async def deactivate_all_faults() -> dict[str, int]:
    deactivated = 0
    for active in manager.list_active():
        await disable_on_service(active)
        manager.deactivate(active.fault_id)
        deactivated += 1

    return {"deactivated_count": deactivated}
