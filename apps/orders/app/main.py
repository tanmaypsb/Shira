import os
from datetime import datetime, timezone
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from sqlalchemy import (
    DateTime,
    Float,
    Integer,
    String,
    create_engine,
    select,
)
from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    mapped_column,
    sessionmaker,
)
from prometheus_fastapi_instrumentator import Instrumentator

from app.fault_control import FaultSettings, fault_controller


# Database configuration
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./orders.db")

connect_args = (
    {"check_same_thread": False}
    if DATABASE_URL.startswith("sqlite")
    else {}
)

engine = create_engine(
    DATABASE_URL,
    connect_args=connect_args,
    pool_pre_ping=True,
)

SessionLocal = sessionmaker(
    bind=engine,
    expire_on_commit=False,
)


# Database models
class Base(DeclarativeBase):
    pass


class OrderRecord(Base):
    __tablename__ = "orders"

    order_id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
    )
    product_name: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
    )
    quantity: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )
    unit_price: Mapped[float] = mapped_column(
        Float,
        nullable=False,
    )
    status: Mapped[str] = mapped_column(
        String(30),
        nullable=False,
        default="created",
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
    )


# Request and response schemas
class OrderCreate(BaseModel):
    product_name: str = Field(min_length=1, max_length=100)
    quantity: int = Field(gt=0, le=1000)
    unit_price: float = Field(gt=0, le=1_000_000)


class Order(BaseModel):
    order_id: str
    product_name: str
    quantity: int
    unit_price: float
    total_price: float
    status: str
    created_at: datetime


# FastAPI application
app = FastAPI(
    title="Shira Orders Service",
    version="0.2.0",
)


# Fault injection middleware
@app.middleware("http")
async def fault_injection_middleware(
    request: Request,
    call_next,
):
    # Keep health checks, metrics, and fault-control endpoints available.
    if (
        request.url.path in {"/health", "/metrics"}
        or request.url.path.startswith("/__faults")
    ):
        return await call_next(request)

    settings = await fault_controller.get()

    if settings is not None:
        # Slow-database faults only affect database-related endpoints.
        database_path = request.url.path.startswith("/orders")

        if (
            settings.fault_type == "slow_database"
            and not database_path
        ):
            return await call_next(request)

        outcome = await fault_controller.evaluate_request()

        if outcome is not None:
            return JSONResponse(
                status_code=outcome["status_code"],
                content=outcome["body"],
                headers=outcome.get("headers"),
            )

    return await call_next(request)


# Instrumentation registered after fault middleware.
# This is intended to make Prometheus include injected latency.
Instrumentator().instrument(app).expose(app)


# Application startup
@app.on_event("startup")
def startup():
    Base.metadata.create_all(bind=engine)


# Health endpoint
@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "orders",
    }


# Helpers
def serialize(record: OrderRecord) -> Order:
    return Order(
        order_id=record.order_id,
        product_name=record.product_name,
        quantity=record.quantity,
        unit_price=record.unit_price,
        total_price=round(
            record.quantity * record.unit_price,
            2,
        ),
        status=record.status,
        created_at=record.created_at,
    )


# Create an order
@app.post(
    "/orders",
    response_model=Order,
    status_code=201,
)
def create_order(payload: OrderCreate):
    record = OrderRecord(
        order_id=str(uuid4()),
        product_name=payload.product_name,
        quantity=payload.quantity,
        unit_price=payload.unit_price,
        status="created",
        created_at=datetime.now(timezone.utc),
    )

    with SessionLocal() as db:
        db.add(record)
        db.commit()
        db.refresh(record)

        return serialize(record)


# List orders
@app.get("/orders", response_model=list[Order])
def list_orders(limit: int = 50):
    if not 1 <= limit <= 200:
        raise HTTPException(
            status_code=422,
            detail="limit must be between 1 and 200",
        )

    with SessionLocal() as db:
        records = db.scalars(
            select(OrderRecord)
            .order_by(OrderRecord.created_at.desc())
            .limit(limit)
        ).all()

        return [serialize(record) for record in records]


# Get a specific order
@app.get("/orders/{order_id}", response_model=Order)
def get_order(order_id: str):
    with SessionLocal() as db:
        record = db.get(OrderRecord, order_id)

        if record is None:
            raise HTTPException(
                status_code=404,
                detail="Order not found",
            )

        return serialize(record)


# Enable fault injection
@app.post("/__faults")
async def enable_fault(payload: dict):
    fault_id = payload.get("fault_id")
    fault_type = payload.get("fault_type")

    if not isinstance(fault_id, str) or not fault_id.strip():
        raise HTTPException(
            status_code=422,
            detail="fault_id is required",
        )

    if not isinstance(fault_type, str):
        raise HTTPException(
            status_code=422,
            detail="fault_type is required",
        )

    try:
        settings = FaultSettings(
            fault_id=fault_id,
            fault_type=fault_type,
            delay_ms=payload.get("delay_ms", 500),
            timeout_ms=payload.get("timeout_ms", 1000),
            failure_probability=payload.get(
                "failure_probability",
                0.5,
            ),
            status_code=payload.get("status_code", 500),
            retry_after_seconds=payload.get(
                "retry_after_seconds",
                1,
            ),
            target_component=payload.get("target_component"),
        )

        settings = await fault_controller.enable(settings)

    except (TypeError, ValueError) as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    return {
        "status": "enabled",
        "fault_id": settings.fault_id,
        "fault_type": settings.fault_type,
    }


# Disable fault injection
@app.delete("/__faults")
async def disable_fault():
    previous = await fault_controller.disable()

    return {
        "status": "disabled",
        "previous_fault_id": (
            previous.fault_id if previous else None
        ),
    }


# Check active fault
@app.get("/__faults")
async def get_fault():
    settings = await fault_controller.get()

    if settings is None:
        return {"status": "disabled"}

    return {
        "status": "enabled",
        "fault_id": settings.fault_id,
        "fault_type": settings.fault_type,
        "delay_ms": settings.delay_ms,
    }
