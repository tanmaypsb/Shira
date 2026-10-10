import os
from datetime import datetime, timezone
from uuid import uuid4
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import DateTime, Float, Integer, String, create_engine, select
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker
from prometheus_fastapi_instrumentator import Instrumentator

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./orders.db")
connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(DATABASE_URL, connect_args=connect_args, pool_pre_ping=True)
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)

class Base(DeclarativeBase):
    pass

class OrderRecord(Base):
    __tablename__ = "orders"
    order_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    product_name: Mapped[str] = mapped_column(String(100), nullable=False)
    quantity: Mapped[int] = mapped_column(Integer, nullable=False)
    unit_price: Mapped[float] = mapped_column(Float, nullable=False)
    status: Mapped[str] = mapped_column(String(30), nullable=False, default="created")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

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

app = FastAPI(title="Shira Orders Service", version="0.2.0")
Instrumentator().instrument(app).expose(app)

@app.on_event("startup")
def startup():
    Base.metadata.create_all(bind=engine)

@app.get("/health")
def health_check():
    return {"status": "healthy", "service": "orders"}

def serialize(record: OrderRecord) -> Order:
    return Order(
        order_id=record.order_id, product_name=record.product_name,
        quantity=record.quantity, unit_price=record.unit_price,
        total_price=round(record.quantity * record.unit_price, 2),
        status=record.status, created_at=record.created_at,
    )

@app.post("/orders", response_model=Order, status_code=201)
def create_order(payload: OrderCreate):
    record = OrderRecord(
        order_id=str(uuid4()), product_name=payload.product_name,
        quantity=payload.quantity, unit_price=payload.unit_price,
        status="created", created_at=datetime.now(timezone.utc),
    )
    with SessionLocal() as db:
        db.add(record)
        db.commit()
        db.refresh(record)
        return serialize(record)

@app.get("/orders", response_model=list[Order])
def list_orders(limit: int = 50):
    if not 1 <= limit <= 200:
        raise HTTPException(status_code=422, detail="limit must be between 1 and 200")
    with SessionLocal() as db:
        records = db.scalars(select(OrderRecord).order_by(OrderRecord.created_at.desc()).limit(limit)).all()
        return [serialize(record) for record in records]

@app.get("/orders/{order_id}", response_model=Order)
def get_order(order_id: str):
    with SessionLocal() as db:
        record = db.get(OrderRecord, order_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Order not found")
        return serialize(record)
