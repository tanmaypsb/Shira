import os
from datetime import datetime, timezone
from uuid import uuid4
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import DateTime, Integer, String, create_engine, select
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker
from prometheus_fastapi_instrumentator import Instrumentator

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./inventory.db")
connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(DATABASE_URL, connect_args=connect_args, pool_pre_ping=True)
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)

class Base(DeclarativeBase):
    pass

class StockRecord(Base):
    __tablename__ = "inventory_stock"
    sku: Mapped[str] = mapped_column(String(80), primary_key=True)
    product_name: Mapped[str] = mapped_column(String(100), nullable=False)
    available: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

class ReservationRecord(Base):
    __tablename__ = "inventory_reservations"
    reservation_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    sku: Mapped[str] = mapped_column(String(80), nullable=False)
    quantity: Mapped[int] = mapped_column(Integer, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

class ReservationCreate(BaseModel):
    sku: str = Field(min_length=1, max_length=80)
    quantity: int = Field(gt=0, le=1000)

class StockItem(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    sku: str
    product_name: str
    available: int

class Reservation(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    reservation_id: str
    sku: str
    quantity: int
    created_at: datetime

app = FastAPI(title="Shira Inventory Service", version="0.1.0")
Instrumentator().instrument(app).expose(app)

@app.on_event("startup")
def startup():
    Base.metadata.create_all(bind=engine)
    with SessionLocal() as db:
        if db.get(StockRecord, "keyboard") is None:
            db.add(StockRecord(sku="keyboard", product_name="Mechanical Keyboard", available=100))
        if db.get(StockRecord, "mouse") is None:
            db.add(StockRecord(sku="mouse", product_name="Wireless Mouse", available=250))
        db.commit()

@app.get("/health")
def health_check():
    return {"status": "healthy", "service": "inventory"}

@app.get("/inventory", response_model=list[StockItem])
def list_inventory():
    with SessionLocal() as db:
        return db.scalars(select(StockRecord).order_by(StockRecord.sku)).all()

@app.get("/inventory/{sku}", response_model=StockItem)
def get_stock(sku: str):
    with SessionLocal() as db:
        row = db.get(StockRecord, sku)
        if row is None:
            raise HTTPException(status_code=404, detail="SKU not found")
        return row

@app.post("/inventory/reservations", response_model=Reservation, status_code=201)
def reserve_stock(payload: ReservationCreate):
    with SessionLocal() as db:
        row = db.get(StockRecord, payload.sku)
        if row is None:
            raise HTTPException(status_code=404, detail="SKU not found")
        if row.available < payload.quantity:
            raise HTTPException(status_code=409, detail="Insufficient stock")
        row.available -= payload.quantity
        reservation = ReservationRecord(
            reservation_id=str(uuid4()), sku=payload.sku,
            quantity=payload.quantity, created_at=datetime.now(timezone.utc),
        )
        db.add(reservation)
        db.commit()
        db.refresh(reservation)
        return reservation
