import os
from datetime import datetime, timezone
from uuid import uuid4
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import DateTime, Float, String, create_engine, select
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker
from prometheus_fastapi_instrumentator import Instrumentator


DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./payments.db")
connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(DATABASE_URL, connect_args=connect_args, pool_pre_ping=True)
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)

class Base(DeclarativeBase):
    pass

class PaymentRecord(Base):
    __tablename__ = "payments"
    payment_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    order_id: Mapped[str] = mapped_column(String(100), nullable=False, index=True)
    amount: Mapped[float] = mapped_column(Float, nullable=False)
    status: Mapped[str] = mapped_column(String(30), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

class PaymentCreate(BaseModel):
    order_id: str = Field(min_length=1, max_length=100)
    amount: float = Field(gt=0, le=10_000_000)

class Payment(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    payment_id: str
    order_id: str
    amount: float
    status: str
    created_at: datetime

app = FastAPI(title="Shira Payments Service", version="0.1.0")
Instrumentator().instrument(app).expose(app)

@app.on_event("startup")
def startup():
    Base.metadata.create_all(bind=engine)

@app.get("/health")
def health_check():
    return {"status": "healthy", "service": "payments"}

@app.post("/payments", response_model=Payment, status_code=201)
def create_payment(payload: PaymentCreate):
    # Simulation only: this never contacts a real payment provider.
    record = PaymentRecord(
        payment_id=str(uuid4()), order_id=payload.order_id,
        amount=payload.amount, status="simulated_approved",
        created_at=datetime.now(timezone.utc),
    )
    with SessionLocal() as db:
        db.add(record)
        db.commit()
        db.refresh(record)
        return record

@app.get("/payments", response_model=list[Payment])
def list_payments(limit: int = 50):
    if not 1 <= limit <= 200:
        raise HTTPException(status_code=422, detail="limit must be between 1 and 200")
    with SessionLocal() as db:
        return db.scalars(select(PaymentRecord).order_by(PaymentRecord.created_at.desc()).limit(limit)).all()

@app.get("/payments/{payment_id}", response_model=Payment)
def get_payment(payment_id: str):
    with SessionLocal() as db:
        record = db.get(PaymentRecord, payment_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Payment not found")
        return record
