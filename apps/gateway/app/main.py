import os
import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from prometheus_fastapi_instrumentator import Instrumentator
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor

ORDERS_URL = os.getenv("ORDERS_URL", "http://127.0.0.1:8001")
PAYMENTS_URL = os.getenv("PAYMENTS_URL", "http://127.0.0.1:8002")
INVENTORY_URL = os.getenv("INVENTORY_URL", "http://127.0.0.1:8003")
resource = Resource.create({
    "service.name": "gateway",
})

tracer_provider = TracerProvider(resource=resource)

otlp_exporter = OTLPSpanExporter(
    endpoint=os.getenv(
        "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT",
        "http://tempo:4318/v1/traces",
    )
)

tracer_provider.add_span_processor(
    BatchSpanProcessor(otlp_exporter)
)

trace.set_tracer_provider(tracer_provider)

app = FastAPI(title="Shira API Gateway", version="0.1.0")
Instrumentator().instrument(app).expose(app)
FastAPIInstrumentor.instrument_app(app)
HTTPXClientInstrumentor().instrument()

@app.get("/health")
def health_check():
    return {"status": "healthy", "service": "gateway"}

async def forward(method: str, url: str, request: Request | None = None):
    body = await request.body() if request is not None else None
    headers = {}
    if request is not None and request.headers.get("content-type"):
        headers["content-type"] = request.headers["content-type"]
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            response = await client.request(method, url, content=body, headers=headers)
    except httpx.RequestError as exc:
        raise HTTPException(status_code=502, detail=f"Upstream service unavailable: {exc.__class__.__name__}")
    try:
        payload = response.json()
    except ValueError:
        payload = {"detail": response.text}
    return JSONResponse(status_code=response.status_code, content=payload)

@app.post("/orders")
async def create_order(request: Request):
    return await forward("POST", f"{ORDERS_URL}/orders", request)

@app.get("/orders")
async def list_orders(request: Request):
    suffix = f"?{request.url.query}" if request.url.query else ""
    return await forward("GET", f"{ORDERS_URL}/orders{suffix}")

@app.get("/orders/{order_id}")
async def get_order(order_id: str):
    return await forward("GET", f"{ORDERS_URL}/orders/{order_id}")

@app.post("/payments")
async def create_payment(request: Request):
    return await forward("POST", f"{PAYMENTS_URL}/payments", request)

@app.get("/payments")
async def list_payments(request: Request):
    suffix = f"?{request.url.query}" if request.url.query else ""
    return await forward("GET", f"{PAYMENTS_URL}/payments{suffix}")

@app.get("/payments/{payment_id}")
async def get_payment(payment_id: str):
    return await forward("GET", f"{PAYMENTS_URL}/payments/{payment_id}")

@app.get("/inventory")
async def list_inventory():
    return await forward("GET", f"{INVENTORY_URL}/inventory")

@app.get("/inventory/{sku}")
async def get_stock(sku: str):
    return await forward("GET", f"{INVENTORY_URL}/inventory/{sku}")

@app.post("/inventory/reservations")
async def reserve_stock(request: Request):
    return await forward("POST", f"{INVENTORY_URL}/inventory/reservations", request)
