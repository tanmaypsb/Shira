# Shira Target Microservices

Small local e-commerce-like target application for testing Shira. This is not a production shop and does not process real payments.

## Services

- Gateway: http://localhost:8000
- Orders: http://localhost:8001
- Payments: http://localhost:8002
- Inventory: http://localhost:8003
- PostgreSQL: localhost:5432

Each API has `/health` and interactive docs at `/docs`.

## Start

From the repository root:

```bash
docker compose up --build
```

Open http://localhost:8000/docs after the containers become healthy.

## Examples

Create an order:

```bash
curl -X POST http://localhost:8000/orders -H 'Content-Type: application/json' -d '{"product_name":"Mechanical Keyboard","quantity":2,"unit_price":79.99}'
```

List orders: `curl http://localhost:8000/orders`

List inventory: `curl http://localhost:8000/inventory`

Reserve stock:

```bash
curl -X POST http://localhost:8000/inventory/reservations -H 'Content-Type: application/json' -d '{"sku":"keyboard","quantity":2}'
```

Simulate a payment (no real provider is contacted):

```bash
curl -X POST http://localhost:8000/payments -H 'Content-Type: application/json' -d '{"order_id":"demo-order-123","amount":159.98}'
```

## Useful commands

```bash
docker compose ps
docker compose logs -f
docker compose logs -f orders
docker compose down
```

`docker compose down -v` deletes the database volume and all stored data.

## Scope

The services use separate tables in one local PostgreSQL instance for simplicity. Payment processing is simulated. This version intentionally excludes telemetry, fault injection, anomaly detection, and Shira's agent; those are later tracker tasks. Do not expose this development stack publicly.
