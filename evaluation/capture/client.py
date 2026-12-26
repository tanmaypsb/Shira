"""Run once per request inside the internal lab network. No host targets or proxy settings."""

import http.client
import json
import re
import secrets
import sys
import time

MAX_BYTES = 1024 * 1024
SERVICES = {"gateway", "orders"}


def target(command):
    action = command["action"]
    service = command.get("service")
    if action in ("health", "metrics", "get") and service in SERVICES:
        path = {"health": "/health", "metrics": "/metrics", "get": "/orders"}[action]
        return service, 8000, "GET", path
    if action == "ready":
        return "tempo", 3200, "GET", "/ready"
    if action == "trace" and re.fullmatch(r"[0-9a-f]{32}", command["trace_id"]):
        return "tempo", 3200, "GET", "/api/traces/" + command["trace_id"]
    if action in ("state", "enable", "disable"):
        method = {"state": "GET", "enable": "POST", "disable": "DELETE"}[action]
        return "orders", 8000, method, "/__faults"
    raise ValueError("Invalid capture action")


def exchange(command):
    host, port, method, path = target(command)
    action = command["action"]
    headers = {}
    data = None
    if action == "enable":
        if command["fault_type"] not in ("latency", "http_500") or not re.fullmatch(r"[0-9a-f]{32}", command["fault_id"]):
            raise ValueError("Invalid fault")
        data = json.dumps({"fault_type": command["fault_type"], "fault_id": command["fault_id"], "delay_ms": 500})
        headers["Content-Type"] = "application/json"
    if action == "get":
        trace_id = command["trace_id"]
        if not re.fullmatch(r"[0-9a-f]{32}", trace_id):
            raise ValueError("Invalid trace context")
        headers["traceparent"] = f"00-{trace_id}-{secrets.token_hex(8)}-01"
    connection = http.client.HTTPConnection(host, port, timeout=5)
    try:
        start = time.time_ns()
        clock = time.monotonic_ns()
        connection.request(method, path, body=data, headers=headers)
        response = connection.getresponse()
        # The application error body contains the injected fault and is never read into the record.
        body = response.read(MAX_BYTES + 1)
        if len(body) > MAX_BYTES:
            return {"outcome": "rejected"}
        if action in ("get", "health", "ready"):
            body = b""
        return {"outcome": "observed", "status": response.status, "start_ns": start,
                "end_ns": time.time_ns(), "duration_ms": (time.monotonic_ns() - clock) / 1e6,
                "body": body.decode("utf-8")}
    except (OSError, http.client.HTTPException):
        return {"outcome": "unavailable"}
    finally:
        connection.close()


def main():
    try:
        data = sys.stdin.buffer.read(4097)
        if len(data) > 4096:
            raise ValueError
        result = exchange(json.loads(data))
        encoded = json.dumps(result, allow_nan=False).encode()
        if len(encoded) > MAX_BYTES:
            raise ValueError
    except (ValueError, KeyError, TypeError, RecursionError):
        encoded = b'{"outcome":"rejected"}'
    sys.stdout.buffer.write(encoded)


if __name__ == "__main__":
    main()
