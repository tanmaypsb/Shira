"""Private Orders startup checks. The capture helper sees only the owned lab network."""

from ipaddress import IPv4Address
import json
import time

from evaluation.capture import run
from evaluation.capture.contracts import CaptureError

# Preserve the 20-second trace budget and five seconds for the workload and database checks.
WORKLOAD_RESERVE = 25
_PROBE = """
import http.client, json, socket, sys
expected = sys.stdin.read()
try:
    addresses = {a[4][0] for a in socket.getaddrinfo("orders", 8000, socket.AF_INET, socket.SOCK_STREAM)}
    if addresses != {expected}:
        print("wrong_destination")
    else:
        conn = http.client.HTTPConnection(expected, 8000, timeout=1)
        try:
            conn.request("GET", "/health", headers={"Host": "orders:8000"})
            reply = conn.getresponse()
            body = reply.read(4097)
            if reply.status == 200 and len(body) <= 4096 and json.loads(body) == {"status": "healthy", "service": "orders"}:
                print("ready")
            else:
                print("unexpected_http")
        finally:
            conn.close()
except socket.gaierror:
    print("dns_unavailable")
except ConnectionRefusedError:
    print("connection_refused")
except TimeoutError:
    print("connection_timeout")
except (http.client.HTTPException, ValueError):
    print("unexpected_http")
except OSError:
    print("network_failure")
"""
_LISTENER = """
from pathlib import Path
rows = (line.split() for line in Path("/proc/net/tcp").read_text().splitlines()[1:])
print("listening" if any(row[1].endswith(":1F40") and row[3] == "0A" for row in rows) else "not_listening")
"""
_TRANSIENT = {"dns_unavailable", "connection_refused", "connection_timeout"}


def _record(store, category, deadline, state=None, **details):
    state = state or {}
    store.record("variant_readiness", "observed" if category == "ready" else "failed")
    store.events[-1].update(category=category, remaining_ms=round(max(0, deadline - time.monotonic()) * 1000, 3),
                            running=state.get("Running"), exit_code=state.get("ExitCode"),
                            oom=state.get("OOMKilled"), **details)


def _startup_logs(runtime, store, identity, deadline):
    """Keep the bounded raw tail exclusively in private custody. Never emit log text in diagnostics."""
    try:
        data = runtime._call("logs", "--timestamps", "--tail", "60", identity,
                             logs=True, timeout=min(2, run._timeout(deadline)))
        store.record("variant_startup_logs", "observed" if data else "empty", data)
        return any(marker in data for marker in (b"Application startup failed", b"Error loading ASGI app",
                                                 b"Could not import module", b"ModuleNotFoundError:"))
    except CaptureError:
        store.record("variant_startup_logs", "unavailable")
        return False


def _check_state(runtime, store, identity, deadline):
    obj = runtime._inspect("container", identity)
    state = obj["State"]
    if obj["Image"] != "sha256:" + runtime.journal.record.variants["variant"]:
        _record(store, "wrong_image", deadline, state)
        raise CaptureError("variant_identity", "rejected")
    if not state["Running"] or state.get("OOMKilled") or state.get("Restarting") or state.get("Paused"):
        failed = _startup_logs(runtime, store, identity, deadline)
        category = "oom_termination" if state.get("OOMKilled") else "process_exit"
        if failed and not state.get("OOMKilled"):
            category = "initialization_failure"
        _record(store, category, deadline, state)
        raise CaptureError(category)
    return obj


def wait_variant(runtime, store, deadline):
    """Use the original activation deadline, including ownership checks and all probe time."""
    cutoff = deadline - WORKLOAD_RESERVE
    if time.monotonic() >= cutoff:
        _record(store, "insufficient_workload_budget", deadline)
        raise CaptureError("insufficient_workload_budget", "unavailable")
    try:
        owned, identity = runtime._owned()
    except CaptureError:
        _record(store, "ownership_failure", deadline)
        raise
    if (not identity or identity != runtime.journal.record.variant_id
            or runtime._inspect("container", owned["orders"])["State"]["Running"]):
        _record(store, "wrong_container", deadline)
        raise CaptureError("variant_identity", "rejected")
    network = runtime.manifest.project + "_lab"
    started = time.monotonic()
    state = None
    while time.monotonic() < cutoff:
        obj = _check_state(runtime, store, identity, deadline)
        state = obj["State"]
        endpoint = obj["NetworkSettings"]["Networks"][network]
        try:
            address = str(IPv4Address(endpoint["IPAddress"]))
        except ValueError:
            address = None
        if not address or "orders" not in endpoint["Aliases"] or endpoint["NetworkID"] != owned["lab"]:
            _record(store, "wrong_destination", deadline, state)
            raise CaptureError("wrong_destination", "rejected")
        if time.monotonic() >= cutoff:
            break
        probe = time.monotonic()
        try:
            reply = runtime._call("exec", "-i", owned["capture"], "python", "-IBS", "-c", _PROBE,
                                  data=address.encode(), timeout=min(3, run._timeout(cutoff)))
        except CaptureError:
            _check_state(runtime, store, identity, deadline)
            _record(store, "readiness_deadline" if time.monotonic() >= cutoff else "probe_failure", deadline, state)
            raise
        category = reply.decode("ascii").strip()
        if category not in _TRANSIENT | {"ready", "wrong_destination", "unexpected_http", "network_failure"}:
            category = "invalid_probe"
        state = _check_state(runtime, store, identity, deadline)["State"]
        listener = None
        if category == "connection_refused" and time.monotonic() < cutoff:
            output = runtime._call("exec", identity, "python", "-IBS", "-c", _LISTENER,
                                   timeout=min(2, run._timeout(cutoff)))
            if output in (b"listening\n", b"not_listening\n"):
                listener = output.decode().strip()
        _record(store, category, deadline, state, listener=listener, started_at=state.get("StartedAt"),
                elapsed_ms=round((time.monotonic() - started) * 1000, 3),
                probe_ms=round((time.monotonic() - probe) * 1000, 3))
        if category == "ready":
            if time.monotonic() < cutoff:
                return
            break
        if category not in _TRANSIENT and category != "ready":
            _startup_logs(runtime, store, identity, deadline)
            raise CaptureError(category, "rejected")
        time.sleep(min(0.25, max(0, cutoff - time.monotonic())))
    _startup_logs(runtime, store, identity, deadline)
    _record(store, "readiness_deadline", deadline, state)
    raise CaptureError("readiness_deadline", "unavailable")
