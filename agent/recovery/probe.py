"""Fixed read-only requests inside the private bridge. No host ports or proxies."""

import errno
import http.client
from ipaddress import IPv4Address
import json
import re
import socket
import sys
import time
from secrets import token_hex


def read(action, trace_id, address=None):
    if address is not None and action != "orders":
        raise ValueError
    routes = {"orders": ("orders", 8000, "/health"), "tempo": ("tempo", 3200, "/ready"),
              "gateway": ("gateway", 8000, "/orders")}
    if action in ("gateway", "trace"):
        if not re.fullmatch("[a-f0-9]{32}", trace_id):
            raise ValueError
    elif trace_id is not None:
        raise ValueError
    if action == "trace":
        host, port, path = "tempo", 3200, "/api/traces/" + trace_id
    else:
        host, port, path = routes[action]
    if address is not None:
        ip = IPv4Address(address)
        if str(ip) != address or not ip.is_private or ip.is_loopback:
            raise ValueError
        host = address
    headers = {"traceparent": f"00-{trace_id}-{token_hex(8)}-01"} if action == "gateway" else {}
    client = http.client.HTTPConnection(host, port, timeout=4)
    try:
        start = time.time_ns()
        if address is not None:
            try:
                client.connect()
            except TimeoutError:
                return {"failure": "connect_timeout"}
            except OSError as exc:
                if exc.errno == errno.EHOSTUNREACH:
                    return {"failure": "host_unreachable"}
                raise
        client.request("GET", path, headers=headers)
        response = client.getresponse()
        limit = 512 * 1024 if action == "trace" else 16384
        data = response.read(limit + 1)
        if len(data) > limit:
            raise ValueError
        return dict(status=response.status, body=data.decode(), start=start, end=time.time_ns())
    except ConnectionRefusedError:
        return {"failure": "connection_refused"}
    except socket.gaierror as error:
        if error.errno == socket.EAI_NONAME:
            return {"failure": "name_unavailable"}
        raise
    finally:
        client.close()


if __name__ == "__main__":
    request = json.loads(sys.stdin.buffer.read(512))
    sys.stdout.write(json.dumps(read(**request), ensure_ascii=False, allow_nan=False))
