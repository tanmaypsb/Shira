import argparse
import json
import os
import re
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen


LOKI_URL = os.getenv("LOKI_URL", "http://localhost:3100")

DEFAULT_SERVICE = "orders"
DEFAULT_WINDOW = "5m"
DEFAULT_LIMIT = 500

# Match evidence in the actual log message rather than relying only on
# detected_level, because HTTP 500 access logs may still be labelled "info".
ERROR_PATTERNS = {
    "http_5xx": re.compile(
        r'"\s*[A-Z]+\s+\S+\s+HTTP/\d(?:\.\d)?"\s+5\d\d\b'
        r'|\bHTTP/\d(?:\.\d)?\s+5\d\d\b',
        re.IGNORECASE,
    ),
    "timeout": re.compile(
        r"\b(timeout|timed out|deadline exceeded)\b",
        re.IGNORECASE,
    ),
    "database_connection_failure": re.compile(
        r"(database|postgres|postgresql|sqlalchemy).{0,80}"
        r"(connection refused|could not connect|connection failed|"
        r"connection error|connection timeout)",
        re.IGNORECASE,
    ),
}


def query_loki(
    service: str,
    window: str,
    limit: int = DEFAULT_LIMIT,
) -> list[dict]:
    """Query Loki and flatten returned log streams into timestamped entries."""
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", service):
        raise ValueError("Service must contain only letters, digits, '_' or '-'.")

    if not re.fullmatch(r"\d+[smhd]", window):
        raise ValueError("Window must look like 30s, 5m, 2h, or 1d.")

    if not 1 <= limit <= 5000:
        raise ValueError("Limit must be between 1 and 5000.")

    query = f'{{project="shira",service="{service}"}}'
    params = urlencode(
        {
            "query": query,
            "since": window,
            "limit": str(limit),
            "direction": "backward",
        }
    )
    url = f"{LOKI_URL.rstrip('/')}/loki/api/v1/query_range?{params}"

    try:
        with urlopen(url, timeout=5) as response:
            payload = json.load(response)
    except (HTTPError, URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Loki query failed: {exc}") from exc

    if payload.get("status") != "success":
        raise RuntimeError(f"Loki returned an error: {payload}")

    data = payload.get("data")
    if not isinstance(data, dict) or data.get("resultType") != "streams":
        raise RuntimeError("Loki returned an unexpected result structure.")

    streams = data.get("result")
    if not isinstance(streams, list):
        raise RuntimeError("Loki response is missing the stream list.")

    entries = []
    for stream in streams:
        if not isinstance(stream, dict):
            continue

        labels = stream.get("stream", {})
        values = stream.get("values", [])
        if not isinstance(labels, dict) or not isinstance(values, list):
            continue

        for value in values:
            if (
                isinstance(value, list)
                and len(value) == 2
                and isinstance(value[0], str)
                and isinstance(value[1], str)
            ):
                entries.append(
                    {
                        "timestamp_ns": value[0],
                        "timestamp": int(value[0]) / 1_000_000_000,
                        "service": labels.get("service", service),
                        "message": value[1],
                    }
                )

    return entries


def detect_log_anomalies(
    service: str,
    window: str,
    limit: int = DEFAULT_LIMIT,
) -> dict:
    """Find known error patterns in logs returned by Loki."""
    entries = query_loki(service=service, window=window, limit=limit)

    if not entries:
        return {
            "status": "insufficient_data",
            "service": service,
            "window": window,
            "entries_scanned": 0,
            "matches": [],
            "reason": "No log entries found in the selected window.",
        }

    matches = []
    counts = {name: 0 for name in ERROR_PATTERNS}

    for entry in entries:
        matched_patterns = [
            name
            for name, pattern in ERROR_PATTERNS.items()
            if pattern.search(entry["message"])
        ]
        if not matched_patterns:
            continue

        for name in matched_patterns:
            counts[name] += 1

        matches.append(
            {
                **entry,
                "patterns": matched_patterns,
            }
        )

    return {
        "status": "anomaly" if matches else "normal",
        "service": service,
        "window": window,
        "entries_scanned": len(entries),
        "match_count": len(matches),
        "pattern_counts": counts,
        "matches": matches,
        "reason": (
            "Known error patterns were found in log messages."
            if matches
            else "No known error patterns were found in the returned logs."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Detect known error patterns in Shira service logs via Loki."
    )
    parser.add_argument("--service", default=DEFAULT_SERVICE)
    parser.add_argument("--window", default=DEFAULT_WINDOW)
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT)
    args = parser.parse_args()

    try:
        result = detect_log_anomalies(
            service=args.service,
            window=args.window,
            limit=args.limit,
        )
    except (RuntimeError, ValueError, KeyError, TypeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
