
import argparse
import json
import os
import sys
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen


PROMETHEUS_URL = os.getenv(
    "PROMETHEUS_URL",
    "http://localhost:9090",
)

DEFAULT_SERVICE = "orders"
DEFAULT_WINDOW = "2m"
DEFAULT_THRESHOLD_SECONDS = 0.3
DEFAULT_MIN_REQUESTS = 3


def query_prometheus(query: str) -> list[dict]:
    """Run an instant query against Prometheus and return its result vector."""
    url = f"{PROMETHEUS_URL.rstrip('/')}/api/v1/query?{urlencode({'query': query})}"

    try:
        with urlopen(url, timeout=5) as response:
            payload = json.load(response)
    except (HTTPError, URLError, TimeoutError) as exc:
        raise RuntimeError(f"Prometheus query failed: {exc}") from exc

    if payload.get("status") != "success":
        raise RuntimeError(f"Prometheus returned an error: {payload}")

    return payload["data"]["result"]


def detect_latency(
    service: str,
    window: str,
    threshold_seconds: float,
    min_requests: int,
) -> dict:
    """Detect elevated average request latency over a rolling window."""
    selector = f'job="shira-{service}",handler="/orders",method="GET"'

    count_query = (
        f"sum(increase(http_request_duration_seconds_count"
        f"{{{selector}}}[{window}]))"
    )
    duration_query = (
        f"sum(increase(http_request_duration_seconds_sum"
        f"{{{selector}}}[{window}]))"
    )

    count_results = query_prometheus(count_query)
    duration_results = query_prometheus(duration_query)

    if not count_results or not duration_results:
        return {
            "status": "insufficient_data",
            "service": service,
            "window": window,
            "request_count": 0,
            "average_latency_seconds": None,
            "threshold_seconds": threshold_seconds,
            "reason": "No matching request metrics in the selected window.",
        }

    request_count = float(count_results[0]["value"][1])
    duration_increase = float(duration_results[0]["value"][1])

    if request_count < min_requests:
        return {
            "status": "insufficient_data",
            "service": service,
            "window": window,
            "request_count": request_count,
            "average_latency_seconds": (
                duration_increase / request_count if request_count > 0 else None
            ),
            "threshold_seconds": threshold_seconds,
            "reason": f"Need at least {min_requests} requests.",
        }

    average_latency = duration_increase / request_count
    detected = average_latency > threshold_seconds

    return {
        "status": "anomaly" if detected else "normal",
        "service": service,
        "window": window,
        "request_count": request_count,
        "average_latency_seconds": average_latency,
        "threshold_seconds": threshold_seconds,
        "reason": (
            "Average latency exceeded the threshold."
            if detected
            else "Average latency did not exceed the threshold."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Threshold-based Shira request-latency detector."
    )
    parser.add_argument("--service", default=DEFAULT_SERVICE)
    parser.add_argument("--window", default=DEFAULT_WINDOW)
    parser.add_argument(
        "--threshold-ms",
        type=float,
        default=DEFAULT_THRESHOLD_SECONDS * 1000,
    )
    parser.add_argument("--min-requests", type=int, default=DEFAULT_MIN_REQUESTS)
    args = parser.parse_args()

    if args.threshold_ms <= 0 or args.min_requests < 1:
        parser.error("Threshold must be positive and min-requests must be >= 1.")

    try:
        result = detect_latency(
            service=args.service,
            window=args.window,
            threshold_seconds=args.threshold_ms / 1000,
            min_requests=args.min_requests,
        )
    except (RuntimeError, KeyError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
