"""Integration tests for Shira's eight fault-injection types.

Prerequisites:
- Orders service running at http://localhost:8001
- Fault injector running at http://127.0.0.1:8090
"""

import time
import httpx

BASE = "http://127.0.0.1:8090"
ORDERS = "http://localhost:8001"

TESTS = [
    ("latency", {"delay_ms": 500}, 200),
    ("http_500", {"status_code": 500}, 500),
    ("dependency_timeout", {"timeout_ms": 1000}, 504),
    ("service_unavailable", {}, 503),
    ("slow_database", {"delay_ms": 200}, 200),
    ("database_connection_failure", {}, 503),
    ("rate_limit", {"retry_after_seconds": 3}, 429),
    (
        "intermittent_failure",
        {"failure_probability": 1.0, "status_code": 503},
        503,
    ),
]


def main():
    failures = []

    with httpx.Client(timeout=15) as client:
        for fault_type, config, expected_status in TESTS:
            fault_id = None
            test_failed = False

            try:
                payload = {
                    "fault_type": fault_type,
                    "target_service": "orders",
                    **config,
                }

                activation = client.post(f"{BASE}/faults", json=payload)
                if activation.status_code != 201:
                    print(
                        f"FAIL {fault_type}: activation HTTP "
                        f"{activation.status_code}: {activation.text}"
                    )
                    failures.append(fault_type)
                    continue

                fault_id = activation.json()["fault"]["fault_id"]

                start = time.monotonic()
                response = client.get(f"{ORDERS}/orders")
                elapsed = time.monotonic() - start

                passed = response.status_code == expected_status

                if fault_type == "latency":
                    passed = passed and elapsed >= 0.45

                if fault_type == "rate_limit":
                    passed = (
                        passed
                        and response.headers.get("Retry-After") == "3"
                    )

                detail = f"HTTP {response.status_code}"
                if fault_type == "latency":
                    detail += f", duration {elapsed:.3f}s"

                print(
                    f"{'PASS' if passed else 'FAIL'} {fault_type}: "
                    f"expected HTTP {expected_status}; got {detail}"
                )

                if not passed:
                    failures.append(fault_type)
                    test_failed = True

            except Exception as exc:
                print(f"FAIL {fault_type}: {exc}")
                failures.append(fault_type)
                test_failed = True

            finally:
                if fault_id:
                    try:
                        result = client.delete(f"{BASE}/faults/{fault_id}")
                        if result.status_code != 200:
                            print(
                                f"FAIL cleanup {fault_type}: "
                                f"HTTP {result.status_code}: {result.text}"
                            )
                            failures.append(f"{fault_type} cleanup")
                    except Exception as exc:
                        print(f"FAIL cleanup {fault_type}: {exc}")
                        failures.append(f"{fault_type} cleanup")

    # Verify no fault remains active in the central injector.
    try:
        response = httpx.get(f"{BASE}/faults", timeout=10)
        active = response.json().get("active_faults", [])
        if response.status_code != 200 or active:
            print(f"FAIL final cleanup: active faults remain: {active}")
            failures.append("final cleanup")
        else:
            print("PASS final cleanup: no active faults")
    except Exception as exc:
        print(f"FAIL final cleanup verification: {exc}")
        failures.append("final cleanup verification")

    print("\nResult:", "ALL PASSED" if not failures else f"FAILED: {failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
