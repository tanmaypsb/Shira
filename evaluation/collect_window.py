"""Collect one explicitly labelled observation from a live Shira detector."""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from detection_recorder import DEFAULT_PATH  # noqa: E402
from log_detector import detect_log_anomalies  # noqa: E402
from metric_detector import detect_latency  # noqa: E402

OUTPUT_PATH = ROOT / "window_observations.jsonl"


def main():
    parser = argparse.ArgumentParser(
        description="Collect one labelled live detector observation."
    )
    parser.add_argument("--detector", choices=["metric", "log"], required=True)
    parser.add_argument(
        "--truth",
        choices=["normal", "fault_present"],
        required=True,
        help="Known ground truth for the observation window.",
    )
    parser.add_argument(
        "--confirm-clean",
        action="store_true",
        help="Confirm the selected window has been checked for contamination.",
    )
    parser.add_argument("--service", default="orders")
    args = parser.parse_args()

    if not args.confirm_clean:
        parser.error(
            "Inspect the selected window for prior faults/errors, then pass "
            "--confirm-clean. This prevents accidental mislabelling."
        )

    if args.detector == "metric":
        result = detect_latency(
            service=args.service,
            window="2m",
            threshold_seconds=0.3,
            min_requests=3,
        )
    else:
        result = detect_log_anomalies(
            service=args.service,
            window="5m",
            limit=500,
        )

    record = {
        "observed_at": datetime.now(timezone.utc).isoformat(),
        "detector": args.detector,
        "service": args.service,
        "truth": "fault_present" if args.truth == "fault_present" else "normal",
        "prediction": result["status"],
        "evidence": result,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, sort_keys=True) + "\n")

    print(json.dumps(record, indent=2))
    print(f"\nRecorded observation in: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
