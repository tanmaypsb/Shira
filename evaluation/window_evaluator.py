"""Calculate detector performance from explicitly labelled observation windows."""

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OBSERVATIONS_PATH = ROOT / "window_observations.jsonl"

VALID_TRUTHS = {"normal", "fault_present"}
VALID_PREDICTIONS = {"normal", "anomaly", "insufficient_data"}


def load_observations(path=OBSERVATIONS_PATH):
    """Load and validate labelled detector windows from JSONL."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} does not exist. Collect labelled windows first."
        )

    observations = []
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on line {line_number}: {exc}"
                ) from exc

            required = {"detector", "truth", "prediction"}
            missing = required - record.keys()
            if missing:
                raise ValueError(
                    f"Line {line_number} is missing fields: {sorted(missing)}"
                )

            if record["detector"] not in {"metric", "log"}:
                raise ValueError(
                    f"Line {line_number}: unsupported detector "
                    f"{record['detector']!r}"
                )

            if record["truth"] not in VALID_TRUTHS:
                raise ValueError(
                    f"Line {line_number}: invalid truth {record['truth']!r}"
                )

            if record["prediction"] not in VALID_PREDICTIONS:
                raise ValueError(
                    f"Line {line_number}: invalid prediction "
                    f"{record['prediction']!r}"
                )

            observations.append(record)

    return observations


def calculate_metrics(observations):
    """Calculate confusion counts and rates, excluding insufficient data."""
    results = {}

    for detector in ("metric", "log"):
        rows = [
            row for row in observations
            if row["detector"] == detector
        ]

        counts = Counter()
        excluded = 0

        for row in rows:
            prediction = row["prediction"]
            if prediction == "insufficient_data":
                excluded += 1
                continue

            positive_truth = row["truth"] == "fault_present"
            positive_prediction = prediction == "anomaly"

            if positive_truth and positive_prediction:
                counts["TP"] += 1
            elif positive_truth and not positive_prediction:
                counts["FN"] += 1
            elif not positive_truth and positive_prediction:
                counts["FP"] += 1
            else:
                counts["TN"] += 1

        tp = counts["TP"]
        fp = counts["FP"]
        fn = counts["FN"]
        tn = counts["TN"]

        results[detector] = {
            "labelled_windows": len(rows),
            "evaluated_windows": tp + fp + fn + tn,
            "excluded_insufficient_data": excluded,
            "TP": tp,
            "FP": fp,
            "TN": tn,
            "FN": fn,
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None,
            "false_positive_rate": (
                fp / (fp + tn) if fp + tn else None
            ),
        }

    return results


def main():
    observations = load_observations()
    print(json.dumps({
        "source": str(OBSERVATIONS_PATH),
        "observations": len(observations),
        "metrics": calculate_metrics(observations),
    }, indent=2))


if __name__ == "__main__":
    main()
