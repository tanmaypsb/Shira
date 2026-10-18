
import json
import sys
from collections import Counter
from pathlib import Path

from jsonschema import Draft202012Validator


ROOT = Path(__file__).resolve().parent.parent
SCHEMA_PATH = ROOT / "evaluation" / "benchmark_schema.json"
BENCHMARK_PATH = ROOT / "evaluation" / "benchmark.jsonl"


def main() -> int:
    with SCHEMA_PATH.open(encoding="utf-8") as file:
        schema = json.load(file)

    validator = Draft202012Validator(
        schema,
        format_checker=Draft202012Validator.FORMAT_CHECKER,
    )

    records = []
    errors = []

    with BENCHMARK_PATH.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append(f"Line {line_number}: invalid JSON: {exc}")
                continue

            records.append(record)

            for error in validator.iter_errors(record):
                errors.append(
                    f"Line {line_number}: "
                    f"{'.'.join(map(str, error.absolute_path)) or '<root>'}: "
                    f"{error.message}"
                )

    fault_ids = [record.get("fault_id") for record in records]
    duplicates = [
        fault_id
        for fault_id, count in Counter(fault_ids).items()
        if count > 1
    ]

    if duplicates:
        errors.append(f"Duplicate fault IDs: {duplicates}")

    print(f"Records checked: {len(records)}")
    print(f"Unique fault IDs: {len(set(fault_ids))}")
    print(f"Schema and integrity errors: {len(errors)}")

    for error in errors:
        print(f"ERROR: {error}")

    if errors:
        print("VALIDATION FAILED")
        return 1

    print("VALIDATION PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
