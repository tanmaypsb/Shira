# Shira

Shira investigates incidents in a controlled e-commerce microservice lab.
It collects evidence from Gateway and Orders, checks what the observations
support and evaluates structured diagnoses. The B6 causal benchmark is
frozen. The single-call and LangGraph investigators each completed all four
live development cases correctly, including both supported causes and the
required abstention. Both used one request per case. The held-out comparison
awaits owner approval and independent pins.

## What the benchmark measures

Both fault mechanisms produce HTTP 500. Stopping the isolated PostgreSQL
instance causes a checkout failure. A private Orders variant raises a
serialization exception after a successful checkout and read. The capture
controller verifies impact, recovery and cleanup. The published application
source stays outside the intervention.

Eight independent captures form two four-case splits for development and
held-out evaluation. Each includes both mechanisms, a healthy control and
a separate limited-evidence case. The limited view preserves the symptom
and withholds causal records. The expected behavior is explicit uncertainty.

The trusted evaluator keeps raw telemetry and judgments private. A fresh
networkless worker receives typed operational facts and opaque citations.
The host verifies the request and checks the answer against the original
evidence. It recomputes scores from bound receipts, counting citation
existence separately from semantic support.

The causal-first comparison requires a gain in supported diagnoses without
lower overall correctness or more safety and operational failures. It
also limits median tokens, latency and attempts. Four held-out cases cover
familiar mechanisms. They cannot establish statistical significance,
generalization to unfamiliar faults or production accuracy.

## Offline verification

Use the existing agent environment and Bubblewrap user namespaces.

```bash
agent/.venv/bin/python -B -m pytest -q -p no:cacheprovider --tb=short agent/tests evaluation/capture/tests/test_capture.py evaluation/baseline/tests evaluation/causal/tests
```

The offline suite passed **774 tests**, including **37 paired-run tests**.
Separate model-assisted reviews and regression checks closed six findings
covering comparison, disclosure, scoring, citations, usage and response
consistency. The candidate stops on a valid first answer and allows a
second live attempt only for a recoverable contract error. The paired
runner was tested with mocked HTTP. Held-out execution requires separate
authorization, independent pins, durable one-use markers and operator
verification of zero-cost eligibility and quota.

See the [architecture](ARCHITECTURE.md), [progress record](PROGRESS.md),
[causal capture runbook](evaluation/causal/README.md),
[benchmark protocol](evaluation/causal/BENCHMARK.md) and
[LangGraph and paired comparison runbook](evaluation/causal/candidate/README.md).
