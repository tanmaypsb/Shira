# Shira

Shira investigates incidents in a controlled e-commerce microservice lab.
It collects evidence from Gateway and Orders, checks what the observations
support and evaluates structured diagnoses. The frozen B6 comparison
selected the **single-call investigator as the V1 default**. Both
architectures solved all four held-out cases, including both supported
causes. LangGraph gained no additional causal diagnosis, so the predefined
gate retained the baseline. [Read the measured results](evaluation/causal/RESULTS.md).

LangGraph remains an evaluated alternative. The [C1 manual investigator](agent/README.md#c1-manual-investigation)
completed a local mock investigation of Gateway `GET /orders`. The host
verified both HTTP responses, the access peer and the new Orders checkout
and read spans. One mock attempt produced a validated healthy diagnosis
with zero provider sends. Operational model accuracy remains unmeasured.

The [C2 opt-in investigator](agent/README.md#c2-opt-in-operational-retrieval)
uses the same evidence checks and adds one approved background summary
from an independently pinned server-backed generation. The local mock
check accepted `reads_database` and a healthy diagnosis in one attempt with
zero external sends. C1 remains available without retrieval. Only incident
evidence can support a diagnosis.

The [C5 live operational acceptance](agent/README.md#c5-live-operational-acceptance)
used three Groq requests across two isolated lab sessions. Both healthy
investigations passed, including one with approved retrieval. A live
investigation identified the stopped Orders service. After explicit
human approval, one Docker start restored the same container. Independent
checks verified readiness, HTTP 200, checkout, read and both synthetic
orders. These observations cover the tested lab scenarios. Production
reliability and general model accuracy remain unmeasured.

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

The C1 offline suite passed **852 tests**, including **55 C1 tests**.
Eight additional Orders instrumentation tests passed in the service image.
Separate model-assisted reviews and regression checks closed six findings
covering comparison, disclosure, scoring, citations, usage and response
consistency. The candidate stops on a valid first answer and allows a
second live attempt only for a recoverable contract error. The paired
runner was tested with mocked HTTP. The owner completed both live splits
with separate authorizations, independent pins and one-use markers.
The four reports passed offline verification, including the development
journal alongside the later held-out directory.

See the [architecture](ARCHITECTURE.md), [progress record](PROGRESS.md),
[causal capture runbook](evaluation/causal/README.md),
[benchmark protocol](evaluation/causal/BENCHMARK.md) and
[LangGraph and paired comparison runbook](evaluation/causal/candidate/README.md).
