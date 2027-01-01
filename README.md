# Shira V1

Shira investigates incidents in a controlled e-commerce microservice lab.
An operator selects a lookback window for Gateway `GET /orders`. Shira correlates
the HTTP exchange with Orders telemetry, asks a model for a structured
diagnosis and checks the answer against the original evidence. When causal
evidence is missing, it can report the symptom and leave the cause unresolved.

V1 also supports one recovery action in a separately authorized isolated lab.
A human can approve starting the exact stopped Orders container. Shira then
checks whether the service actually recovered and whether the test data survived.

[Quick start](#quick-start) · [Local investigation](#local-investigation) ·
[Architecture](#architecture) · [Measured results](#measured-results) ·
[Limits](#limits)

## What V1 supports

| Observation | Required evidence | Supported outcome |
| --- | --- | --- |
| Healthy request | Gateway and Orders HTTP 200, successful checkout and read | Healthy, with a cited reference |
| HTTP 500 during checkout | Matching trace and Orders event for a connection failure | Database connectivity failure |
| HTTP 500 during serialization | Successful read followed by a matching exception span and event | Application exception |
| HTTP 500 with incomplete causal evidence | Verified symptom, missing corroboration | Inconclusive cause |
| Missing or ambiguous request evidence | No complete, uniquely attributable view | Stop before inference |
| Gateway HTTP 502 in the isolated recovery lab | Failed Orders connection, removed endpoint, failed direct readiness, exact stopped target and healthy dependencies | Orders process unavailable. The reason it stopped remains unknown. |

The manual investigator supports HTTP 200 and 500. Its default workflow
uses evidence alone. The isolated recovery
workflow handles the narrower 502 scenario. A database outage, serialization
defect, healthy result or inconclusive diagnosis cannot authorize a start.

## Quick start

The public examples use fixtures included in the checkout. They need no
provider key, Docker daemon, model download, benchmark data or owner records.
The examples run the actual restricted workers with mock responses or an
offline HTTP transport. The recovery example uses a fake executor.

### Setup

Use a full Git checkout and run commands from its root as a non-root user.
The verified environment was Arch Linux on WSL2. The workers require
unprivileged user namespaces, `/usr/bin/bwrap`, `/usr/lib` and Linux
`unshare`. Use CPython 3.12 for the agent and a recent `pip` with
`--python` support. Keep the base interpreter installed because the worker
mounts its executable and standard library. The test examples also need
`/usr/bin/python3.14` for the MCP worker.

For a fresh checkout, use the project’s pinned direct dependencies.
Package installation needs access to the wheels. The demonstration itself
runs with external networking disabled.

```bash
python3.12 -m venv --without-pip agent/.venv
pip --python agent/.venv/bin/python install --only-binary=:all: -r agent/requirements-dev.txt
pip --python agent/.venv/bin/python check
```

### See an inconclusive diagnosis

```bash
unshare --user --map-current-user --net env -i HOME="$HOME" PATH=/usr/bin:/bin agent/.venv/bin/python -B -m agent.baseline.investigator --demo
```

The JSON should show `mode=offline_mock`, HTTP 500, `causal_status=inconclusive`,
`root_cause=null` and missing corroboration. The worker checks the projected
request before the mock response is accepted. A failed isolation check
blocks inference.

### Exercise the operational paths

Install the MCP packages in the location mounted by the broker.

```bash
/usr/bin/python3.14 -m venv --without-pip mcp-servers/health/.venv
pip --python mcp-servers/health/.venv/bin/python install --only-binary=:all: mcp==1.30.0 httpx==0.28.1
pip --python mcp-servers/health/.venv/bin/python check
```

Run the focused checks below. They cover the four manual investigation
outcomes, the same cases with a disposable context fixture, synthetic
recovery and the one-use outage continuation. The release check passed
**10 tests**. The context fixture supplies the reviewed summary locally.
It does not query Qdrant.

```bash
unshare --user --map-current-user --net env -i HOME="$HOME" PATH=/usr/bin:/bin agent/.venv/bin/python -B -m pytest -q -p no:cacheprovider --tb=short agent/tests/test_operational.py::test_end_to_end agent/tests/test_operational_rag.py::test_investigate agent/tests/test_recovery.py::test_synthetic_recovery_and_restart agent/tests/test_operational_live.py::test_continue_one_unused_outage
```

The previously verified full agent, capture, baseline and causal regression
run passed **1,070 tests**. See the [agent guide](agent/README.md) for the
remaining checks and the [retrieval guide](rag/README.md) for the separate
CPU environment.

## Local investigation

To investigate real local telemetry with mock inference, use a disposable
WSL2 lab with Docker Desktop integration, Compose v2, Bash and curl.
Use a trusted network. The Compose configuration publishes service ports,
including PostgreSQL, and Alloy reads the Docker socket. Keep this lab
separate from production and sensitive workloads.

For a new lab, create a private `.env` with a generated database password.
The subshell refuses to overwrite an existing file. If you already have a
configured lab, keep its existing database settings.

```bash
(umask 077; set -C; python3.12 -c 'import secrets; print("POSTGRES_DB=shira"); print("POSTGRES_USER=shira"); print("POSTGRES_PASSWORD=" + secrets.token_hex(24))' > .env)
```

Build the local services and start the required application and telemetry
dependencies. Compose selects the instrumented Orders entrypoint.

```bash
docker compose build gateway orders payments inventory
docker compose up -d --no-build --wait --wait-timeout 90 gateway prometheus loki alloy
```

Check readiness before sending traffic. Each endpoint should return HTTP 200.

```bash
for url in http://127.0.0.1:8000/health http://127.0.0.1:8001/health http://127.0.0.1:9090/-/ready http://127.0.0.1:3100/ready http://127.0.0.1:3200/ready; do
  curl -fsS --max-time 5 -o /dev/null -w '%{http_code} %{url_effective}\n' "$url" || break
done
```

Send **one** ordinary request to the quiet lab. Allow time for ingestion,
then investigate the last 30 seconds. The CLI reads telemetry and emits a
`c1-operational-v1` JSON report. It does not inject faults or create traffic.

```bash
curl -fsS --max-time 10 -o /dev/null -w 'Gateway HTTP %{http_code}\n' http://127.0.0.1:8000/orders
sleep 19
env -u GROQ_API_KEY agent/.venv/bin/python -B -m agent.operational --lookback-seconds 30 --mock
```

For a healthy result, look for `collection=ready`, `validation=accepted`,
`diagnosis.outcome=healthy`, one attempt and zero wire sends. An empty or
ambiguous Tempo search, delayed telemetry or missing operation spans can
prevent inference. A null investigation means no model attempt occurred.
Inspect the source statuses and evidence gap before drawing conclusions.
The supported lookback is 1–45 seconds. Short windows may lack two usable
Prometheus scrapes, and an absent 5xx series does not establish zero errors.

The manual CLI also offers explicit `--live` mode for a single Groq call.
It requires separate approval for disclosure, cost and quota, and a
host-only credential. The public demonstration uses `--mock`.

When finished, stop the services in your disposable Compose project with
`docker compose stop`. This retains its volumes.

## Architecture

```mermaid
flowchart TD
    A[Manual incident scope] --> B[Host evidence broker]
    B --> C[Health, Metrics, Logs and Traces MCP]
    C --> D[Correlate HTTP, access records and operation spans]
    D --> E[Typed evidence and opaque citations]
    R[Optional approved retrieval] --> E
    E --> F[Networkless worker verifies request]
    F --> G[Host sends one structured request]
    G --> H[Host validates diagnosis and citations]
    H --> I[Investigation report]
    I --> J[Separate isolated lab eligibility check]
    J --> K[Exact proposal and human approval]
    K --> L[Durable claim and one fixed Docker start]
    L --> M[Independent recovery verification]
```

- **Collection.** FastAPI services use PostgreSQL and OpenTelemetry.
  Prometheus, Loki and Tempo provide metrics, logs and traces. The host
  controls the allowed endpoints and binds trace lookup to the discovered
  request. The isolated recovery collector also checks the container and
  network identity independently.
- **Investigation.** The worker verifies the allowlisted projection in a
  networkless Bubblewrap sandbox. The trusted host owns provider access.
  The default is one structured call, no tools, no retry and no
  reconsideration. The host resolves citations and checks their meaning.
  Raw telemetry, credentials, private identifiers and evaluator judgments
  stay outside the model request. The investigator has no Docker, shell,
  Code MCP or Git MCP authority.
- **Optional retrieval.** [C2](agent/README.md#c2-opt-in-operational-retrieval)
  uses CPU E5 embeddings, Qdrant, BM25 and reciprocal rank fusion. It
  requires an approved corpus and independently retained generation and
  manifest bindings. The host verifies the vector inventory before and
  after search. Only a reviewed summary can enter the request. Context
  citations use `ctx_` and cannot replace `ev_` incident citations.
  [Provisioning and policy](rag/README.md) are separate from the default
  workflow.
- **Recovery.** The [C4 runbook](agent/README.md#c4-isolated-orders-recovery)
  requires a dedicated rootless Docker lab, a fresh report, the exact
  target and explicit local approval. The owner independently retains
  the report and approval digests. A durable claim and wire record
  precede the fixed Engine start. The two-minute freshness window starts
  at capture close. Uncertain delivery requires read-only reconciliation.
  An acknowledgement alone cannot establish recovery.

The executor limits dispatch to one attempt under trusted local ownership,
exclusive lab control and a preserved registry. The Engine cannot atomically
combine the final inspection and start. Local pins protect consistency
under those assumptions. The model cannot grant approval or change scope.

## Measured results

### Architecture selection

The [B6 comparison](evaluation/causal/RESULTS.md) used eight independent
incidents across development and held-out splits. Running both architectures
on the same frozen views produced 16 evaluations. Each split contained
two distinguishable HTTP 500 failures, a healthy control and a limited
view requiring causal abstention.

| Investigator | Split | Supported causes | Correct abstention | Total tokens | Median end-to-end ms |
| --- | --- | ---: | ---: | ---: | ---: |
| Single-call | Development | 2/2 | 1/1 | 6,189 | 1,832.92 |
| LangGraph | Development | 2/2 | 1/1 | 6,049 | 1,663.13 |
| Single-call | Held-out | 2/2 | 1/1 | 6,352 | 1,405.11 |
| LangGraph | Held-out | 2/2 | 1/1 | 5,962 | 1,653.78 |

Every run completed 4/4 cases, classified symptoms and health correctly
in 4/4, resolved 8/8 citations and passed semantic support in 4/4.
There were zero unsupported causes, healthy false positives or operational
failures. Across the four runs, 16 sends consumed 24,552 tokens.

The frozen policy required at least one additional supported causal
diagnosis. The baseline reached 2/2, and all four held-out cases tied.
LangGraph had zero causal gain. It used fewer total held-out tokens, but
its median was 1,514 versus 1,513 and its median latency was higher.
Neither live split triggered reconsideration. The single-call investigator
remains the default, with LangGraph retained as an evaluated alternative.

The earlier [B5 pilot](PROGRESS.md#b5-closed--measured-one-call-baseline)
completed four of 12 cases. Eight operational failures included six
generic validation failures. Those results remain part of the record.

### Isolated recovery and live acceptance

| Check | Inference | Actual Docker dispatches | Independent recovery verification |
| --- | --- | ---: | ---: |
| C4 | One mock investigation | 1 | 14.593 s |
| C5 | One live outage investigation | 1 | 9.272 s |

Both runs required a human to approve the exact proposal and retain the
approval pin. Each verified the same running container, direct readiness,
a fresh correlated HTTP 200, checkout, read, healthy peers and both
unchanged synthetic orders. Verification times exclude owner review.
Both completed scoped cleanup.

[C5](agent/README.md#c5-live-operational-acceptance) used three live
`openai/gpt-oss-120b` requests with medium reasoning and zero retries.
The healthy checks consumed 1,118 and 1,292 tokens. The stopped Orders
investigation consumed 1,418. All three diagnoses passed validation.
Total consumption was **3,828 tokens** against **21,233 reserved**.
The approved context lookup took **44.794 seconds** separately from
the 994 ms provider call. The same outage trace also exercised C1’s
pre-inference rejection of a missing Orders server span, with zero
additional sends.

The first lab expired after the two healthy calls. A separately authorized
continuation bound the original receipts and closed journal to a new lab
for the unused outage request. The owner attested to free-tier eligibility,
quota and exclusive use. Billing and remaining quota were not independently
verified with the provider.

## Limits

- Four held-out cases and three live acceptance requests cover familiar
  mechanisms. They cannot establish general accuracy, statistical
  significance, live abstention or production reliability. The benchmark
  review was model-assisted. Logs and spans share instrumentation.
- The production inventory fingerprint changed across a WSL interruption
  during C5. The cause remains unresolved. Production services were
  stopped at both checks. The second lab’s inventory matched before and
  after cleanup.
- Direct application dependencies are pinned. Transitive packages, base
  images and mutable infrastructure tags limit build reproducibility.
- Production remediation, automatic patching and PR generation are deferred.
  The supported recovery action is restricted to the isolated Orders lab.

[Architecture and decisions](ARCHITECTURE.md) · [Progress and failure record](PROGRESS.md) ·
[Agent runbooks](agent/README.md) · [Benchmark protocol](evaluation/causal/BENCHMARK.md)
