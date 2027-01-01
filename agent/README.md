# Investigation Agent foundation and baseline

This package provides an async LLM boundary. Each investigation creates one
`LLM` session and shares it across concurrent requests. The session controls
request attempts, token reservations, retries, validation and telemetry.
The provider performs one attempt. The response contains validated data for
the caller. Tool calls never execute here.

## Environment

From the repository root, use the existing managed Python 3.12 interpreter
to create an independent environment. The virtual environment is ignored.
The interpreter must remain available at its original path.

```bash
rag/.venv/bin/python -B -m venv --without-pip agent/.venv
pip --python agent/.venv/bin/python install --only-binary=:all: -r agent/requirements-dev.txt
pip --python agent/.venv/bin/python check
agent/.venv/bin/python -B -m pytest -q -p no:cacheprovider agent/tests
```

The runtime pins are in `requirements.txt`. LangChain Core 1.9.6, LangSmith
0.18.3 and Pydantic 2.14.4 match RAG. LangChain Groq 1.2.1, Groq 1.7.0 and
HTTPX 0.28.1 provide the async transport. LangGraph 1.3.6 is available for
the evaluated alternative. OpenTelemetry API 1.46.2 works without an exporter.
The development environment adds Pytest 9.2.0 and OpenTelemetry SDK 1.46.2
for in-memory span checks. The isolated environment keeps the CPU PyTorch
and retrieval dependencies in RAG. Agent tests block DNS and socket connections.

## Interface

```python
import asyncio
from agent.config import Settings
from agent.contracts import Message, Reply, Request, Usage
from agent.llm import LLM
from agent.offline import MockProvider

mock = MockProvider(Reply(finish="stop", text="blue", usage=Usage(prompt=9, completion=1, total=10)))
session = LLM(mock, Settings())
result = asyncio.run(session.complete(Request((Message("user", "Name a color."),))))
```

`contracts.py` defines the provider protocol, requests, normalized replies,
completion metadata and error categories. Use `Request(messages)` for text,
`Request(messages, schema=MySchema)` for strict JSON or
`Request(messages, tools=(Tool("name", "description", Arguments),))` for
native calls. Schemas inherit `Schema` and use required fields, strict types
and forbidden extras. Use simple JSON-compatible object schemas supported
by Groq. Structured output and tools are mutually exclusive. Tool mode
allows a regular text response. Calls carry an ID, declared name and validated
arguments. Unknown names, duplicate IDs, invalid JSON, duplicate fields,
empty output, truncation and failed validation raise typed errors. No repair
request runs automatically. The caller must validate future tool permissions
and evidence separately.

`offline.py` supplies a scripted mock and ordered replay. The mock consumes
`Reply` or `LLMError` outcomes. Replay reads a trusted synthetic JSON file
with `version: 1` and `entries` containing `request_sha256` and `reply`.
The fingerprint hashes canonical JSON over the ordered messages and optional
schema or tool definitions. A mismatch leaves the entry available. Exhaustion
is explicit. See `tests/fixtures/replay-v1.json` for the three synthetic
requests from `smoke.py`. Future recordings require a separate review and
sanitization step. Avoid credentials, evidence, original prompts, hidden
reasoning and identifiable data. A hash of a sensitive prompt can still
permit guessing. There is no live recorder.

## Configuration and accounting

Use `Settings()` or `Settings.from_env()`. The latter reads only the
following names with the prefix `SHIRA_LLM_`.

| Suffix | Default | Meaning |
| --- | --- | --- |
| MODEL | openai/gpt-oss-120b | Approved model only |
| REASONING_EFFORT | medium | low, medium or high |
| MAX_COMPLETION_TOKENS | 1024 | Per-attempt output limit, 1–32768 |
| TIMEOUT_SECONDS | 30 | Per-attempt deadline, up to 120 |
| MAX_ATTEMPTS | 10 | Total attempt cap, 1–10 |
| MAX_TOKENS | 32000 | Local token budget, above the completion limit |
| MAX_RETRIES | 2 | Additional attempts per call, 0–4 |
| MAX_RETRY_DELAY | 8 | Maximum wait in seconds, up to 60 |

Aim for three to five calls. At 2,048 input tokens and the full 1,024-token
output allowance per call, that would use 9,216–15,360 tokens before retries.
This is an illustration, not measured incident consumption. The configurable
32,000-token ceiling leaves room for growing context and uncertain attempts.
`budget.py` reserves one attempt and the
estimated input plus the full completion cap under one lock. The estimate
uses the ASCII JSON byte length of the request with schemas and tools, plus
256 framing bytes and 32 per message. It is a conservative heuristic.
Provider-side tokenization and hidden framing can differ. Every retry takes
a new reservation. Failed, timed-out or cancelled attempts remain charged.
Incomplete, malformed or inconsistent usage retains each component's
reservation independently. The charge uses the larger of the input estimate
and reported prompt count, plus the largest of the output allowance,
completion count and reasoning count. A higher reported total takes precedence.
Complete usage replaces the reservation with reported totals. Reasoning counts are a subset of
completion tokens when available. `session.budget.totals` reports observed
counts, unknown usage attempts and the effective charge. If a reported
overrun occurs, the session raises budget exhaustion and blocks new work.

The hard attempt cap applies to calls through a shared session. Direct
adapter calls bypass the session. A local reservation can count a failure
before transmission. The token budget cannot guarantee exact remote usage
or prevent all overruns if the estimate is low. There is no cross-process,
organization-wide or daily quota ledger. Keep the Groq account on a free
plan with billing disabled. The software cannot verify account billing.

`llm.py` retries timeouts, temporary failures and rate limits with bounded
exponential jitter. Valid Retry-After guidance sets the minimum wait.
Guidance beyond the configured maximum ends the call. Authentication,
permission, invalid request, unsupported feature, quota, malformed response,
validation and local budget errors stop immediately. Cancellation propagates.
SDK retries and redirects are disabled. `groq.py` restricts sends to one POST
per attempt at the fixed Groq endpoint and checks the wire response before
LangChain can normalize it. Only numeric remaining-request and remaining-token
headers are retained. The adapter extracts available usage before classifying
HTTP errors. It preserves valid counts even when another field is malformed.
Unknown or absent usage is never assumed free.

## Privacy and smoke verification

Only `GroqProvider` reads `GROQ_API_KEY` from the process environment. Use
the current rotated key from a secret manager or a private shell session.
For an interactive Bash session, use `read -rs GROQ_API_KEY` followed by
`export GROQ_API_KEY`. Avoid shell history, command arguments, tracked files,
debug logging and external callbacks. The adapter rejects Groq custom
headers, gateway overrides and debug logging. The key uses `SecretStr`.
The adapter requests `include_reasoning=false` and omits `reasoning_format`.
It rejects unexpected reasoning fields and common reasoning tags. No raw
provider error body, authorization header or reasoning is recorded.

`telemetry.py` emits a span and counters for attempts and token counts, plus
a duration histogram. Labels are limited to provider, model, outcome and
token kind. Spans include retries and budget exhaustion. No prompts, tool
arguments, responses or exception bodies enter telemetry. Automatic LangSmith
tracing is disabled around calls. Host-configured exporters, enclosing
callbacks and automatic HTTP instrumentation remain under host control.
Future deployment can route sanitized spans to Tempo and metrics to Prometheus
through the existing OpenTelemetry infrastructure.

Only run this command with explicit authorization and a verified free account.

```bash
agent/.venv/bin/python -B -m agent.smoke --live
```

The fixed probes request a color as text, strict JSON and a synthetic tool
call. The command permits at most three attempts with retries disabled and
stops on the first failure. It prints only safe metadata. No repository
files, logs, incidents or benchmark labels are sent. The text probe now
requires the single word `blue` after trimming whitespace and folding case.
The original text probe required nonempty content. The owner's live run
therefore confirms text completion, but its sanitized output cannot confirm
the exact word. Offline tests cover the stronger assertion. The successful
request format, structured validation and tool-call validation are unchanged.

The owner ran the three live probes against `openai/gpt-oss-120b` with
medium reasoning effort and `include_reasoning=false`. Codex used the
reported results and made no additional requests.

| Probe | Finish | Prompt | Completion | Total | Reasoning | Remaining requests | Remaining tokens | Latency ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Text | stop | 78 | 53 | 131 | 43 | 99 | 7508 | 435.6 |
| Schema | stop | 171 | 91 | 262 | 74 | 98 | 7356 | 611.6 |
| Tool | tool_calls | 133 | 44 | 177 | 16 | 97 | 7184 | 511.3 |

Three requests used 382 prompt and 188 completion tokens, 570 total.
The 133 reasoning tokens are included in completion usage. Aggregate
reported latency was 1,558.5 ms and the mean was 519.5 ms. The headers
are snapshots. Groq documents remaining requests per day and remaining
tokens per minute. Account-wide quotas and billing remain independently
unverified. The policy is zero monetary cost with no paid fallback.

Groq documents strict schema support for GPT-OSS 120B and separate tool
use. The documented reasoning controls and rate headers informed the adapter.
[Structured outputs](https://console.groq.com/docs/structured-outputs)
[Reasoning](https://console.groq.com/docs/reasoning)
[Tool calling](https://console.groq.com/docs/tool-use/local-tool-calling)
[Rate limits](https://console.groq.com/docs/rate-limits)
[API reference](https://console.groq.com/docs/api-reference)

## Baseline B1 evidence boundary

Run the focused suite from the repository root with the existing agent
environment. B1 imports the lightweight `rag.policy` module from the checkout.
The agent environment needs no additional packages.

```bash
agent/.venv/bin/python -B -m pytest -q -p no:cacheprovider agent/tests/test_baseline.py
agent/.venv/bin/python -B -m pytest -q -p no:cacheprovider agent/tests
pip --python agent/.venv/bin/python check
```

Use `Incident.parse` and `Observation.parse` on untrusted Python data. Use
UTC-aware datetimes and an opaque UUID4 hex incident ID generated locally.
The strict contracts reject extra fields and expose only a generic
`BoundaryError` on invalid input. Keep raw Pydantic diagnostics local.
Service, method and route combinations follow the current application
routes. A route template describes an observation, with no permission
to issue a request. The 15-minute window bounds stale evidence while
accommodating the existing five-minute metric lookback.

The future collector must call `authorize_operation` before dispatch and
restrict arguments to the current incident. The permitted pairs are
listed below.

| Source | Operations |
| --- | --- |
| Health | `check_service_health` |
| Metrics | `query_shira_metrics` |
| Logs | `query_shira_logs` |
| Traces | `search_traces`, `get_trace_by_id` |
| RAG | `approved_retrieval` |

All other pairs fail closed, including Code, Git, injection controls,
evaluation, shell, filesystem, environment and remediation access.
The future collector must bind trace lookup to a current, authorized
search result. It must normalize raw responses locally, generate opaque
IDs and resolve provenance in a private store. `Observation.seal()`
binds the normalized record to its SHA-256 digest. This detects accidental
changes. Authenticity depends on the trusted collector and storage.

Only `observed` records carry facts. `empty`, `unavailable`, `rejected`
and `failed` remain distinct and cannot support a claim. Normalize
Prometheus duration values to milliseconds, rates to requests per second
and counts to window totals. Preserve the actual interval. Logs and traces
must match the incident route and method when specified. Only the gateway
may claim a downstream application relationship, and its route must match.
Trace searches supply durations only. HTTP status and dependency facts
require complete trace lookup.

`disclose(incident, evidence)` revalidates the immutable evidence tuple
and returns a structured `Request` with a typed cloud projection. It
excludes raw bodies, headers, logs, attributes, credentials, SQL, local
paths, trace IDs, correlation hashes, absolute timestamps, incident IDs
and provenance. The cloud receives time offsets and opaque evidence IDs.
The final marker scan supplements the allowlist. It cannot detect all
secrets or prompt injections. Keep raw inputs and validation details
out of logs, traces and externally configured callbacks.

RAG disclosure defaults to denial. A trusted host may configure
`ReviewedRag` using the full approved payload map and separately reviewed
chunk, content hash and behavioral summary tuples. B1 checks the existing
125-document fingerprint, Stage 1 policy, revision, source blob, service,
line range and text hash. Only the reviewed summary enum can leave the
host. Raw excerpts, historical changes and configuration text are denied.
There are no production cloud approvals in B1. A future corpus change
requires explicit review and a new pin.

Use `validate_diagnosis(incident, evidence, diagnosis)` on the same tuple
and with the same policy and limits used for disclosure. A 503 can support
an HTTP error with an inconclusive cause. A causal assertion requires
distinct log and trace provenance, matching request correlation and
status, overlapping intervals, source-specific events and the required
dependency relationship. A status or duration alone is insufficient.
Healthy requires an affirmative health check, at least three requests,
zero 5xx rate, a positive mean duration of at most 300 ms and a successful
route observation when applicable. A dependency span cannot establish the
service's HTTP response or route success. A zero request rate across the
full window contradicts positive traffic and blocks a healthy outcome.
These are conservative pilot rules. Typed checks cannot establish that
the upstream normalization was accurate or that a cause is definitive.
Use `OperationalFailure` for execution failures separately from diagnosis.

`Limits` caps a bundle at 16 evidence records and 20 facts per source.
Both the 12 KiB request ceiling and the 12,000 input estimate include
the serialized message, schema and Stage 1 framing allowance. Oversized
bundles fail without truncation. The estimate is a heuristic for the
provider-neutral request. B3 must check the final prompt and provider
envelope, enforce the collection deadline and source-call cap, and
configure one attempt, zero retries and a 1,024-token completion limit.
B1 performs no collection or inference. Direct calls to the generic
LLM and MCP interfaces remain outside this application boundary.

## B3 one-call investigation

Run from the repository root on WSL with the existing agent Python 3.12
environment and unprivileged Bubblewrap namespaces. The worker needs
`/usr/bin/bwrap` and the installed Python runtime. A failed isolation
check blocks inference. The Docker lab can stay stopped.

```bash
agent/.venv/bin/python -B -m agent.baseline.investigator --demo
agent/.venv/bin/python -B -m agent.baseline.investigator --offline < "$PINNED_INPUT"
agent/.venv/bin/python -B -m pytest -q -p no:cacheprovider agent/tests/test_investigator.py
```

Both commands use **mock responses**. The demo pairs a synthetic HTTP 500
with an inconclusive cause. For `--offline`, the trusted operator supplies
one JSON object on stdin containing `incident` (a B1 incident object),
`capture_json` (the exact UTF-8 B2 export as a JSON string), `sha256`
(the independently pinned export digest) and `reply` (a mock Diagnosis
object). Preserve whitespace in the export. A caller-generated hash can
detect changes but cannot authenticate an export. Use a verified complete
B2 manifest. The CLI returns JSON with `mode=offline_mock` and exits
nonzero on failure. The Python entry point is
`await investigate(incident, capture_or_transport, provider)`.

### Execution sequence

1. The trusted host validates the incident and opens one deadline and
   one LLM session. A capture read verifies its digest, incident, B2
   handoff shape and B1 scope. The Gateway view retains health, direct
   counter delta and mean, access status counts and ten paired spans.
   Each trace record uses the Gateway citation ID and retains the Orders
   ID in the local mapping. The 13 records contain 20 trace facts.
   The direct backend names remain visible. The complete workload must
   agree across logs and traces. Healthy requires affirmative health,
   traffic, bounded latency and successful access records across all ten
   requests. A direct snapshot cannot establish a Prometheus rate.
2. The alternate host transport accepts only fixed MCP operations.
   It checks the exact service and arguments before each dispatch.
   The sequence is health, request count, 5xx rate, average duration,
   scoped HTTP 5xx logs, trace search and at most ten ordered lookups.
   Logs and traces require a route. Each lookup consumes a distinct ID
   from that search. Only complete matching service spans can support
   HTTP claims. Search summaries are discovery data. Five-minute metric
   windows must fit the incident, and health uses the actual call time.
   Relative MCP lookbacks can therefore be ineligible for old incidents.
   The transport is trusted wiring returning bounded JSON bytes. B3
   tests it offline with MCP-shaped fixtures. There is no generic MCP
   client or server discovery. RAG requires B1 review and has no current
   production cloud approvals.
3. The broker seals the evidence and constructs the B1 projection. A
   separate Bubblewrap worker receives only the incident and sealed
   records through pipes. It runs with private user, PID, network and
   mount namespaces, a cleared environment, read-only runtime and
   selected modules. It has no checkout, evaluator directory, Docker
   socket or external network. The worker independently prepares the
   request. The host must match its fingerprint before invoking the
   provider. The host holds credentials and mediates the single send.
4. The worker validates the structured reply against the same immutable
   records. Missing, empty, failed, unavailable and rejected observations
   have distinct outcomes. Invalid claims and provider failures remain
   operational failures. There is no repair call. These checks establish
   structural support, with semantic correctness still subject to review.

The limits are 16 attempted evidence calls, 16 disclosed records, 20 facts
per source, a 12 KiB serialized request, 12,000 estimated input tokens
including schema and framing, 1,024 completion tokens, one provider
attempt, zero retries and a 30-second end-to-end deadline. The estimate
uses UTF-8 bytes plus a framing allowance. It is not a tokenizer count.
The baseline Groq adapter checks the actual serialized body before sending
and caps responses at 64 KiB. The SDK has retries and redirects disabled.
Cancellation propagates and the worker is reaped. Deadlines bound async
operations. Trusted transports must cooperate with cancellation.

Before B5, verify live MCP evidence parity against the same isolated
workload, including timestamps, service and route scope, aggregation,
missing telemetry and trace linkage. Confirm the exact structured request,
usage, response validation and single-send behavior with explicitly
authorized live verification. The Stage 1 smoke test covered a different
schema. B3 makes no live accuracy claim. See the
[offline evaluator](../evaluation/baseline/README.md).

## C1 manual investigation

Run from the repository root in WSL with the existing Python 3.12 agent environment,
Bubblewrap user namespaces and the existing MCP environment at
`mcp-servers/health/.venv` (Python 3.14, MCP 1.30.0). The manual entrypoint
uses the local Gateway, Prometheus, Loki and Tempo endpoints on loopback
ports 8000, 9090, 3100 and 3200. It opens no Docker socket. The operator
must trust these local sources and their service labels.

For a running-deployment check, use Docker Desktop with WSL integration
and the existing Compose services. Gateway depends on Orders, Payments,
Inventory and Tempo. Orders requires PostgreSQL. Prometheus, Loki and
Alloy provide metrics and logs. Check readiness before using an existing
recent request. The CLI does not create workload traffic or inject faults.
Rebuild Orders after changing its Python source. The Compose command selects
`app.operational:app` under `opentelemetry-instrument`.

```bash
docker compose build orders
docker compose up -d --no-build --wait --wait-timeout 90 gateway prometheus loki alloy
```

Wait for HTTP 200 from Gateway and Orders `/health`, Prometheus
`/-/ready`, and Loki and Tempo `/ready`. Allow time for telemetry ingestion
after a single ordinary Gateway `GET /orders`. Multiple requests in the
same observation window can make the evidence ambiguous.

```bash
env -u GROQ_API_KEY agent/.venv/bin/python -B -m agent.operational --lookback-seconds 30 --mock
```

The command reads current local telemetry. `--mock` generates a synthetic
answer from the approved evidence and runs the normal isolation, accounting
and validation path. It makes no model network request. `--live` requires an
explicit operator decision, approved disclosure and a host-only credential.
It permits a single Groq attempt. The operator remains responsible for cost
and quota approval. The local deployment checks used mock mode exclusively.

For a fully offline run with synthetic backends and no running services,
use the following command. It exercises both real networkless workers and
the mock and replay providers. The replay test reproduces the exact
synthetic projection in a disposable directory. A replay from a different
request fingerprint fails closed.

```bash
unshare --user --map-current-user --net env -i HOME="$HOME" PATH=/usr/bin:/bin \
  agent/.venv/bin/python -B -m pytest -q -p no:cacheprovider --tb=short agent/tests/test_operational.py
```

Run the Orders tests in the built service image with no network, storage
mounts for data or exporters. The tests use in-memory SQLite and synthetic
exceptions. They need only the image's existing runtime packages.

```bash
docker run --rm --pull=never --network none --read-only \
  --env DATABASE_URL=sqlite:// --env OTEL_TRACES_EXPORTER=none \
  --env OTEL_LOGS_EXPORTER=none --env OTEL_METRICS_EXPORTER=none \
  --mount type=bind,src="$PWD/apps/orders/tests",dst=/tests,readonly \
  --entrypoint opentelemetry-instrument shira-orders:latest \
  python -B -m unittest discover -s /tests -v
```

### Scope and evidence

The host assigns a fresh incident UUID. The lookback is 1–45 seconds. A
timed Gateway health check closes the window within 15 seconds of the
trigger. The resulting interval is at most 60 seconds. Only Gateway
`GET /orders` and its Orders dependency are eligible. The host uses the
existing networkless MCP sessions and exact broker query checks for
health, three metric reads, Gateway access logs and trace search. Only
one in-window candidate can authorize one lookup. Empty or ambiguous
searches cannot authorize a caller-supplied ID.
The host accepts the exact Gateway server URL
`http://127.0.0.1:8000/orders` as a local alias of the Compose service.
The original trace remains the source for provenance. This alias does
not apply to Orders or to any other route, port or query string.

The scoped Logs MCP tool covers Gateway only. For an eligible HTTP 500,
the trusted host also issues one fixed read-only Loki query for Orders
access and structured operation records in the same window. The host
checks the service, route, status, peer, timestamp, trace, parent chain
and operation relationships. It binds distinct source records to opaque
citations. The broker refuses redirects and does not use environment
proxies. An individual backend response is limited to 256 KiB. The host
rejects a saturated 20-record Orders log response. Raw data
and source identifiers stay in memory on the trusted side of the model
boundary.

The diagnosis concerns the selected request. A healthy result requires
both HTTP 200 observations and a successful checkout and read. A matched
Orders access response establishes HTTP 500. The existing causal validator
requires both an operation span and its matching structured log for
attribution. An exception also requires the preceding successful read.
With only the supported symptom, the cause remains inconclusive. Missing
mandatory evidence stops before inference. The workflow covers only
Gateway `GET /orders` with HTTP 200 or 500. Other services, routes,
status codes, latency and broader availability incidents remain outside
the supported diagnosis scope.

### Orders operation evidence

The [operational entrypoint](../apps/orders/app/operational.py) handles
only the list request. It reuses the original middleware, session factory,
model and serializer. The original app serves lifecycle and other routes.
The list handler explicitly acquires the session connection once. The
ordered, limited read uses that same connection and transaction. The
session context still closes the transaction and returns the connection.

| Span | Success | Failure evidence |
|---|---|---|
| `orders.checkout` | OK after acquisition | `connection_error` for a qualifying psycopg connectivity error wrapped by SQLAlchemy |
| `orders.read` | OK and `shira.result=read_ok` after materialization | ERROR without a checkout attribution |
| `orders.serialization` | OK after serializing nonempty rows | `exception` when the serializer raises |

An empty read returns `[]` with no serialization span. A classified failure
sets `shira.result` and emits a distinct JSON line with only `event`, `trace`,
`span` and `time_ns`. The original exception propagates. Operations are
children of the Orders HTTP server span. Only the HTTP response has a
status code. The list path suppresses automatic SQL spans, avoids duplicate
FastAPI tracing and omits exception details from its spans and Uvicorn
error record. Trace correlation stays local.

### Result and limits

`agent.operational.investigate(Manual(lookback_seconds=30), provider)`
accepts a trusted `MockProvider` or `ReplayProvider`, or the explicit host
mode `"mock"` or `"live"`. Each invocation has its own scope, collection
and LLM session. There is no persistence, automatic resume or cross-run
deduplication. The CLI emits one `c1-operational-v1` JSON report and exits
zero for an accepted diagnosis, including a valid causal abstention.

The report records per-source availability, the scoped search count when
available, a typed evidence gap when identified, collection and validation
states, the observed HTTP status, failure category, and collection and
total durations. Accepted results include typed evidence that resolves
the citations. The nested investigation records the diagnosis or safe
failure, attempts, sends, estimated input, usage, conservative charges,
worker verification and provider latency. A null investigation means
no model attempt was made. No rejected model text or raw telemetry is
stored. OpenTelemetry receives bounded outcome labels and durations.

Collection has a 20-second cooperative deadline. The existing B6 single-call
investigator then has 30 seconds including worker verification, with one
attempt and zero retries. The limits are 12,000 estimated input tokens,
4,096 completion tokens and 16,096 total tokens. Reasoning is counted
within completion. Missing usage retains the reservation. The host uses
the original B6 prompt, diagnosis schema and deterministic validator. The
operational adapter does not load a benchmark manifest, judgment or private
capture. Its collection path is outside the B6 comparison.

### Local deployment findings

The three pre-instrumentation checks and the subsequent acceptance check
returned HTTP 200. Each investigation observed health and Gateway access
logs. The three metric queries yielded no eligible counter pairs in each
window. Prometheus scrapes every 20
seconds, and the scoped parser requires a baseline sample near the start
of the window. Empty metrics do not establish zero traffic or errors.

| Attempt | Lookback / ingestion wait | Search candidates | Result |
|---|---|---:|---|
| 1 | 30 s / 10 s | 0 | No lookup authorized |
| 2 | 45 s / 24 s | 1 | Gateway loopback URL rejected by the lab hostname check |
| 3 | 30 s / 19 s | 1 | HTTP chain and peer matched after the C1 alias correction. Required read evidence missing |

The three earlier reports stopped before inference. Tempo discovery can
return an empty result even when Gateway access logs are available.

On 2026-12-30, one request with a 30-second lookback and 19-second
ingestion wait completed the instrumented check. One candidate authorized
one lookup. The Gateway and Orders HTTP chain, access peer, checkout and
read matched. There was no serialization span. The worker verified the
projection and the host accepted a healthy diagnosis with one citation,
one mock attempt and zero wire sends. Collection took 1,261.15 ms,
investigation 509.63 ms and total elapsed time 1,792.62 ms.

The result establishes local mock acceptance for this workload. The
failure-specific Orders Loki path and causal classifications were tested
with synthetic evidence. Live operational model accuracy remains unmeasured.

## C2 opt-in operational retrieval

C1 remains available through `agent.operational`. C2 uses
`agent.operational_rag` with a trusted, independently retained generation ID
and **canonical manifest digest**. It accepts mock and exact offline replay.
The two paths share C1 collection, the structured answer schema, and host
validation. The B6 measurements apply to the original single-call prompt.
C2 has a separate prompt. The [C5 live acceptance](#c5-live-operational-acceptance)
includes one healthy investigation with that prompt and approved context.
This single observation cannot establish accuracy.

### Scope, budgets and disclosure

C2 runs only after a valid C1 view of Gateway → Orders `GET /orders`.
The trusted host selects one of four fixed suffixes (`read`, `checkout`,
`serialization`, `response`) from the verified workload and operation facts.
The query is `Orders GET /orders list_orders database read <suffix>`, at most
64 ASCII bytes and subject to the existing 128-token query limit. It carries
no logs, identifiers, model text or incident-specific free text.

The host runs a separate, short-lived RAG process in `rag/.venv` with a
minimal environment, local-only CPU E5 and the existing loopback Qdrant
client on port 6333. Only the lookup selector and generation pin cross that
boundary. The process checks the active pointer, pinned manifest, exact
approved policy, token limits, corpus and vector inventory. It runs one
hybrid search for Orders code with 20 candidates per branch, RRF constant
60 and five results. Before releasing any context it verifies the complete
stored inventory against the same digest again. MiniLM stays off. The reply
is limited to 4 KiB. Duplicate JSON fields are rejected at the subprocess
and worker response boundaries.

The original warm RRF p95 was 62.411 ms and separate pin p95 was 760.059 ms.
The 60-second retrieval limit includes process startup, model loading and
verification. A cold CPU load alone took 51.779 seconds in a disposable
check. These are separate measurements. On timeout the host terminates the
retrieval process and uses C1. Collection retains its 20-second limit and
investigation its 30-second deadline, including worker verification.
The phase budgets total 110 seconds plus process cleanup and report assembly.
The request retains the 12,000 estimated input and 4,096 completion limits,
one attempt and zero retries. The augmented request can add at most 512
estimated input tokens, including its prompt suffix and JSON envelope.

Only the reviewed `reads_database` summary of the original Orders listing
can cross the disclosure boundary. `ReviewedRag` checks the entire approved
corpus and the exact listing chunk. All hits must match their approved text,
source and metadata. An unrelated valid hit contributes no summary. Any
integrity failure discards the entire result. The networkless worker receives
typed evidence plus at most one context item of at most 128 bytes, with a
fresh opaque `ctx_` citation. The worker rebuilds the request and the host
checks the full payload before dispatch. No raw chunks, source paths, hashes,
generation identifiers or retrieval scores enter the worker. The answer
schema accepts only operational `ev_` citations. The host checks them against
the original view. Context supplies background only.

The `c2-operational-v1` report adds a `retrieval` object with the requested
generation, method, status, retrieved and accepted counts, separate context
citations, context bytes, estimated overhead, elapsed time and fallback flag.
The generation identifies the requested pin even if verification failed.
The original C1 report has no retrieval section. No eligible view means
`not_run` and no inference. Empty results, no reviewed summary, unavailable
Qdrant or model, and retrieval timeout use the original C1 request.
Invalid generation, stale revision, unapproved source, corrupt metadata,
unsafe content and budget failures stop before dispatch. A null investigation
means no attempt. The retrieval status distinguishes rejection from
collection and provider failures.

### Offline checks and proposed local acceptance

Run these from the repository root in WSL with both existing virtual
environments and Bubblewrap available. The tests use synthetic telemetry,
a disposable index and a real networkless investigator.

```bash
unshare --user --map-current-user --net env -i HOME="$HOME" PATH=/usr/bin:/bin agent/.venv/bin/python -B -m pytest -q -p no:cacheprovider agent/tests/test_operational_rag.py
unshare --user --map-current-user --net env -i HOME="$HOME" PATH=/usr/bin:/bin rag/.venv/bin/python -B -m pytest -q -p no:cacheprovider rag/tests/test_operational.py
```

For a separately authorized local mock check, use the C1 prerequisites,
a running local read-only search endpoint, the pinned local CPU model and
tokenizers, and an existing approved versioned index. Supply the independent
generation and manifest pins through `C2_GENERATION` and `C2_MANIFEST_SHA256`.
The latter is the canonical JSON digest in the published generation map.
A legacy collection alone cannot satisfy this contract.

```bash
env -u GROQ_API_KEY agent/.venv/bin/python -B -m agent.operational_rag --lookback-seconds 30 --generation "${C2_GENERATION:?}" --manifest-sha256 "${C2_MANIFEST_SHA256:?}" --mock
```

Use one ordinary Gateway request and a bounded ingestion wait as in C1.
Require a matched chain and read, accepted context, worker verification,
one mock attempt, zero wire sends and an accepted healthy diagnosis.
Check the generation before and after. A successful fallback demonstrates
C1 only. Report a discovery, timeout or integrity failure separately.
The Python in-memory backend changed 18 of 125 vectors at insertion, none
during verification, then 23 at the first cosine query and 10 more at a
second query. Its cosine implementation normalizes the stored array in
place. A fresh pin rejected the first query's digest. Use server-backed
Qdrant for operational checks.

In an isolated Qdrant 1.18.0 server, the submitted E5 values and stored
values differed at insertion. The stored digest remained identical across
four searches, client reopening and a server restart. A deliberate vector
replacement failed verification. The first timed cold lookup took 48.72 s
before the additional in-request post-search check. A fresh disposable
server with that check took 42.18 s. Those samples leave 11.28 and 17.82 s
of the 60-second retrieval budget. Cold startup varies. Check the digest
before and after local acceptance and stop if it changes.

### First adoption and recovery

Use the existing local Qdrant server, the pinned CPU E5 assets and both
approved tokenizers. Verify the legacy collection against the exact SHA-256
of canonical JSON triples of point ID, approved payload and stored vector
sorted by ID. This inventory digest differs from the payload, vector-map
and manifest digests. Stop on any mismatch or pre-existing generation.

Before starting Qdrant, record the Compose state, volume identity and
original index-directory state. With the server stopped, mount the volume
read-only in a network-disabled helper using the pinned image. Archive it
with `tar -Spcf - -C /backup .` to private storage outside the checkout.
Retain the archive and preflight record with a checksum file. Verify
`sha256sum -c SHA256SUMS` from that directory. Extract with
`tar -Sxpf volume.tar -C /restore` into a fresh isolated volume. Compare
file contents, modes and ownership, then verify the restored collection on
a separate loopback port. Never restore over the original volume.

Only with explicit authorization and a verified recovery copy, start the
existing Qdrant service and run the first adoption once.

```bash
docker compose --profile rag start qdrant
rag/.venv/bin/python -B -m rag update --adopt --device cpu
rag/.venv/bin/python -B -m rag generation-status
```

Adoption publishes and activates the generation. It must reuse all 125
vectors, embed zero documents and leave the original collection intact.
BM25 reconstructs in memory from the same payloads. The owner independently
checks the SHA-256 of the canonical generation file against the checksummed
active pointer and retains the ID and digest outside the index directory.
Use a private directory with mode 0700 and exclusive creation of mode 0600
pin files. Verify the pins before use. Never derive a replacement pin from
the current pointer after an integrity failure.

The first publication has no prior CLI rollback target. For recovery, stop
Qdrant, verify and restore the backup to a new volume as above, then audit
it before any approved binding switch. Preserve the adopted volume and
quarantine the published index directory if returning to the original
absent-index state. Keep the recovery backup after successful adoption.

### Local C2 mock acceptance

The owner verified and retained the first generation's pins independently.
The stopped-volume backup restored all 139 entries and passed the legacy
audit. Adoption reused 125 vectors and embedded zero documents. The two
collections retained the same exact vector-map digest before and after the
operational search. The existing corpus and approval policy stayed intact.

Compose startup alone did not establish Loki readiness. Wait for HTTP 200
on all required readiness endpoints before generating traffic. One Gateway
request returned HTTP 200. After 19 seconds of ingestion, the 30-second
lookback found one trace. The host verified the linked HTTP responses,
access peer and timing, successful checkout and read. Metric counter pairs
were empty. C2 accepted one `reads_database` summary from five results.
The separate `ctx_` citation supplied background. The healthy diagnosis
cited only the `ev_` reference. The worker verified the request and the host
accepted the result with one mock attempt, zero wire sends and no fallback.

Collection took 1,436.26 ms, cold retrieval 18,606.28 ms and investigation
246.84 ms. Total report time was 20,292.46 ms excluding the ingestion wait.
Context used 56 bytes and added 305 estimated input tokens. The request
estimate was 3,214 tokens and the conservative charge was 7,310 tokens.
All services returned to their stopped state. This check exercised a healthy
workload with mock inference. Live model accuracy remains unmeasured.

For replay use the `test_exact_replay` fixture in the first command with
`-k test_exact_replay`. The CLI also accepts `--replay PATH` in place of
`--mock`. A fresh investigation generates new citation IDs, so an old
fixture normally fails exact request matching. The test fixes synthetic
IDs and also verifies that a changed ID is rejected.

### Corpus review proposal, pending owner approval

The existing snapshot is `b9309538517c066fc47f463ba5e78e4de9874d9a`.
Its 125 approved payloads match the existing disclosure digest
`5743f26c568a9684d846233168a42a3d5a254d93e4244ed1814a0228a7b82c7c`.
All approved application and configuration blobs except Compose still match
the published C1 tree. The historical Compose blob
`6b1eb43c053ce0dc99ad2c3b68553d4fba07b946` names `app.main:app`.
The current startup command uses `app.operational:app` and Compose adds
the optional local RAG profile. The old listing still describes pagination,
the read and serialization, but its route registration and empty-result
behavior alone cannot explain the current tracing.

Proposed review target `64eaf2b251f62665cbac6c17367da662f84de606`.
Ranges are inclusive. These are proposed source approvals only.

| Path | Git blob | Lines | Purpose |
| --- | --- | --- | --- |
| `apps/orders/app/main.py` | `147450b7eab6ebc04815e20fd3ad9058d4b9df96` | 1–22, 27–104, 146, 149–235 | Retain existing boundaries and business logic |
| `apps/orders/app/operational.py` | `513309c8394ae751f5733fb73cb6fafe635af939` | 36–54, 57–75, 95–108, 112–128 | Operation classification, listing, route and parent span |
| `docker-compose.yml` | `1e5bef3bef9fdf82f4e7d5f08c960c15fb3fd8b1` | 29–36, 199–205 | Entrypoint, optional profile and loopback binding |

Exclude all other lines of these files, including raw correlation and
header handling, exception logging, environment and storage configuration,
and fault controls. Exclude tests and all new history. The existing
marker checks found no matches in these proposed ranges. They are a
backstop for review. Restricting Compose to ranges also changes eligibility
for historical diffs. Review that impact before any new generation.
The existing policy does not admit the new Orders path. It also participates
in the B5 fingerprint. A future revision requires separate versioned policy
and disclosure bindings, source review, a new corpus fingerprint and explicit
owner approval before activation. C2 currently accepts only the existing
snapshot. No corpus update or activation was performed.

## C3 operational safety and C4 handoff

The operator controls the incident window, provider mode and C2 generation
pin. The trusted host owns local endpoints, the repository and interpreters,
the original evidence and the report. Trust in these components is required.
Neither a report hash nor a container label authenticates a compromised host.
Logs, spans, retrieved content and model output are untrusted inputs.

### Investigation boundary

The broker checks each MCP request against fixed operations, exact backend
URLs and query arguments. Its worker has no external network, Docker socket
or repository mount. The host alone can read the fixed Orders Loki selector
for a matching HTTP 500. It rejects redirects, oversized replies, malformed
JSON and mismatched records. One eligible Gateway trace authorizes one lookup.
The host checks the HTTP chain, peer when present, request interval and
operation spans. C3 rejects repeated named operations, contradictory status,
wrong parents, overlapping operation order and a same-trace event with no
matching operation. An absent event can still leave an inconclusive symptom.

C2 checks the independently supplied generation and manifest against the
active pointer, approved payloads and exact server-backed vectors before and
after search. Only the reviewed summary reaches the isolated investigator.
The model has no tool schema or execution authority. The host validates the
original view with the B6 validator. Report checks also verify the visible
operation relationships, citation meaning, discovery state, provider sends,
accepted wire size and token charges. A structurally consistent report
cannot authenticate itself or recover private provenance. A caller can
rewrite fields and recompute a digest. Any future eligibility review needs
a separately retained host binding and the original view.

A healthy reference, supported diagnosis and explicit causal abstention
are distinct outcomes. Missing evidence stops before inference. Ordinary
retrieval unavailability may use C1. Integrity rejection prevents context
disclosure and dispatch. Model failure, validation rejection and a failed
provider call remain separate. C1 and C2 retain one attempt, no retries,
20 seconds for collection and 30 seconds for investigation. C2 adds a
60-second retrieval limit. Cancellation joins collection and terminates
the retrieval process group, including children that inherited stdout.
The host drains bounded chunks and waits for the child within one second.
Unconfirmed cleanup fails closed. It cannot trigger evidence-only fallback.

The offline checks exercise injected log and source text, fake roles,
tool and restart requests, invalid citations, cross-request substitution,
stale observations, duplicate fields, malformed and oversized replies,
bad source ranges, changed vectors, invalid pins and worker isolation.
They also exercise cancellation and concurrent invocations. These cases
establish behavior for the tested inputs. They cannot prove general immunity
to injection or malicious local services.

### Local mock regression

Each mode used one ordinary Gateway request and a separate 19-second
ingestion wait. Both 30-second lookbacks yielded one authorized trace and
a verified HTTP 200, checkout and read. Health and Gateway logs were
available. Each worker passed isolation and produced an accepted healthy
diagnosis in one mock attempt with zero external sends. C2 accepted one
`reads_database` summary from five hits without fallback. Both collections
retained their exact vector digest. All services returned to stopped.

| Mode | Collection ms | Retrieval ms | Investigation ms | Report total ms |
| --- | ---: | ---: | ---: | ---: |
| C1 | 943.20 | — | 230.86 | 1,181.95 |
| C2 | 829.89 | 21,712.24 | 222.59 | 22,769.04 |

The totals exclude ingestion. C2 starts a fresh CPU process. These timings
cover two healthy mock checks. Live model accuracy and the operational
fault paths remain unmeasured.

### Metrics and discovery

The Gateway instrumentator exposes the duration histogram count and sum
for `handler="/orders",method="GET"`. The Prometheus job is
`shira-gateway` with a 20-second scrape interval. The scoped queries use
raw samples in the incident window. Both checks returned one sample for
each duration series, at offsets 18.404 s and 10.565 s respectively.
The 5xx selector returned no series. C3 reports absent rows as `empty`
and rows without an eligible pair as `insufficient`.

The existing validator requires at least two monotonic samples with the
first within 1.5 seconds of window start. A series that appears only after
the first request cannot supply a pre-request baseline. Even two samples
can miss the start tolerance. A pre-existing series and a scrape aligned
to the window start are needed for a useful delta. Metrics are optional
for the current diagnosis. No extrapolation or synthetic baseline is used.

Tempo search rounds the provider interval outward to whole seconds. The
MCP server filters by nanosecond timestamp and Gateway root metadata,
then returns at most ten candidates from a scan capped at 100. The host
requires exactly one candidate and checks the actual span chain. An
incomplete root label can permit discovery only. Delayed export, missing
roots, competing requests and truncated search results can prevent reliable
discovery. A unique returned candidate does not prove global uniqueness.
The two local checks do not establish general Tempo search reliability.

### Build inputs

The four application requirements files now pin the direct versions
observed in the stopped containers. Gateway, Inventory and Payments used
FastAPI 0.143.0 and Uvicorn 0.54.0. Orders used FastAPI 0.170.4 and
Uvicorn 0.58.0. The instrumentator versions were 8.1.0 and 8.1.1.
The existing containers supplied the acceptance runs. No fresh build was
tested. These pins do not
freeze transitive wheels, build tooling, platform or base layers. Python
3.12 slim and several Compose infrastructure image tags remain mutable.
Qdrant has a digest pin. Validate a future rebuild against a reviewed
base digest and a fully resolved wheel inventory before claiming
reproducibility. The historical capture uses pinned image identities and
the reviewed Orders source, independent of these application requirements.

### Remediation eligibility

`agent.remediation_eligibility` is a host-only, denial-only contract.
A proposal binds an incident ID, report digest, original evidence digest,
action, target service and immutable target identity, UTC expiry, human
approval requirement and fresh recovery check. The host supplies a
separately retained report digest, original view and trusted target
identity. It rechecks the
diagnosis and projection. A missing or mismatched binding, integrity
failure, insufficient evidence, failed validation, mock or replay output,
staleness, healthy result, inconclusive cause or unsupported target
prevents eligibility. The provisional maximum age is two minutes from
scope close. The decision time must be UTC, at or after scope close and
strictly before expiry. C3 has no action executor or approval path.

The restart allowlist is empty. Restarting Orders cannot restore an
unavailable PostgreSQL dependency or repair a deterministic serialization
defect. Neither diagnosis supports a database restart. Context can never
supply the missing evidence.

## C4 isolated Orders recovery

The separate `agent.recovery` package supports one isolated lab scenario.
The only action is `start_stopped_orders_container`. C1 and C2 retain
their HTTP 200 and 500 contracts. C3 denies all operational actions.
The C4 implementation passed synthetic tests with fake dispatch and
mock HTTP transport. One isolated Docker acceptance on 2027-01-01
demonstrated actual outage capture, mock diagnosis and human-approved
recovery. The later [C5 acceptance](#c5-live-operational-acceptance)
used live inference. General accuracy and production reliability remain
unmeasured.

### Evidence and authority

The host issues a bounded Gateway GET /orders with a fresh trace ID. It
matches the access record by peer, time and status, verifies the client
span's parent, exact upstream URL and connection error, and requires HTTP
502. The v3 lab plan and outage contract bind the healthy Orders endpoint
ID, private IPv4 address, subnet, target, image and network. The host
matches Docker's container and network views before probing port 8000
at /health directly. The stop check requires the original endpoint to
be absent from the bridge, the container's endpoint and address fields
to be empty, and no peer to reuse its address or endpoint ID. The direct
probe must then observe a refused connection, a bounded connection
timeout or host unreachable during connect at that verified address.
The latter two observations can alternate only for the same removed
endpoint, exact target, network and stop timestamp. A response timeout, DNS
failure, foreign member or contradictory binding blocks acceptance.
Docker inspection must show the exact stopped container, expected image, service, network
and enabled administrative state. PostgreSQL, Gateway, Inventory and
Payments must be healthy. The lab operator must separately rule out
administrative disablement and recurring crashes. The stopping reason
remains unknown. A 502 alone, a dependency outage, serialization failure,
healthy workload, incomplete evidence or unsupported claim cannot qualify.

The networkless worker receives just four opaque references and fixed
typed observations. The C4 prompt and answer are separate from B6.
The C4 mock or exact replay call uses the B6 limits of 30 seconds, 12,000
estimated input tokens, 4,096 completion tokens, one attempt and zero
retries. The C4 path has no tools, reconsideration or live model requests.
The host checks citation roles, semantic support, usage and the exact
request. Inconclusive answers cannot authorize recovery. Mock and replay
are eligible solely under an explicitly owner-authorized C4 lab session.

The trusted local owner controls the executable, clock, private root and
separately retained pins. These checks provide local consistency, with no
cryptographic authentication of the owner. Use a single canonical Linux
filesystem with reliable exclusive creation, directory locking and fsync.
Protect the whole account, including the pins. An actor who can replace
both the ledger and the independent pins, restore stale filesystem
snapshots or run arbitrary code as the owner falls outside this model.
Do not copy a registry or restore its pre-dispatch state.

### Proposal, approval and recovery

`Workflow.collect()` stores the original normalized evidence. The host
rechecks it against the pinned investigation before proposing. The
proposal binds the lab, exact resource IDs, action, evidence and report
digests, incident, expiry and verification requirements. Its lifetime
ends at the earlier of lab expiry and two minutes from capture close.
An owner must inspect the full target and enter the exact approval phrase
at a local terminal. The approval has its own independent digest pin.
Revocation is available before claim. No report or provider label can
substitute for this operation.

The journal records proposed, approved, claimed, dispatching,
action_acknowledged and verifying states. Terminal states include
recovered, recovery_failed, unverified, uncertain, rejected, expired and
revoked. Canonical JSON records are flushed and published exclusively,
with a digest link to the previous entry. A nonblocking root lock protects
transitions. A per-target durable claim precedes preflight. A second
exclusive wire record precedes the fixed Engine POST. Claims survive
process restart and block reuse, including a crash before dispatch.
The guarantee is at most one authorized dispatch attempt under the local
trust assumptions. Docker acknowledgement can be lost.

Preflight takes at most 10 seconds. Recheck ownership, the same stop
timestamp, exact target, readiness, dependencies, bindings and expiry.
Dispatch has a 10-second ceiling bounded by remaining approval time.
Verification has 30 seconds. It requires a running unchanged target,
direct readiness, a new correlated HTTP 200 with checkout and read,
healthy peers and both expected synthetic records. The fixture digest
uses compact UTF-8 JSON with sorted keys and rows ordered by order ID.
The comparison includes every field. No recovery check writes data.
Acknowledgement alone leaves
recovery unverified. No automatic rollback or further start is allowed.

The sanitized `c4-recovery-v1` report distinguishes synthetic from
isolated Docker execution. It records the action, opaque target, claim,
approval, dispatch, verification, timing, citations and data outcome.
Use `Workflow.verify_report(report)` to recompute against the private
records. A consistent serialized report alone proves no authority.

### Proposed real acceptance procedure

Each session requires separate owner authorization for lab creation, one
controlled Orders stop, the exact recovery proposal and scoped cleanup.
This is a preparation guide. The first isolated preparation stopped at
readiness because Tempo 2.9.0 rejected `-usage-reporting.enabled`.
The controller now uses `-reporting.enabled=false` and requires live
readiness before seeding. A second session passed this check and seeded
the fixture. Its lease expired before the lab pin and healthy workload.
Both labs were cleaned up without an outage or recovery attempt.
An expired session cannot continue to the baseline or action. If its
private daemon stopped, first verify the retained ownership, engine
identity, absent workload processes and disabled restart policies. Use
the same private daemon and data root for authorized cleanup only,
verify that no containers are running and stop the daemon afterwards.

A later authorized lab passed the two-record HTTP baseline with correlated
checkout and read. Its single controlled Orders stop was confirmed by
Docker, but the direct readiness probe returned `EAI_AGAIN`. This is a
temporary resolver error. It cannot qualify as connection refusal or a
definitive missing name. The controller stopped at `stopping`, before
the outage workload or investigation. Scoped cleanup succeeded.
In a separate three-container diagnostic, Docker's embedded resolver
returned one address while Orders was healthy. After the stop, the
endpoint was removed and the resolver returned SERVFAIL. Python raised
`EAI_AGAIN` and the original IP timed out at connect. The Gateway still
produced HTTP 502 with a matching access record and failed client span.
The v3 check uses the retained endpoint and confirmed removal. It keeps
the temporary resolver error outside the accepted evidence. Recovery
allows a new endpoint on the same network for the same immutable
container. The host must verify its direct readiness and confirm the
binding is stable across the fresh HTTP workload.

An earlier v3 lab verified the healthy two-record response, then observed
both a connection timeout and host unreachable for the same removed
endpoint. The correlated HTTP 502, failed client span and stopped
container supported one isolated mock diagnosis. The owner pinned the
report and approved the exact proposal. The approval digest was still
unpinned at expiry. The controller made zero recovery dispatches and
scoped cleanup succeeded.

In the successful session, the owner terminal verified and pinned the
investigation, displayed the proposal and required the exact typed
approval. It independently verified and retained the approval digest.
The host checked both pins, committed a one-use claim and persisted the
wire record before the single Engine start. The acknowledgement took
0.343 seconds from the dispatch record. Independent verification took
14.593 seconds of the 30-second allowance. The same Orders container
was running and ready. A fresh correlated Gateway and Orders HTTP 200
confirmed checkout and read, healthy peers and both unchanged records.
The report matched the private journal before and after scoped cleanup.
The 97.406-second report interval includes the owner's review time.

The controller uses a fresh rootless engine, a private Unix socket and
one internal bridge. The fixed probe runs in that bridge using the
Gateway image. Health checks use container loopback. The probe reaches
`/health` at the verified Orders address on port 8000, `gateway:8000/orders`
and `tempo:3200` on the private bridge only. No host ports are published. Using Docker's
timestamped Gateway logs avoids mounting a Docker socket into a log
collector. The controller never reads production databases or volumes.
It uses the B2 private socket and bounded subprocess controls with a
separate C4 lifecycle. The B6 controller stays unchanged.

**Prepare the owner terminal before any fault.** Use a WSL Bash terminal
in the repository root. Keep the same session ID in both terminals. Set
it only to the separately approved UUID4 hex value.

```bash
umask 077
unset GROQ_API_KEY DOCKER_HOST DOCKER_CONTEXT DOCKER_CONFIG
export C4_SESSION='<approved UUID4 hex>'
C4_ROOT="$HOME/.local/state/shira-c4"
C4_PINS="$HOME/.local/state/shira-c4-owner-pins"
C4_ENGINE="$HOME/.local/share/shira-b2-engine"
C4_NAME="shira-c4-$C4_SESSION"
C4_SOCKET="unix:///run/user/$(id -u)/$C4_NAME.sock"
C4_DATA="$HOME/.local/share/$C4_NAME"
c4() {
  env -u GROQ_API_KEY agent/.venv/bin/python -B -m agent.recovery "$C4_SESSION" "$@"
}
c4_pin() {
  local kind="$1" expected="$2" source="$3" actual
  [[ "$kind" =~ ^(plan|fixture|lab|report|approval)$ && "$expected" =~ ^[0-9a-f]{64}$ ]] || return 1
  if [[ "$kind" != fixture ]]; then
    actual=$(sha256sum "$source") || return 1
    [[ "${actual%% *}" == "$expected" ]] || return 1
  fi
  (set -C
   umask 077
   printf '%s\n' "$expected" > "$C4_PINS/$C4_SESSION-$kind.sha256")
}
```

**Only after creation authorization**, record the initial production state
with `docker compose ps -a`, `docker info --format '{{.ID}}'` and
`docker image ls --no-trunc`. Compare the six cached images with
`IMAGES` in [controller.py](recovery/controller.py). Use the installed
B2 engine binaries with a fresh data root. The following is the intended
transient unit configuration. Confirm that no existing unit, socket or
data directory uses the session identity. Stop on any error.

```bash
install -d -m 700 "$C4_ROOT" "$C4_PINS"
mkdir -m 700 "$C4_DATA"
systemd-run --user --unit="$C4_NAME" --property=Delegate=yes --property=RuntimeMaxSec=3900 \
  --setenv="PATH=$C4_ENGINE/docker:$C4_ENGINE/docker-rootless-extras:/usr/bin:/bin" \
  --setenv="DOCKERD_ROOTLESS_ROOTLESSKIT_STATE_DIR=/run/user/$(id -u)/$C4_NAME-kit" \
  "$C4_ENGINE/docker-rootless-extras/dockerd-rootless.sh" --host="$C4_SOCKET" \
  --data-root="$C4_DATA/data" --exec-root="/run/user/$(id -u)/$C4_NAME-exec" \
  --pidfile="/run/user/$(id -u)/$C4_NAME.pid"
```

Verify rootless mode, socket ownership, data root, distinct engine ID
and empty inventory before transferring images. The read-only Desktop
export must target only the verified private engine. The controller
checks all immutable IDs again and refuses mismatches.

```bash
docker --host "$C4_SOCKET" info --format '{{.ID}} {{.DockerRootDir}} {{.SecurityOptions}}'
docker --host "$C4_SOCKET" ps -a
docker --host "$C4_SOCKET" volume ls
docker --host "$C4_SOCKET" network ls
C4_PROD=$(docker info --format '{{.ID}}')
C4_ID=$(docker --host "$C4_SOCKET" info --format '{{.ID}}')
test -n "$C4_ID" && test -n "$C4_PROD" && test "$C4_ID" != "$C4_PROD"
```

After checking the output and exact image IDs, transfer the cached images
with a bounded pipeline. No pulls or builds are needed.

```bash
set -o pipefail
timeout 180 docker image save shira-gateway:latest shira-orders:latest shira-payments:latest \
  shira-inventory:latest postgres:17-alpine grafana/tempo:2.9.0 |
  timeout 180 docker --host "$C4_SOCKET" image load
c4 plan --engine "$C4_ID" --production-engine "$C4_PROD"
```

Inspect the printed plan and independently verify its hash against
`$C4_ROOT/lifecycle-$C4_SESSION/plan.json`. Retain it once, using
`c4_pin plan "$PLAN_SHA" "$C4_ROOT/lifecycle-$C4_SESSION/plan.json"`
with the independently confirmed value. The fixture contains two orders,
`synthetic-a` and `synthetic-b`. Verify the expected hash independently
from the expected fields, before seeding or observing the workload.

```bash
agent/.venv/bin/python -B - <<'PY'
import hashlib, json
rows = [
    dict(order_id="00000000-0000-4000-8000-000000000001", product_name="synthetic-a",
         quantity=2, unit_price=1.25, total_price=2.5, status="created", created_at="2026-01-01T00:00:00Z"),
    dict(order_id="00000000-0000-4000-8000-000000000002", product_name="synthetic-b",
         quantity=3, unit_price=2.5, total_price=7.5, status="created", created_at="2026-01-02T00:00:00Z"),
]
print(hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()).hexdigest())
PY
c4_pin fixture 917e081df7fce233d4424f389990b1b4b2bbd4941f2b4e4497bb57594a212c6d ''
```

**Preparation and baseline.** Run `c4 prepare`. Verify the printed
engine, network, session, image and container IDs, then retain the verified
lab hash with `c4_pin lab "$LAB_SHA" "$C4_ROOT/$C4_SESSION/lab.json"`.
The controller creates seven containers named `<project>-<service>`
and one `<project>_lab` network, where project is `shira-c4-<session>`.
The network and containers carry the project and session labels.
Containers also carry the service and enabled administration labels.
PostgreSQL uses a 256 MiB tmpfs and a fresh generated secret. A fixed
transaction inserts the two records once, after initialization. The
controller records each ownership obligation before creating a resource.

Start the owner terminal as described below before the baseline. Use
`c4 baseline` only when the owner is ready. It must verify healthy
peers, direct readiness, HTTP 200, checkout, read and the pinned fixture.
Review the private baseline inspection for the endpoint identity and
address before the stop. The controller checks the same binding again.
The stop window is two minutes from the healthy baseline. If any
prerequisite fails, stop before activation.

**Owner terminal.** After pinning the lab, run the following command
manually in a separate WSL terminal at the repository root, with
the exact authorized session selected. Wait for `READY` before the
controlled stop. The helper waits at most five minutes for the report,
bounded by the lab lease. Starting it does not start the incident clock.

```bash
env -u GROQ_API_KEY agent/.venv/bin/python -B -m agent.recovery.owner "$C4_SESSION"
```

**Fault and owner approval.** With separate authorization for the
controlled stop, run `c4 stop` once. It requires the fresh baseline
and issues exactly one `POST /containers/<orders-id>/stop?t=5`.
Then run `c4 capture` once. The investigator receives no controller
intervention record. The C4 capture command makes one mock attempt with
no provider sends. For C5, use the separate live path below.

The owner process independently validates the canonical investigation
against the captured evidence and retains its digest exclusively. Once
the report pin exists, the host runs the following command once.

```bash
c4 propose
```

The helper checks the proposal against the pinned investigation and
displays the remaining time and the exact approval phrase. The two-minute
window starts at capture close. After explicit approval, the helper
validates the approval record, independently hashes its canonical bytes
and publishes and reads back the owner pin. Stop on interruption, expiry,
conflicting records or a failed pin. Preserve all records for review.

At the prompt, the owner must enter
`approve start_stopped_orders_container <proposal SHA-256>` after
checking the incident, evidence, exact target, expiry and recovery
requirements. The terminal operation is the approval. Chat confirmation
alone cannot substitute for it. `c4 revoke` is available before claim.

**One recovery.** Run `c4 execute` once, followed by `c4 verify` on
success. The executor rechecks the original stop, independent pins and
current ownership before claiming and dispatching the fixed Engine
start. The Engine does not offer an atomic compare-and-start operation.
The exclusive lab must have no other controller or operator changing the
target between the final inspection and dispatch.

If interrupted, preserve the records. Inspect the lifecycle and use
`c4 inspect` for an existing case. For uncertain or interrupted
execution, `c4 reconcile` performs read-only observation without
redispatch. A running process does not prove who started it. If a create
or remove acknowledgement was lost, quarantine the session for an
owner inventory review. Never repeat a stop or recovery, reset claims
or extend expiry.

**Scoped cleanup.** Under the separate cleanup authorization, use
`c4 cleanup` only after verifying the durable ownership records.
It removes known containers by full ID in reverse order, then the
verified network, and requires an empty inventory. The controller
refuses unknown resources and ambiguous create or remove operations.
Stop only the reviewed transient service with
`systemctl --user stop "$C4_NAME"` after successful cleanup. Retain
the journal, pins, report and isolated engine directory. Verify the
original production inventory and service state. No broad removal or
production operation is part of cleanup.

Allow 10–20 minutes with cached images, two to four CPU cores and
approximately 2–4 GiB of memory. These are estimates for the observed
12-logical-CPU, 7.6-GiB WSL environment. Each service has a 512 MiB
limit. Preparation is bounded to 120 seconds, baseline to 30 seconds,
stop to 20 seconds and cleanup to 75 seconds. The session lease is at
most one hour. Measure actual latency and resource use separately.

## C5 live operational acceptance

The isolated acceptance on 2027-01-01 used the selected single-call
investigator with `openai/gpt-oss-120b`, medium reasoning, temperature
0.7, strict JSON, a 30-second deadline and a 4,096-token completion
allowance. The owner attested to free-tier eligibility, remaining quota
and exclusive use. Billing and real-time quota depend on that attestation.
The runner requires 65 seconds between each receipt and the next dispatch.
It permits one attempt per case, with zero retries or replacement calls.

| Check | Sends | Estimated input | Reserved | Prompt | Completion | Reasoning | Total | Provider ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Healthy | 1 | 2,909 | 7,288 | 755 | 363 | 286 | 1,118 | 752.85 |
| Healthy with context | 1 | 3,214 | 7,593 | 822 | 470 | 395 | 1,292 | 993.58 |
| Stopped Orders | 1 | 1,978 | 6,352 | 564 | 854 | 756 | 1,418 | 1,498.55 |
| C1 incomplete chain | 0 | 0 | 0 | 0 | 0 | 0 | 0 | — |
| Total | 3 | 8,101 | 21,233 | 2,141 | 1,687 | 1,437 | 3,828 | — |

Reasoning is included in completion. Charges matched reported totals.
The authorized ceiling was 21,237 tokens, allowing for a longer direct
readiness label on the outage request. The provider times cover the
adapter call. The context retrieval took 44.794 seconds separately.
There were no provider or validation failures.

The two healthy checks used fresh HTTP 200 observations from the isolated
collector. It verified the Gateway and Orders chain, access correlation,
checkout and read. Both diagnoses cited the supported reference. The
context check used the independently pinned C2 generation and accepted
only the reviewed `reads_database` summary. The existing retrieval path
checks the exact vector inventory before and after search. The lab used
a disposable copy of the stopped Qdrant storage. The original corpus
and index stayed in place.

The first lab expired after the two healthy calls. Cleanup preserved
both receipts. A fresh, separately approved continuation bound the
original plan, receipt chain and closed journal to a new lab. The
exclusive continuation claim consumed the one unused outage slot.
The new lab passed its healthy baseline before the owner signaled
readiness for the stop.

The 15.390-second outage capture verified Gateway HTTP 502, the
matching access record, failed Orders client span, removed endpoint,
stopped container and healthy dependencies. C1 rejected the incomplete
HTTP chain before inference because the Orders server span was missing.
This is a host-side prevention check. The live outage investigator
accepted `orders_process_unavailable` with the correct symptom and
three supporting citations. The underlying reason for the stop remained
unknown.

The owner pinned the report, typed the exact proposal approval and
independently retained the approval digest. The executor recorded one
claim and one wire record before the single acknowledged start.
Independent verification took 9.272 seconds within the 30-second
deadline. The same container and network, direct readiness, fresh
correlated HTTP 200, checkout, read, healthy dependencies and both
synthetic records passed. The 74.756-second report interval includes
human review. Recomputing the report before and after cleanup produced
the same digest. The private journals retain the original evidence.

**Owner boundaries.** Use a fresh authorized lab and the C4 plan and
lab pins. The `agent.operational_live` module requires explicit
`--authorize` in an owner terminal. The owner checks the printed
plan and types the exact authorization phrase. For a three-case plan,
`--live healthy` runs the two healthy checks. The separate
`--continue-from` authorization requires a closed, expired source
with both accepted healthy receipts and an unused outage slot.
For the outage, start the C4 owner helper in a separate terminal and
run `--live outage` in the authorized provider terminal. Wait for
both readiness signals and the healthy baseline. The stop requires
separate owner authorization. The live runner collects the outage
once. Only an eligible live report can proceed to proposal and the
existing approval and recovery steps. Stop on any failed check,
missing context, uncertainty or expiry. Preserve the records.

This acceptance covers two healthy investigations and one isolated
outage. It provides no estimate of general diagnosis accuracy,
production recovery reliability or live model abstention.
