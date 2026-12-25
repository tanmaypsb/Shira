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
later orchestration. OpenTelemetry API 1.46.2 works without an exporter.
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
