# V2 Stage 2 · Monitoring and investigation

Use the [application registry](README.md) first. Run these commands from
the Shira checkout with the existing agent environment. Set `APP` to the
registration ID and `SERVICE` to a registered service name. The monitoring
and investigation paths work without the demonstration stack.

## Monitor

```bash
shira() { agent/.venv/bin/python -B -m shira "$@"; }
shira monitor "$APP" --once
shira monitor "$APP" --interval 30 --seconds 60 --concurrency 4
shira incidents "$APP"
```

The foreground command runs a continuous background polling loop until
interrupted. One poll covers all configured services with monitoring
inputs. It skips source and Git reads. The default is four concurrent
service polls, with a maximum of 16. A poll can read several integrations
per service. There is no provider call on a routine poll.

Add a `thresholds` object to the service configuration to override these
defaults. A registration update starts a new monitoring scope.

```json
{
  "http_status": 500,
  "error_logs": 5,
  "failed_traces": 2,
  "slow_ms": 2000,
  "slow_traces": 3,
  "consecutive": 2,
  "cooldown_seconds": 300
}
```

A stopped runtime, a Prometheus `up` value of zero or any threshold crossing
counts as a positive poll. Consecutive positives open one incident per
application revision and service. A complete poll with no crossing clears
the active alarm. A missing, rejected or unavailable source cannot clear it.
Cooldown applies from the last alert. Overlapping lookbacks can include
the same observations in consecutive polls.

The private `incidents.sqlite3` stores poll state, detections and reports.
A single investigation claim per registry is enforced in SQLite.
Monitoring can continue while the investigator works. The bounded queue
holds new detections only. Pending incidents left after an interruption
or queue saturation require explicit diagnosis. The next registry session
marks an orphaned claim interrupted after acquiring the exclusive local
lock. It never replays the interrupted investigation.

Log aggregation counts bounded records and error levels. JSON messages can
supply a `trace_id` and `level`. Trace search uses up to 20 verified roots,
optional status and duration. Incident-local references join matching log
groups and trace summaries. Missing status stays unknown. With
`"trace_details": true` on the Tempo integration, a scoped investigation
can inspect up to three discovered traces. Routine monitoring uses search
summaries. Detail lookup must match the discovered trace ID and root start
time. A supported proximate diagnosis requires two distinct failed
roots explicitly linking their failed direct client spans through
`error.cause_span_id`. The same dependency must appear in both
`peer.service` attributes and in matching structured log events with
`event=dependency_failure`, `level=ERROR`, `trace_id`, `span_id` and
`dependency`. Each event must fall inside its corresponding client span.
Missing links, contradictory or ambiguous observations and a single
failure leave the cause unresolved. The host reports an incident-local
dependency reference and evidence citations. The underlying fault is unknown.

## Explicit model selection

The default monitor only detects incidents. To enable investigation, create
a local JSON configuration. The model's capabilities and context size must
match the operator's provider contract. Shira checks the declared capabilities
and validates the actual response. It does not query a provider for discovery.

```json
{
  "provider": "groq",
  "model": "openai/gpt-oss-120b",
  "key_env": "GROQ_API_KEY",
  "context_tokens": 8192,
  "completion_tokens": 1024,
  "strict_json_schema": true,
  "reasoning_effort": "medium"
}
```

The example uses a conservative local context ceiling. For an OpenAI-compatible
service, set `provider` to `openai-compatible`, choose a supported model,
provide its full trusted HTTPS `endpoint` ending in `/chat/completions` and
use `OPENAI_API_KEY` or a dedicated `SHIRA_LLM_*_KEY` variable. Omit
`reasoning_effort` if unsupported. Keep the key value in the host environment.
Both paths use HTTPX and the existing provider protocol. No Groq SDK is
required for V2. There are no automatic retries, redirects or provider fallbacks.

The following commands authorize provider traffic. Use them only after
checking disclosure permissions and cost. Set `INCIDENT` to a pending ID.

```bash
shira diagnose "$APP" "$INCIDENT" --model model.json
shira report "$APP" "$INCIDENT"
shira monitor "$APP" --model model.json
```

Each investigation has a 120-second deadline, at most five model calls,
15 tool calls and 32,000 cumulative reserved tokens. Each round can select
one unused capability. The final round must return a diagnosis, so at most
four adaptive reads fit the current loop. The host uses the same scoped
backend as the six MCP interfaces. Code and Git can supply explicitly
approved excerpts in addition to metadata. Additional retrieval requires
an independently pinned hybrid generation. The model cannot select paths,
endpoints, incident windows, shell commands or tool arguments.

The host exposes typed facts, short evidence labels and bounded correlations.
Raw logs, trace IDs, Git hashes and credentials stay local. Approved excerpts
are untrusted data. The host checks the structured response, evidence references
and competing hypotheses. Context cannot support an operational citation.
A hypothesis with supporting observations and no opposing evidence can be
suspected. The host separately computes any supported proximate cause from
the evidence contract above. Repair eligibility is always false.
Reasoning tokens are included in completion. Missing usage retains conservative
charges. Provider or validation failures end the claim without retry.

## Reviewed Code and Git reads

Use `ranges` on the Code integration for up to three source or configuration
excerpts. Each entry requires a service-relative `path`, full-file
`sha256` and inclusive `first` and `last` line numbers. Each range is
limited to 40 lines and 1,600 characters. Git accepts one `diff` object
with a service-relative `path`, two full commit IDs `before` and `after`,
and the corresponding blob digests `before_sha256` and `after_sha256`.
It compares only the approved blobs and caps the diff at 1,600 characters.
Review both files before registration. These excerpts are untrusted context
with `ctx_` citations. They cannot establish operational causality.

## Optional application hybrid retrieval

Use the existing RAG environment, pinned local CPU E5 files and a trusted
server-backed Qdrant on loopback port 6333. The operator must review each file
for disclosure and retain its SHA-256 in the [approval format](README.md#approved-retrieval-storage).
Benchmark, evaluation and fixture paths are excluded. Marker checks supplement
human review. Keep the approval and returned manifest pin outside the index.

```bash
shira hybrid-index "$APP" "$SERVICE" < approved-files.json
shira hybrid-search "$APP" "$SERVICE" 'request timeout' --pin "$PIN"
shira hybrid-index "$APP" "$SERVICE" --pin "$PIN" < updated-files.json
```

Set `PIN` to the returned manifest digest after each successful update.
The previous pin is required for incremental updates. A new immutable
collection is built from verified unchanged vectors and new embeddings.
Old collections remain on the server. Registration changes require a new
approval and generation. Search verifies approved source hashes, collection
ownership and the exact vector inventory before and after retrieval.

The RAG subprocess builds BM25 from the same payloads as dense search and
uses reciprocal rank fusion. MiniLM reranking is disabled. Retrieval abstains
unless both branches match and cosine similarity reaches 0.75. This threshold
is provisional. At most two excerpts of 800 characters each are returned.
The standalone command starts a fresh process. A monitor with an explicit
service and pin reuses its warm E5 process for that service across incidents.

```bash
shira monitor "$APP" --model model.json --service "$SERVICE" --pin "$PIN"
```

The separate SQLite FTS5 search remains available. In-memory Qdrant can
change vectors during cosine search. The exact digest check rejects such
changes. The initial implementation checks used offline provider fixtures,
a stable vector-store double and cached E5 for incremental embedding.
The disposable Qdrant 1.18.0 server preserved the exact vector digest after
repeated searches and reopening the client. A separate in-memory check
changed one of the two stored vectors during cosine normalization. The
server check used cached CPU E5, one reused vector and one new embedding.

## Offline comparison

Six synthetic incidents used independent trace and log records. Two had
corroborated failures and four required abstention. All strategies started
with the same monitoring evidence. The scripted provider selected extra
reads without seeing the expected outcomes. Retrieval used real E5 and
disposable Qdrant collections. The token column is the conservative
reservation, since the scripted provider supplied no usage measurements.

| Strategy | Correct | Unsupported | Abstained | Calls | Tools | Reserved tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Deterministic | 4/6 | 0 | 6 | 0 | 0 | 0 |
| Single call | 4/6 | 0 | 6 | 6 | 0 | 20,372 |
| Single call + RAG | 4/6 | 0 | 6 | 6 | 6 | 21,356 |
| Adaptive | 6/6 | 0 | 4 | 12 | 6 | 40,804 |
| Adaptive + RAG | 6/6 | 0 | 4 | 18 | 12 | 64,968 |

The adaptive trace read supplied missing corroboration. Both RAG runs
retrieved context on all six cases without changing the diagnosis. The
exercise measures the scripted workflow and cannot establish live model
accuracy. Adaptive investigation remains the default candidate for
model-assisted work. Hybrid RAG is optional evidence retrieval. The
[comparison runner](../evaluation/v2_compare.py) requires
an empty disposable Qdrant server on a nondefault loopback port.

The consolidated run passed **900 tests** with four opt-in RAG integration
tests skipped. It included 97 V2, 395 V1 agent, 146 MCP and 262 RAG tests.
The final trace-binding correction passed 14 focused checks, including a
new mismatched-root-time case. These checks overlap the consolidated run.

## Remaining work

The causal contract identifies a proximate dependency failure. Broader
root-cause reasoning needs more independent evidence and real telemetry
integration. Source access is limited to approved excerpts and diffs.
Repository-level discovery still needs explicit authorization and disclosure
rules. Durable queue recovery, retention of old Qdrant collections, retrieval
performance measurements and live provider compatibility remain open.

```bash
mcp-servers/health/.venv/bin/python -B -m pytest -q shira/tests
rag/.venv/bin/python -B -m pytest -q rag/tests/test_shira_hybrid.py
```
