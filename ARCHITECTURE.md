# Shira — Architecture and engineering decisions

## Purpose
AI-powered self-healing incident response in a controlled microservices environment: detect, collect evidence, investigate, identify root cause, recommend/generate remediation, verify the fix. Portfolio-grade AI and systems engineering, not a chatbot.

## V2 Stage 2 · Investigation and evidence

The [Stage 2 runtime](shira/STAGE2.md) separates deterministic monitoring
from optional inference. The host owns the incident window and authorizes
each read. A local lock and a durable claim limit investigations to one
per registry. The pending incident records survive restart. The dispatch
queue lives in memory, so operators must explicitly resume pending work.

Adaptive investigation is the default candidate when inference is enabled.
A failed root must identify a failed direct client span, and the trace
identity and root start time must agree with discovery. Matching events
on two distinct traces support a proximate dependency diagnosis. The host
derives that finding independently of model prose. General root-cause
analysis remains open.

Optional hybrid retrieval binds approved files and vector inventory to an
application revision, service and generation. The host verifies the pinned
Qdrant inventory and rebuilds BM25 from the same payloads. Context citations
cannot establish an operational cause. SQLite FTS5 remains a separate
operator search path.

## V2 Stage 1 · Application scope

The [V2 backend](shira/README.md) resolves each incident against a private
SQLite registration. The registration binds a project root, service and
revision to specific adapters. The operator selects endpoints and labels.
The host validates the configuration and reads typed observations. Scoped
MCP servers expose one read operation each and reject extra arguments or
stale revisions. The V2 report supports cited symptoms and uncertainty.

Operator-approved source excerpts live in a separate SQLite FTS5 database
per application revision. Context citations remain separate from incident
evidence. Application-specific hybrid retrieval requires a binding
to an approved corpus and a matching Qdrant and BM25 generation. The
[Stage 1 guide](shira/README.md#relationship-to-qdrant-hybrid-retrieval)
details the integration boundary.

## V1 and the longer-term plan

The [V1 overview](README.md#architecture) describes the implemented manual
investigator and isolated recovery path. V1 uses a single structured call,
four read-only operational MCP sources and optional approved retrieval.
The investigator cannot access Code or Git MCP. The only recovery action
starts a verified stopped Orders container after explicit human approval.

The following longer-term design includes deferred work such as automated
detection, multi-hypothesis investigation and pull-request generation.

Fault injection with known ground truth
  -> application telemetry (metrics, logs, traces)
  -> metrics/log anomaly detection and incident alert
  -> investigation agent
       -> live evidence via Health, Metrics, Logs, Traces, Code, Git MCP
       -> relevant knowledge via RAG (code, runbooks, past incidents)
       -> three hypotheses, test each against evidence, determine root cause
       -> structured diagnosis with source citations
  -> patch generation, isolated tests, bounded repair and critic review
  -> PR with incident report, human approval before merge
  -> verify remediation and record outcome

Classical detection and LLM reasoning have different roles. MCP standardizes access to tools; RAG retrieves relevant knowledge. Retrieval supports hypotheses, but similarity scores alone do not establish root cause. Live evidence and tests must verify the diagnosis.

## Original technology choices (not all installed or finalized)
| Layer | Original plan |
| --- | --- |
| Target app | Python/FastAPI services, PostgreSQL, Redis |
| Fault injection | Custom injector, Toxiproxy, stress-ng, configuration/code mutation scripts |
| Telemetry | OpenTelemetry, Prometheus, Loki, Tempo or Jaeger, Grafana |
| Detection | scikit-learn Isolation Forest, statsmodels or Prophet, simple z-score baselines |
| LLMs | Strong API model; local Qwen2.5-Coder or Llama 3.x, 7–8B, via Ollama or vLLM |
| RAG | Qdrant or pgvector; bge-m3 or e5; BM25 + dense vector hybrid retrieval, cross-encoder reranker |
| Code understanding | Tree-sitter AST-aware chunking, Git history indexing |
| Agent layer | LangGraph or handwritten state machine; Pydantic structured output |
| Tool interface | MCP; existing health, metrics, logs, traces, code and Git; original future plan includes CI and sandbox tools |
| Sandbox | Docker with resource limits, pytest, optional gVisor |
| PR bot | GitHub API via PyGithub |
| Backend | FastAPI, Celery + Redis, PostgreSQL incident records |
| Frontend | React + TypeScript, Recharts or Plotly, investigation timeline |
| Agent observability | Langfuse or OpenTelemetry tracing |
| Fine-tuning | Hugging Face TRL, PEFT/LoRA, Unsloth, Weights & Biases |
| Evaluation | Custom benchmark harness, pytest and results dashboard |
| DevOps | Docker Compose, GitHub Actions CI; Kubernetes optional later |

Alternatives listed in the original workbook are choices to evaluate, not dependencies to automatically install. Reuse the actual repository's established technology where compatible.

## Approved RAG design

- Framework: LangChain. Stage 1 uses LangChain Core documents.
- Corpus: reviewed Python, configuration, runbooks, incident reports, commit messages and diffs. Stage 1 uses immutable Git objects, exact path and revision allowlists, and additional secret and benchmark exclusion checks. Runbooks and incidents remain empty until specific blobs are approved.
- Chunking: Tree-sitter for Python, document boundaries for text, and configurable token limits. Citations carry paths, service and symbol when available, exact source positions, and revision IDs. Git diffs carry old and new coordinates.
- Vector index: Qdrant with cosine similarity and HNSW. Embeddings use `intfloat/e5-base-v2`.
- Retrieval: BM25 plus semantic search, 20 candidates per branch, Reciprocal Rank Fusion, and `cross-encoder/ms-marco-MiniLM-L6-v2` over up to 30 unique candidates. Return up to five chunks. Keep limits configurable.
- Maintenance: incremental indexing and optional full rebuild. Keep lexical and vector data on the same published corpus version.
- Verification: automated and manual retrieval evaluation, citation checks, and comparison of retrieval stages. Keep held-out labels separate and treat retrieved content as evidence.
- Deployment: hybrid and local-first. Python 3.12 in a dedicated environment, Qdrant in an optional Compose service in a later stage, configurable model execution location, and local CPU as the baseline.

Stage 1 implements ingestion and token counting. Stage 2 implements local
embedding generation, Qdrant indexing and dense retrieval. Stage 3 implements
BM25 and side-by-side retrieval. Retrieval Stage 4 implements rank fusion
and optional cross-encoder reranking. Retrieval Stage 5 adds incremental
indexing and local generation publication. Retrieval Stage 6 evaluates the
four retrieval configurations and verifies approximate traversal in isolation.

Snapshot approvals bind paths to exact Git blobs. Restricted Python selections
retain original source coordinates and cannot expand into full-file history.
The generation manifest tracks source provenance separately from revision-specific
citation IDs and the embedding input fingerprint. See the
[Stage 1 citation contract](rag/README.md#citations).

## Stage 2 dense retrieval

The CLI reads the same approved Git corpus and rejects incomplete ingestion.
Sentence Transformers loads the verified `intfloat/e5-base-v2` revision
`f52bf8ec8c7124536f0efb74aca902b2995e5bcd` locally. Queries and passages
use their respective prefixes and the Stage 1 token budgets. The CPU baseline
uses batches of eight and produces normalized 768-dimensional vectors.

Qdrant v1.18.0 runs under the optional `rag` Compose profile with persistent
storage and loopback-only host access. The collection `shira_dense_v1` uses
cosine similarity and HNSW with `m=16` and `ef_construct=100`. The collection
metadata binds it to the approved snapshot, model revision and corpus fingerprint.
Builds use insert-only writes for missing Stage 1 UUIDs and refuse mismatched
collections. Explicit repair uses conditional vector-only updates for invalid
points with approved payloads. The default corpus has 125 points. Qdrant
reported zero indexed vectors. Stage 6 verifies approximate traversal on
a separate synthetic fixture.

Every status and build checks the complete set of approved UUIDs and payloads,
and validates each vector for dimensionality, finite values and a unit norm
within an absolute tolerance of 0.00001. Search rechecks all identities and
payloads and validates returned vectors. A successful full verification can
be reused for 30 seconds by the same index instance. This bounds the window
for detecting external changes to unreturned vectors under a single-writer
assumption. Model provenance depends on the verified adapter and collection
metadata. The live audit additionally compared each vector with fresh E5 output.

The LangChain retriever returns up to 20 scored documents with original IDs
and citations. Its metadata filters apply before Qdrant ranks candidates.
Dense and lexical retrieval use the same keys for rank fusion.
See the [local setup and verification guide](rag/README.md#stage-2-local-dense-retrieval).

Both synchronous and asynchronous retriever calls disable automatic LangSmith
tracing before callback setup. Explicit callbacks and enclosing traced chains
remain controlled by the caller. Keep those boundaries local for Shira data.
The CPU-only PyTorch wheel explains unavailable CUDA support in the current
environment. GPU installation and testing remain deferred.

## Stage 3 sparse retrieval

`rag/corpus.py` centralizes approved ingestion, canonical UUID checks, content
hash validation, duplicate rejection, corpus fingerprinting and filter rules.
Both indexes use the same Stage 1 chunker and policy. They fail on exclusions
or an empty corpus. The snapshot revision and SHA-256 of the canonical
UUID-to-payload mapping identify the corpus. The mapping includes original
text and all citation metadata. Comparison requires matching identities and
the existing dense collection checks.

`rag/lexical.py` supplies the same deterministic tokenizer for both sides
of sparse matching. `rag/bm25.py` builds a local BM25Okapi model in ascending
UUID order. Each position maps to an approved chunk. Document frequencies
and average length are global. Eligible documents must satisfy all filters
and share a term with the query. Rank by descending raw score and ascending
UUID, including zero and negative matches. No index files or database writes
are needed for sparse retrieval.

`rag/retriever.py` shares the LangChain tracing boundary between both methods.
The CLI returns separate candidate lists with method-specific scores.
Each BM25 instance represents one snapshot. Rebuild it when the approved
inputs change. Generation publication rebuilds corpus-wide statistics from the
same approved payloads as the dense index. See the [BM25 usage and tokenization guide](rag/README.md#stage-3-local-bm25-retrieval).

## Stage 4 hybrid retrieval

This retrieval stage belongs to the investigation milestone. `rag/hybrid.py`
composes the existing LangChain retrievers with shared filters and per-branch
limits. It verifies the snapshot and payload fingerprint before retrieving.
Dense search still checks Qdrant integrity. Both branches preserve original
UUIDs, text and citations. The hybrid path rejects conflicting duplicates and
non-finite or unrepresentable scores. Each branch contributes up to 20
candidates by default. The retriever freezes its fields and revalidates
limits and model settings at execution. The comparison operation binds its
diagnostics to the query and corpus identity. It rechecks identity before
selection and before returning. No public method accepts a candidate pool.

The union is ranked by reciprocal rank fusion. For each UUID, sum
`1 / (k + rank)` for each branch containing it. Ranks start at one and
`k` defaults to 60. This allows a candidate found by just one method to
compete while avoiding arithmetic across incompatible score scales. The
retriever retains component ranks and raw scores for inspection. Exact
rational sums determine order and ties. Floating-point scores remain
available for JSON diagnostics.

`rag/reranker.py` lazily loads the pinned MS MARCO MiniLM-L6-v2 sequence
classifier on CPU. It scores up to 30 fused candidates using the verified
Stage 1 tokenizer and checks the actual pair budget. It caches the model
in-process, evaluates batches without gradients and returns one finite raw
logit per pair. Both ranking paths use UUIDs to resolve ties and return up
to five documents by default. Errors stop retrieval without fallback.
Per-directory locks serialize model initialization across concurrent calls.
The cache holds up to four successfully loaded models. Failed loads leave
the directory available for a retry.
The CLI comparison reuses a single candidate pool across all four methods.
See the [hybrid retrieval guide](rag/README.md#stage-4-hybrid-retrieval).

## Stage 5 index generations

`rag/generations.py` coordinates a single writer using a nonblocking
`flock` under ignored `data/rag/`. The writer ingests approved Git objects,
builds BM25 from the dense payload map and checks snapshot, corpus hash,
generation and count. It reuses vectors only after checking the previous
manifest, ownership, payloads, complete inventory, norms and vector digest.
The effective E5 input hash and embedding contract determine reuse. Citation
changes receive current metadata and UUIDs. Deletions disappear from both
indexes because the new collection contains only current approved chunks.

The writer records staging intent before creating a fresh `shira_gen_<uuid>`
collection. The collection metadata binds ownership, generation, approved
snapshot, model revision and corpus fingerprint. After insert-only writes,
the writer checks the stored vectors against the submitted values and records
their digest. It verifies the manifest on disk and atomically replaces
`active.json` in the same directory. A failed build leaves the previous
pointer usable. A missing pointer with remaining records fails closed.
The pointer checksum detects accidental loss of retained IDs. The store
rejects symlinked generation records, directories and writer locks.

A reader resolves one published manifest and reconstructs its approved corpus
from pinned Git objects. It checks the manifest digest and current exclusion
policy. Dense and hybrid pins verify the collection and vector fingerprint.
The pin starts the existing 30-second verification window. A subsequent full
scan rechecks the fingerprint as well as vector validity.
Hybrid retrieval requires matching generation IDs as well as corpus identity.
Both branches, RRF and MiniLM use the same pin even if the writer publishes
during the request. Sparse-only readers need only Git, the local manifest
and tokenizers.

Rollback validates a retained generation before switching the pointer.
Explicit cleanup checks staging ownership and only removes unpublished
collections. All published collections stay available to existing readers.
Legacy adoption requires the audited SHA-256 of sorted IDs, payloads and
vectors before copying the Stage 4 inventory from `shira_dense_v1`.
This design assumes trusted local files, shared writer
coordination and immutable published collections. Local atomic replacement
provides visibility to readers. It provides no distributed transaction or
power-loss guarantee. See the [generation guide](rag/README.md#stage-5-incremental-indexing).

## Stage 6 retrieval evaluation

The frozen benchmark lives in `rag/evaluation/v1.jsonl`, outside the approved
source roots. It contains model-assisted relevance judgments for 60 questions
pending independent human review.
Reviewers can inspect each UUID, revision, line range and rationale. The
evaluator checks both the dataset and approved corpus fingerprints before
running any query. It verifies the original Qdrant inventory before and after
the run. Ranking decisions use only the query and production retrievers.

The evaluator runs the lexical and dense retrievers independently and calls
the same hybrid comparison with and without MiniLM. It checks branch parity,
the fused union and the reranker cutoff. The report separates candidate
coverage from final ranking, development from held-out questions, and
unanswerable questions from ranking aggregates. It stores the ordered UUIDs
and timings under ignored `data/rag-evaluation/`.

Generation pinning and HNSW use separate disposable Qdrant instances with
temporary storage. The former builds fresh approved vectors and measures the
cost of loading a generation. The latter compares exact and approximate
neighbors of synthetic vectors and checks traversal using server telemetry.
See the [retrieval evaluation guide](rag/README.md#stage-6-retrieval-evaluation).

For future Investigation Agent integration, RRF without reranking is the
recommended candidate default, subject to downstream incident-level evaluation.
It led held-out recall@5 and hit rate@5 on this small corpus. MiniLM remains
optional for cases where its ranking improvements justify the CPU cost.
This recommendation leaves production retrieval defaults unchanged.

## Investigation Agent Stage 1

The `agent/` package owns the LLM boundary. Its separate Python 3.12
environment shares compatible LangChain Core and Pydantic pins with RAG.
The initial design proposed LangGraph orchestration and PostgreSQL for
future durable checkpoints. The model boundary uses Groq Cloud with
`openai/gpt-oss-120b`. The B6 comparison selected the single-call V1 default.
Stage 1 implements the async model session only. There is no paid fallback.

`LLM.complete` accepts typed messages and optional structured output or
native tool definitions. The Groq adapter uses ChatGroq with explicit
timeouts, zero SDK retries and a single guarded send per attempt. It
validates raw output before normalization and suppresses reasoning content.
Tool calls remain data. The deterministic mock and replay providers use
the same validation, accounting and telemetry path.

One shared session per investigation reserves attempts and estimated
tokens before each call. The default target is three to five calls with
a hard cap of ten attempts. Complete usage reconciles the reservation.
Partial or inconsistent usage retains each component's allowance, including
on HTTP errors. Reasoning counts are included in completion usage. The
configurable 32,000-token ceiling is local to the
session. It cannot enforce account-wide quotas or verify billing status.
Only bounded transient retries are allowed.

OpenTelemetry records operational counts, durations and error categories.
Automatic LangSmith tracing is disabled. Future integration must enforce
evidence permissions before transmission and keep held-out data outside
MCP and model access. RRF is the candidate retrieval default for later
investigations, with MiniLM optional. See the [agent guide](agent/README.md).

The owner verified text, strict JSON and native tools in three synthetic
Groq calls. The smoke test now checks the expected text locally as well.
The Traces MCP smoke client uses recent search results. Tempo search uses
the service tag filter and restores omitted leading zeroes on trace IDs
before passing them to strict lookup. Errors are checked before reading
success-only fields. These checks remain independent of the agent workflow.

## V1 baseline and evidence security

The approved V1 sequence follows **Measure → Improve → Automate**.
Build B1 evidence security and contracts, B2 isolated incident capture,
B3 deterministic one-call diagnosis, B4 scoring and evaluation, B5 a
live pilot and B6 distinguishable causal scenarios. Compare the iterative
Investigation Agent against that baseline before hardening and controlled
remediation. V1 remediation is limited to an approved restart with recovery
verification or a proposed code-fix PR tested in an isolated sandbox.
The original roadmap remains the historical plan.

B1 implements an application boundary under `agent/baseline/`. Use the
same authorization, projection and typed claim validation for both future
investigators. Only restricted Health, Metrics, Logs, Traces and reviewed
RAG evidence is eligible. Direct Code and Git access, control endpoints,
evaluation data and unrestricted local tools remain outside the boundary.
Local provenance and SHA-256 integrity checks bind facts to an incident.
The cloud projection contains only typed facts, relative times and opaque
citations. RAG indexing approval is separate from cloud approval. The
existing corpus pin and policy must match, and a distinct review must
authorize the exact summary. Raw excerpts are denied.

Observable failures and underlying causes have separate fields. A cause
requires correlated, independent log and trace evidence with compatible
events and service relationships. Healthy requires affirmative evidence.
Operational failures have a separate contract. These checks establish
structural support under trusted normalization. They cannot authenticate
raw service data, prove causation or isolate processes. B2 must separate
truth and capture storage from the investigator. B3 must guard dispatch,
normalize untrusted responses and pin the exact bundle across disclosure
and validation. See the [agent guide](agent/README.md).

## B2 isolated capture

The evaluator uses a standalone, per-incident Compose project on a
dedicated rootless Docker engine. Production Alloy discovers containers
across its daemon, so project naming alone cannot isolate telemetry.
The runner checks a private socket, attested engine and image IDs,
internal networking, zero host ports and owned resource identities.
The lab uses Gateway, Orders, PostgreSQL, Tempo and a temporary client.
Direct metric snapshots and owned access logs replace shared collectors.

The evaluator holds fault configuration, raw observations and provenance
outside the repository. A restricted reader receives only an allowlisted
export after source correlation, recovery and cleanup. Failed or interrupted
runs remain quarantined. Direct snapshots retain backend identities.
Before B5, verify parity with the MCP evidence available to the investigator.
B3 remains responsible for dispatch authorization, trusted normalization
and B1 disclosure. See the [capture guide](evaluation/capture/README.md).

The WSL acceptance run verified a private rootless Docker engine and a
Bubblewrap reader restricted to one read-only export. Each live run must
repeat the identity and isolation checks. The reader probe verifies the
handoff boundary. A future investigator must run under equivalent restrictions.

## B3 isolated one-call investigation

The host broker accepts a pinned B2 export or a fixed MCP transport.
It validates dispatch arguments, binds lookups to the current trace search
and seals only scoped facts. A complete Gateway capture yields 13 records.
The ten paired trace observations retain the Orders dependency and local
ID mapping. Direct backend identity is explicit. B2 health uses the complete
ten-request workload with affirmative evidence. The MCP path retains B1's
service-wide checks. Unapproved RAG summaries stay outside the request.

The isolated worker receives sealed evidence through pipes. The host and
worker must agree on the B1 request fingerprint before the host sends the
single structured request. The worker validates the response against the
same evidence. One 30-second deadline covers collection, isolation,
inference and validation. Operational failures carry no diagnosis.
See the [agent guide](agent/README.md).

## B4 offline evaluation

The trusted evaluator pins input and judgment digests separately. Only
after investigation ends does it read the judgment. It checks completed
capture diagnoses against the pinned projection and scores the validated
result using provider-independent rules. Reports retain exclusions,
failures, denominator counts and unknown measurements. Private publication
is atomic and refuses replacement. Synthetic judgments have separate
causal accounting. See the [evaluation guide](evaluation/baseline/README.md).

The B4 engineering fixtures measure implementation behavior only.
B5 separately verified isolated MCP parity and live compatibility.

## B5 isolated MCP parity

The evaluator runs the four existing FastMCP servers with initialized
MCP client sessions in a networkless Bubblewrap process. A trusted
broker permits fixed HTTP reads through the owned B2 capture container.
The worker has no Docker socket, evaluator files or production endpoints.
Prometheus scrapes Gateway every second. Loki ingests only matching owned
Gateway access logs. Tempo is the same isolated instance used for direct
capture. Both additional containers use temporary storage and join only
the verified internal incident network.

The scoped path uses a timed health check, explicit metric and log windows,
and Tempo discovery followed by at most ten bound lookups. Search alone
does not establish status. The collector verifies the linked Gateway client
and Orders server spans. A missing external root may authorize discovery
only. The original service-wide MCP queries retain their existing defaults.

The evaluator compares the two paths and pins the sealed MCP bundle.
The investigator receives only the approved records. The original collection
uses 16 MCP calls. A later investigation reads one pinned handoff and applies
the same B1 projection and isolated diagnosis validation. Capture preparation
and indexing delay are measured separately from the investigator deadline.
See the [B5 parity notes](evaluation/baseline/README.md).

## B5 frozen pilot

The evaluator freezes the ordered captures, independent judgments,
implementation digest, prompt, schema, scoring version and token
reservations before live authorization. It verifies the full MCP handoff
before selecting the approved evidence view. The isolated worker and
the evaluator both validate citations against that view. The evaluator
reads the private judgment only after the investigation ends.

The pilot uses the existing investigator and Groq adapter with a separate
4,096-token completion allowance and a 16,096-token per-case ceiling.
The ceiling combines the 12,000-token input limit and the completion
allowance. Each case reserves its actual conservative estimate plus 4,096.
The run limit is the exact sum of those reservations. One attempt and
zero retries apply to every case. The standard baseline retains its
1,024-token allowance. The completed pilot used one durable marker and
one scored receipt per case. The evaluator serializes execution, waits
65 seconds between cases and stops on uncertain delivery. It preserves
validation failures as scored outcomes. The [measured baseline](PROGRESS.md)
and [pilot procedure](evaluation/baseline/README.md) record the results
and the limits of the private evidence.

## B6 genuine causal vertical slices

The evaluator runs two isolated engineering cases on the attested rootless
lab. The same Gateway GET /orders request produces HTTP 500 in each case.
Stopping the owned PostgreSQL container causes an actual Orders checkout
failure. A private Orders image with one reviewed field-access change
raises an exception during serialization after a successful checkout and
read. The reference and variant share their instrumentation. Both cases
use the published applications as the starting point and keep the private
interventions outside production.

The trusted capture helper supplies a fresh trace identity for the measured
request. The host binds a single-use grant to the incident, request receipt,
time window, private socket, engine, resource IDs, images and pinned mounts.
Only the capture path issues this grant. The journal records its use for
audit and cannot restore it. The isolated Traces MCP worker can request only
the authorized lookup through the host broker. The worker has no network or
Docker socket. Scoped search remains available for requests without a trusted
receipt. Tempo search reliability remains unresolved.

The direct trace checks the request independently of the MCP result. A
complete MCP trace must match the measured request, HTTP chain, peers and
operation timing. Owned Docker access lines establish the parent HTTP
status. Dependency and serialization operations have null HTTP status.
The operation span and structured log must agree on trace, span, event and
timing. They are distinct records from the same operation, so they share
instrumentation and failure modes.

The evaluator retains raw observations, the ownership journal and truth
privately. A networkless worker receives only the selected typed handoff.
The host compares its cloud projection with the worker's projection.
Only opaque citations, request groups, relative offsets and approved facts
enter the request. The deterministic validator requires a matching symptom
and corroborated cause. It rejects database attribution for the serialization
case. The engineering checks make no model calls.

The controller enforces a 45-second activation lease. Variant readiness
reserves 25 seconds for the measured workload and its evidence. The lease
depends on the running controller. A hard kill or daemon outage can require
explicit, ownership-checked reconciliation. Recovery reinitializes disposable
empty PostgreSQL storage or restores the reference image and verifies the
same synthetic row. Publication requires recovery, cleanup and isolation.
See the [B6 evaluation and runbook](evaluation/causal/README.md).

## B6 causal benchmark and evaluation

The benchmark uses eight fresh, independent incidents across development
and held-out splits. Each split has two distinguishable failures, a positive
healthy control and a separate limited-evidence incident. The evaluator
withholds whole causal records from the limited view and retains the
original HTTP response. Only one view of each incident is eligible.

The trusted host checks ownership, request correlation, source digests and
the versioned `b6-evidence-v1` or `b6-reference-v1` record. It sends the
`b6-worker-allowlist-v2` projection into a fresh networkless process.
The process sees typed facts, opaque citations, request groups and offsets.
The host retains private identities, provenance, intervention records and
judgments. It checks the reconstructed request and validates diagnoses
against the original view. The evaluator reads each judgment after the
investigation. Split isolation depends on the trusted evaluator account
and application controls.

The `b6-response-receipt-v3` contract distinguishes model replies, provider
responses and absent responses. A validation failure requires a model
reply. The `b6-consistent-usage-v3` policy checks every attempt before
aggregation, counts reasoning within completion and preserves missing
measurements. Contradictory usage stops execution and retains conservative
charges. The evaluator regrades pinned outcomes against the exact view,
judgment and receipt in manifest order. It measures citation existence
separately from claim support. Partial results remain provisional.

The guarded baseline requires a frozen manifest, a split-specific
authorization and an owner-controlled registry. It records durable one-use
claims before sending. Each case has one attempt, zero retries, a 30-second
deadline and at least 65 seconds between requests. The host checks the exact
serialized body. Billing eligibility and available quota require operator
attestation. The frozen single-call development run passed authoritative
verification with four correct cases, four wire sends and 6,189 total tokens.

The LangGraph candidate has separate offline and guarded development
profiles. Its investigation node calls the shared LLM session. The
validation node terminates immediately on an accepted diagnosis, including
explicit uncertainty. Only a typed contract rejection with supported claims,
known citations and consistent usage can reach reconsideration. The host
verifies the same projection in the networkless worker for every attempt.
The model receives a fixed correction instruction and the original evidence.

Offline execution allows three attempts. The live development profile allows
two attempts, a cumulative 16,000-token reservation and a 135-second
cooperative deadline. A 65-second receipt-to-dispatch interval applies
within and between cases. Intra-case waiting counts toward investigation
latency. A fresh Groq adapter checks the exact body for each call. The
registry lock, architecture-specific claims and chained attempt receipts
prevent automatic replay and preserve uncertain delivery. The evaluator
reconstructs each attempt, grades the terminal result and includes all
attempts in resource totals and per-case medians.

The `b6-causal-first-v2` policy requires at least one additional supported
cause with no loss in overall correctness or increase in unsupported causes,
healthy false positives or operational failures. Both runs require verified
security and complete measurements. Median tokens and latency must each stay
within three times baseline, and median attempts must be at most three.
At a baseline ceiling of two supported causes, retain the baseline. Both
profiles must be approved and pinned before either held-out comparison run.
The live development candidate tied the baseline on all four cases. Each
accepted the first response. The candidate used 6,049 tokens and had median
end-to-end latency of 1,663.12910 ms. These four observations establish
development behavior with no evidence of a comparative advantage.

The paired controller derives the held-out candidate configuration from the
evaluated live profile and the controller source. It preserves the graph,
prompt, model, routing and investigation budgets. Before either run, the
owner pins the manifest, both profiles and the pair. The controller stores
the pair once in the canonical root and the private registry. The baseline
runs first under its existing authorization. The candidate requires a fresh
authorization bound to the verified baseline report and authorization pins.
Each architecture claims its own incident groups. The evaluator verifies
the candidate's chained journal and all attempt receipts before adapting
the verified outcomes in memory for the unchanged V3 gate. The comparison
uses total per-case tokens, all attempts and full investigation latency.
Partial execution, unverifiable security and missing measurements block a
comparative pass.

### V1 architecture decision

The single-call investigator is the V1 default. The four held-out cases
tied, with two supported causes per architecture and zero net gain.
The baseline reached the causal ceiling. Under the unchanged gate, the
candidate failed the mandatory improvement check and passed the other
seven checks. Neither live split triggered reconsideration. LangGraph
remains an evaluated alternative. The benchmark provides no evidence of
an advantage from additional orchestration on these cases.

The historical development verifier required an exact journal directory.
The paired controller later added a nested held-out directory. The separate
[coexistence verifier](evaluation/causal/candidate/verification.py)
revalidates the development journal and accepts that child only after
authoritative verification of the pinned pair. The evaluated implementations
and profiles retain their original fingerprints.

The single-call V1 investigator uses approved
evidence boundaries. Direct Code and Git MCP access remains
withheld. Limited restart and recovery verification require human approval
and safety checks. Proposed pull requests remain subject to scope and
safety gates. See the [results](evaluation/causal/RESULTS.md),
[benchmark protocol](evaluation/causal/BENCHMARK.md) and
[candidate runbook](evaluation/causal/candidate/README.md).

### C1 manual investigation

The host scopes one recent Gateway `GET /orders` request and issues a
fresh incident identity. A networkless MCP worker uses fixed Health,
Metrics, Logs and Traces operations. One scoped search candidate can
authorize one lookup. For HTTP 500, the host alone can make a bounded
Orders Loki read with the same interval. The investigator worker receives
only the approved B6 projection. Only the host mediates provider access
and validates the diagnosis and citations. No tool calls or retrieval
expansion come from the model.

The [C1 runbook](agent/README.md#c1-manual-investigation) records the
local checks. A loopback Gateway URL required a C1-specific normalization
before applying the original HTTP chain validator. Compose uses the
operational Orders entrypoint for the list request. It wraps the existing
middleware and session in a bounded HTTP span and records checkout, read
and nonempty serialization as direct children. It suppresses automatic
SQL telemetry for this session and preserves the original exceptions.
The B6 image builder still verifies the original Orders source.

The local mock check reached the isolated investigator and returned an
accepted healthy diagnosis. Critical evidence came from the linked HTTP
responses, checkout and successful read. The direct Orders Loki failure
path remains synthetic-only. Neither this check nor the frozen comparison
establishes operational accuracy across other incidents.

### C2 opt-in retrieval

The [C2 runtime](agent/README.md#c2-opt-in-operational-retrieval) keeps the
single-call investigator and C1 evidence validator. After collection the
host selects a fixed Orders query from validated operations. A separate
CPU subprocess verifies the independently pinned generation and runs one
E5 and BM25 search with reciprocal rank fusion. It checks the complete
server-backed vector inventory before and after the search. The process
returns only a typed result. The networkless investigator receives the
approved `reads_database` summary with an opaque `ctx_` citation. Only
`ev_` citations can support symptoms and causes.

Ordinary unavailability or timeout falls back to C1. Integrity failures
stop before inference. The first generation reused the legacy vectors and
retained the original corpus and approval boundaries. The local mock
accepted the context and healthy diagnosis without fallback. C2 uses a
separate prompt and report contract. The frozen evaluation covers the
original investigator only.

### C3 operational safety

The host checks report citations against the projected operation facts and
recomputes accepted charges. The original view is needed for provenance
validation. A separate [eligibility contract](agent/README.md#remediation-eligibility)
requires a trusted report digest, original evidence, an exact action and
target, and a fresh expiry. The restart allowlist is empty. Neither a
database connection failure nor a serialization exception justifies
restarting Orders.

### C4 isolated recovery

The separate [C4 workflow](agent/README.md#c4-isolated-orders-recovery)
requires a correlated Gateway 502, failed Orders connection, direct
readiness failure at the previously verified endpoint, a stopped
container in an owner-pinned lab and healthy
dependencies. The investigator sees opaque references and typed facts.
The host binds the original evidence, report and exact target to one
proposal. A human approves the digest before a durable one-use claim.
The only action starts that stopped Orders container. Independent
post-action checks establish recovery. Uncertain delivery requires
read-only reconciliation. C3 stays denial-only. The separate owner
terminal verifies and exclusively pins the canonical investigation
and approval records. It requires the exact typed approval and has no
dispatch step. One isolated Docker acceptance verified recovery after
mock diagnosis and a single owner-approved start. The controller
uses a rootless engine with an internal bridge, an isolated read-only
probe and a disposable database. Its lifecycle journal binds the healthy
baseline, single controlled stop and scoped cleanup to exact resource IDs.
The v3 contract requires endpoint removal and excludes reused addresses.
The same verified stop can yield a connection timeout or host unreachable
at connect. Neither observation alone qualifies. A temporary resolver
error cannot qualify.
The fixture check covers both synthetic records and every returned field.

### C5 live operational acceptance

The [C5 runner](agent/README.md#c5-live-operational-acceptance) uses
the selected single-call investigator and the existing Groq adapter.
The isolated collector validates the HTTP chain, access record and
operation spans before projecting a healthy reference. The context case
also requires the verified C2 generation and the approved summary.
The outage case uses the v3 stopped-process evidence and a separately
versioned live investigation. The same 502 trace lacks an Orders server
span, so C1 stops before inference.

The host checks the serialized request budget and digest, enforces
receipt-to-dispatch spacing and persists one claim per case. A separate
outage-only authorization can bind an expired, cleaned source with two
accepted healthy receipts and no stop or outage claim. A durable exclusive
slot prevents a second continuation. The owner terminal and recovery
workflow each verify the live receipt against the evidence and report.
The existing approval, target, freshness, one-use dispatch and independent
recovery checks apply. The model has no authority to initiate an action.

## Long-term investigation and remediation goals
Collect live evidence, propose and test three competing hypotheses, cite actual log and code locations and acknowledge insufficient evidence. Never fabricate an incident or force a diagnosis. Keep agent state/retries bounded and recorded. Generated fixes must be tested in isolated resource-limited environments, challenged by critic, audited and human-approved before merge; avoid unapproved live changes.

## Evaluation and safety
Ground-truth root-cause and correct-fix annotations must remain independent from generated answers. Evaluate detection precision/recall/time-to-detect, root-cause accuracy, fix success, cost and latency. Keep test scenarios separable from model training and RAG answer leakage. Log failures, retain reproducible configurations and conduct original ablations. Human approval, command allowlist and audit log are original requirements.

Before held-out investigations, enforce the same evidence restrictions across
RAG, Code MCP and Git MCP. Direct file reads, search, commit messages, diffs and
blame can otherwise reveal excluded material. Stage 1 applies the policy only
to ingestion. Automated filters supplement human review of exact content.
The tracked retrieval benchmark exposes its questions and judgments through
repository reads and Git history. Future Code and Git MCP controls must cover
`rag/evaluation/`, evaluation reports and tests, and any search, diff or
history response that could reveal held-out labels. Keep those materials
outside the investigation tools' evidence scope.

## Decision record
The owner approved the RAG stack after completing the RAG learning phase. See the design above and [Stage 1 corpus policy](rag/README.md).
