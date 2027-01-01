# Shira — Current handoff and progress

The initial handoff came from the owner and the original workbook. The workbook's status cells are outdated. The RAG sections below record checks performed against the repository.

## V2 Stage 2 · Monitoring and adaptive investigation

The [Stage 2 guide](shira/STAGE2.md) covers the monitoring loop, scoped
evidence reads, provider selection and application-specific hybrid retrieval.
Routine monitoring uses zero model calls. The host validates the evidence
for a proximate dependency failure. The reason that dependency failed remains
unknown. Repair execution stays disabled.

The consolidated run passed **900 tests with 4 skipped**. The final review
found that a trace detail could have the correct ID but a different root
start time. The collector now checks both. All 14 affected checks passed,
including the new mismatch case. The disposable Qdrant 1.18.0 server
preserved the exact vector digest across repeated searches and reopening.
The in-memory client changed one of two vectors during cosine normalization.

The six-case scripted comparison used synthetic incidents and real E5 and
Qdrant retrieval. Adaptive investigation supported both dependency failures
and abstained on four incomplete or conflicting cases. The deterministic
and single-call paths abstained on all six. Retrieval added context without
changing the outcomes. Adaptive investigation is the default candidate.
Hybrid RAG remains optional. The comparison measured workflow behavior and
token reservations. Live provider compatibility and accuracy remain open.

Stage 3 starts with real telemetry integration and broader causal reasoning.
Other open requirements include authorized repository-level source discovery,
durable recovery of queued incidents, Qdrant collection retention, retrieval
performance evaluation and bounded live provider validation.

## V2 Stage 1 · Application-independent foundation

The [Stage 1 guide](shira/README.md) documents the local CLI and backend.
The private SQLite registry tracks application roots, services and revisions.
Each read checks the current registration. The bounded cache holds validated
configuration only. A revision change invalidates existing MCP sessions and
selects a new retrieval database. The six scoped MCP interfaces accept no
caller-supplied targets or queries. The host uses fixed numeric loopback
HTTP endpoints with explicit ports and resolves credentials from dedicated
environment variables.

The consolidated review passed **576 tests** with **2 skipped**. This
includes 49 Stage 1 tests, 290 V1 agent and investigator tests, 146 V1
MCP tests and 91 RAG tests. The skipped generation checks require local
CPU models and Qdrant. The isolated acceptance run used real Python and
Node.js processes, local files, Git, SQLite and six MCP stdio sessions.
Both applications produced cited HTTP 503 symptoms. Docker inspection
used a simulated Engine over a Unix socket. Prometheus, Loki and Tempo
used simulated HTTP responses. Docker Desktop was unavailable and the
host had an unidentified listener on port 5432. The private network
namespace established independence from the demo stack.

Stage 1 leaves causal diagnosis unresolved. The local FTS5 index stores
reviewed source excerpts by application and revision. A future hybrid
integration needs approved source bindings, isolated Qdrant collections
and matching BM25 generations. The [retrieval design](shira/README.md#relationship-to-qdrant-hybrid-retrieval)
describes the remaining work.

## V1 checkpoint

The [release overview](README.md) and [C5 acceptance record](agent/README.md#c5-live-operational-acceptance)
cover the selected investigator, approved retrieval, isolated recovery and
the three live operational checks. The earlier checkpoints below record
the project's development history. Production reliability and PR generation
remain outside V1.

## Earlier checkpoints

- V1 baseline B1–B5 published. B6 selected the single-call investigator as the V1 default. C1 passed local mock acceptance for Gateway `GET /orders`.
- Phase 3, Investigation Agent. The six MCP servers precede the RAG milestone.
- Stage 1 was pushed at `0b3cda5`, Stage 2 at `884ad1b` and Stage 3 at `dc456cc`.
- Retrieval Stage 4 was pushed at `004cef3`. Stage 5 incremental indexing passed final pre-commit verification.
- Stage 5 was pushed at `89ec8b0`. Stage 6 retrieval evaluation passed final verification.
- RAG Stage 6 was pushed at `df739e0`. Investigation Agent Stage 1 passed the owner-run live checks and local regression verification.
- Detection evaluation has a trial runner and evaluation tools for latency and HTTP 500. Full fault coverage and live detection-time verification remain open.

## Owner-reported implementation
Existing Dockerized e-commerce microservices: Gateway, Orders, Payments, Inventory. Technologies include FastAPI, PostgreSQL, Docker Compose, Prometheus/metrics, tracing/observability and MCP servers. Exact paths, schemas, endpoints, telemetry configuration and implementation status of other components require a repo inspection.

### MCP servers — reported completed
- Health MCP
- Metrics MCP
- Logs MCP
- Traces MCP
- Code MCP
- Git MCP

The last completed Git MCP exposes six read-only tools: git_status, git_log, git_show, git_diff, git_branches, git_blame.

Reported verification of Git MCP: 39 passing unit tests, all six tools exercised via an actual MCP client, Python compilation and integration tests successful. Changes committed and pushed. At handoff time local main was synchronized with origin/main.

Reported commits:
- 67b9a81 — feat(git-mcp): add read-only Git inspection server
- b930953 — test(git-mcp): add Git MCP unit tests

Do not assume these hashes are current HEAD or that tests still pass. Verify locally as requested.

## RAG Stage 1

- Code lives in `rag/`. See [RAG Stage 1](rag/README.md) for the exact allowlist, exclusions, verification commands and citation format.
- The snapshot includes three complete service source files, four reviewed Orders ranges and five configuration files. Git history is restricted to four reviewed commits. No runbooks or incident reports have been admitted.
- Dedicated CPython 3.12.16. Preflight resolved all required Linux wheels before installation into `rag/.venv`. Model verification uses only the two tokenizer files.
- Corrective review on 2026-12-24. Repository discovery, blob and span approvals, exclusion reporting, diff provenance, tokenizer validation, bounded splitting and Git ignore rules were updated.
- The owner approved the Orders ranges and the message and Alloy diff from `57a613f`. The final content review found no credentials, injection logic or held-out answers in the selected material. The additions produced 21 Orders chunks, one commit message and one diff. All 102 original documents retained their IDs, content and metadata.
- Verification: `rag/.venv/bin/python -B -m pytest -q -p no:cacheprovider rag/tests` passed 45 tests. All 46 installed packages passed the dependency check. The real-tokenizer smoke run returned 125 unique chunks from the root and two subdirectories. Source slices and both sides of Git diff references resolved against pinned objects. Every chunk fit the E5 limit and a MiniLM pair with a 128-token query.
- The 16 approved Stage 1 commits were pushed to `origin/main` at `0b3cda5`.

## RAG Stage 2

- Added local E5 inference in `rag/embeddings.py`, Qdrant collection safeguards in `rag/index.py`, and LangChain retrieval in `rag/retriever.py`. The CLI exposes `build`, `status` and `search`. The optional `rag` Compose profile uses a digest-pinned Qdrant v1.18.0 image and persistent storage.
- Verified the E5 revision and asset hashes. PyTorch 2.11.0+cpu reported no available CUDA devices. CPU inference produced finite, normalized 768-dimensional query and passage vectors.
- The live build inserted 125 approved points. A repeat build reused all 125 and inserted zero. Stored payloads matched the original LangChain documents. HNSW settings were verified separately from search execution. Qdrant reported zero indexed vectors, and default top-20 results matched explicit exact search.
- The Orders pagination query returned `list_orders` first with the service filter and second without it. The gateway payment query returned `create_payment` first with the gateway filter. These are smoke checks on representative queries.
- Verification on 2026-12-24 included 45 Stage 1 regression tests and 69 passing tests in the full suite with `SHIRA_RAG_INTEGRATION=1`. The dependency check passed for all 79 installed packages. See [verification commands](rag/README.md#stage-2-local-dense-retrieval).
- The corrective pass added full vector validation, explicit conditional repair, model identity checks and automatic tracing suppression for synchronous and asynchronous retrieval. The CPU-only PyTorch 2.11.0 wheel lacks CUDA support. WSL detected the RTX 2050. No driver or package changes were made.
- The full suite passed **93 tests** with live Qdrant writes blocked, including all 45 Stage 1 regressions. The 24 new regression cases use doubles for malformed vectors, identity conflicts, interrupted builds, repair, verification expiry and tracing. The dependency check passed for all 79 packages.
- All 125 UUIDs, payloads and citations matched Stage 1. Independently re-embedding all passages with the pinned E5 model produced a maximum absolute component difference of 6.11 × 10⁻⁸. The repeat build reused 125 points, added zero and repaired zero without re-embedding. The collection fingerprint stayed at `1194f3b7358ecc2d35cc85c49569874f2e44e60d6e9d49d127def6455ce94351`.
- Stage 2 was approved and pushed. Local and remote main matched at `884ad1ba20e5ebe1733904740abf4e3b31fbd4f4` with 54 reachable commits before Stage 3.

### Unfiltered Orders dense baseline

Query “Why does GET /orders return 422 when the page size is too large?” on
snapshot `b930953`, collection `shira_dense_v1`, pinned E5 CPU inference,
cosine similarity, no filters, and Top-K 20. The relevant Orders handler
ranked second. Scores are rounded to six decimals. IDs show the first eight
characters of each Stage 1 UUID.

| Rank | Score | Chunk ID prefix | Source and lines |
| ---: | ---: | --- | --- |
| 1 | 0.815006 | `2f81ddd7` | loki config 21–27 |
| 2 | 0.801901 | `f2c59cb3` | orders `list_orders` 205–220 |
| 3 | 0.787669 | `d28fdcf9` | orders 178–180 |
| 4 | 0.785486 | `349bc3ae` | payments `list_payments` 65–70 |
| 5 | 0.784917 | `e031c11d` | loki config 28–31 |
| 6 | 0.783127 | `95f6f22d` | orders 202–204 |
| 7 | 0.782451 | `992d5e39` | gateway 42–63 |
| 8 | 0.782344 | `dd1b2174` | inventory `ReservationCreate` 31–33 |
| 9 | 0.780972 | `113e6fe5` | orders 81–83 |
| 10 | 0.780577 | `4ce3a8a4` | gateway `get_order` 70–72 |
| 11 | 0.780235 | `20a012d2` | orders `OrderCreate` 84–87 |
| 12 | 0.779488 | `e97cae82` | inventory 71–94 |
| 13 | 0.779383 | `c5592f88` | gateway 21–41 |
| 14 | 0.779007 | `2cc56ac5` | orders 221–223 |
| 15 | 0.778866 | `87dacbe5` | orders `get_order` 224–235 |
| 16 | 0.777124 | `2db79d43` | orders `serialize` 165–177 |
| 17 | 0.774985 | `4e873cfe` | tempo config 1–3 |
| 18 | 0.774791 | `c97774e9` | gateway `list_orders` 65–68 |
| 19 | 0.774731 | `dc22a3b2` | tempo config 1–23 |
| 20 | 0.774504 | `fdd078b8` | payments 73–75 |

## RAG Stage 3

The local BM25Okapi index uses `rank-bm25==0.2.2` with `k1=1.5` and `b=0.75`.
Both retrievers use the approved Stage 1 loader, UUIDs, metadata and corpus
fingerprint `5743f26c568a9684d846233168a42a3d5a254d93e4244ed1814a0228a7b82c7c`.
The 125 chunks comprise 58 code, 27 configuration, four commit messages and
36 diffs. Sparse retrieval uses in-memory term counts and global statistics.
The CLI supports `search --method bm25` and `search --method compare`.
See the [usage and tokenization examples](rag/README.md#stage-3-local-bm25-retrieval).

On 2026-12-24, all **142 tests passed** on WSL, including the original 93
and 49 new cases. The live E5 and Qdrant test ran with writes blocked.
The dependency check passed for all 80 packages. A live comparison with
the Orders and code filters returned three results from each method, with
the Orders handler first in both. Default dense search and status passed.
The 125-point collection remained complete. All IDs and payloads matched
Stage 1. The SHA-256 of sorted point IDs, payloads and vectors before and
after verification was `1194f3b7358ecc2d35cc85c49569874f2e44e60d6e9d49d127def6455ce94351`.

### Development comparisons

Each query used identical text, no filters and Top-K 20 on `b930953`.
The nine manually selected targets were current source-code and configuration
chunks, one per query. Both methods searched all 125 approved chunks,
including Git diffs and commit messages. The target column gives the service
or configuration, lines and UUID prefix.
Overlap counts shared UUIDs across the two returned lists. Dense returned
20 candidates each time. A miss means the selected chunk fell outside
the returned set. These diagnostics do not measure benchmark recall or
exhaustively label relevance.

| Query | Target | Dense rank | BM25 rank | BM25 count | Overlap | Dense warm ms | BM25 warm ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Why does GET /orders return 422 when the page size is too large? | Orders 205–220 `f2c59cb3` | 2 | 1 | 20 | 10 | 54.317 | 0.769 |
| Where does the gateway forward payment creation requests? | Gateway 74–76 `78a5123b` | 1 | 3 | 20 | 9 | 49.296 | 0.522 |
| How does Alloy assign the service label to Docker logs sent to Loki? | Alloy 10–18 `6466d7ae` | 17 | 4 | 20 | 13 | 51.177 | 0.558 |
| `reserve_stock` | Inventory 80–96 `1780273b` | 3 | 3 | 14 | 14 | 45.852 | 0.410 |
| HTTP 409 insufficient stock | Inventory 80–96 `1780273b` | 2 | 1 | 20 | 14 | 45.273 | 0.448 |
| GET /inventory/{sku} | Inventory 72–78 `b2c9959e` | 2 | 2 | 20 | 14 | 45.874 | 0.466 |
| `PAYMENTS_URL` | Gateway 1–23 `e9d6a19a` | Miss | 7 | 20 | 10 | 43.941 | 0.427 |
| What happens when a shopper asks for more units than are available? | Inventory 80–96 `1780273b` | 5 | 7 | 13 | 6 | 50.115 | 0.572 |
| How can a client look up a purchase that does not exist? | Orders 224–235 `87dacbe5` | Miss | 13 | 20 | 10 | 49.817 | 0.544 |

Dense reproduced the complete Orders baseline order. It ranked the payment
route and the stock paraphrase higher. BM25 recovered the two missed
targets. The exact configuration key ranked seventh because the query also
matched constituent terms. The two short BM25 lists contained every
eligible match.

### Local timing

One WSL CPU process used four OpenMP and MKL threads and local model files.
Wall time used a monotonic clock. Loading both tokenizers took 34.1 ms.
BM25 construction took 619.5 ms including Git ingestion and chunking.
A separate ingestion took 597.0 ms. Building BM25 from those preloaded
documents took 11.5 ms. Dense initialization took 604.7 ms including
ingestion, and loading E5 took 7,829.3 ms. The existing Qdrant collection
was reused throughout.

The cold Orders call after setup took 129.8 ms for dense and 0.780 ms for
BM25. Dense included the initial full vector check. The table reports
median retriever time for each query over three repeat passes. Across the
27 warm calls per method the medians were 48.0 ms and 0.525 ms respectively.
Dense calls include embedding, collection checks and loopback requests.
The timings exclude CLI startup and JSON output. The process peak resident
memory was 147 MiB after sparse construction and 863 MiB after both paths
ran. These are process high-water marks and exclude the Qdrant server.

### Stage 3 corrective verification

BM25 now validates the binary64 range for `k1` and rejects any non-finite
score before ranking. The CLI enforces strict JSON output. The sparse-only
test blocks E5 initialization, Qdrant construction and database access.
All 153 tests passed on WSL with live E5 and Qdrant checks and writes blocked.
The 11 added cases cover numerical limits and failure paths. All 80 packages
passed the dependency check. The 13 proposed file states passed in a temporary
clone with the dense test fixture updated before the dense index. The ordered
candidate UUIDs matched the pre-correction run for all nine queries on both
retrievers. The Qdrant fingerprint matched the value recorded above.

## RAG Stage 4

The restored Stage 3 baseline at `dc456cc` passed all 153 tests on WSL.
Local and remote main matched with 67 reachable commits. The live Qdrant
collection matched all 125 approved payloads and the original vector
fingerprint. Stage 4 adds `rag/hybrid.py`, `rag/reranker.py` and three new
CLI methods. The existing dependency pins support local inference.
See the [hybrid usage guide](rag/README.md#stage-4-hybrid-retrieval).

The full suite passed **193 tests** with live E5, MiniLM and Qdrant checks
and database writes blocked. The 40 new cases include one live integration
test. The CLI smoke test confirmed strict JSON, the original default
and comparison behavior, and the new methods with automatic tracing blocked.
All 80 installed packages and 13 direct pins passed dependency checks.

### Four-method development diagnostics

The nine Stage 3 queries used the same unfiltered 125-chunk snapshot.
The complete ordered dense and BM25 UUID lists matched the Stage 3 digest
`e74adc0a0f16e070f85877c83b617fdd1d8b15ee87beec7b68e339a7445853df`.
Dense returned 20 per query. BM25 returned the counts shown below.
RRF ranked the full union with `k=60`. MiniLM scored up to 30 candidates.
Both hybrid methods returned the first five. Ranks above five show where
the selected target landed in the full pool, verified with a larger output
limit. A miss means the target was outside that branch's top 20.

| Stage 3 target | Dense rank | BM25 rank | BM25 count | RRF rank | Union | MiniLM rank | Scored |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Orders pagination `f2c59cb3` | 2 | 1 | 20 | 1 | 30 | 1 | 30 |
| Payment creation `78a5123b` | 1 | 3 | 20 | 2 | 31 | 1 | 30 |
| Alloy service labels `6466d7ae` | 17 | 4 | 20 | 10 | 27 | 9 | 27 |
| `reserve_stock` `1780273b` | 3 | 3 | 14 | 3 | 20 | 3 | 20 |
| HTTP 409 `1780273b` | 2 | 1 | 20 | 1 | 26 | 1 | 26 |
| Inventory endpoint `b2c9959e` | 2 | 2 | 20 | 2 | 26 | 1 | 26 |
| `PAYMENTS_URL` `e9d6a19a` | Miss | 7 | 20 | 15 | 30 | 19 | 30 |
| Stock paraphrase `1780273b` | 5 | 7 | 13 | 2 | 27 | 7 | 27 |
| Missing purchase `87dacbe5` | Miss | 13 | 20 | 22 | 30 | 13 | 30 |

RRF placed six selected targets in the first five. MiniLM placed five
there and moved the payment route and inventory lookup to first place.
The stock paraphrase fell from second to seventh. These are manually
selected development examples, with one target per query. They provide
no estimate of benchmark recall or general retrieval quality.

### CPU measurements

One WSL process used four OpenMP and MKL threads, local weights and the
existing Qdrant collection. Dense initialization including ingestion took
599.5 ms and BM25 construction took 631.1 ms. Loading E5 took 7,734.9 ms.
The first MiniLM load took 137.7 ms after E5 had initialized the runtime.
The cold Orders retrieval took 105.8 ms, followed by 1,260.3 ms for scoring
and selecting the reranked results. Model initialization was timed separately.

Median wall times across 27 warm calls, three repeats of each query, were
49.759 ms for dense, 0.448 ms for BM25 and 0.143 ms for fusion alone.
The combined retrieval took 50.762 ms. Reranking added a median of
1,102.449 ms. The median end-to-end retrieval and reranking time was
1,162.640 ms. These timings exclude CLI startup and JSON serialization.
Peak resident memory reached 660.7 MiB after E5 initialization, 900.9 MiB
after loading MiniLM and 1,109.1 MiB after the full run. The measurements
exclude the Qdrant server. The model cache recorded one load and 36 hits.

### Stage 4 corrective verification

The corrected WSL suite passed **210 tests** with E5, MiniLM and Qdrant
integration enabled and database writes blocked. The 17 added cases cover
concurrent initialization, retry, stale identity, candidate provenance,
configuration changes, extreme fusion constants, invalid scores, pair
boundaries, the default 30-to-five cutoff and tracing restoration.
Two simultaneous live async searches returned identical results with
one MiniLM cache miss and one hit. All 80 packages and 13 direct pins
passed compatibility checks.

The public `compare(query)` operation now retrieves and selects in one
validated call. It returns the query and corpus identity with diagnostics.
The retriever freezes configuration fields and checks limits again at
execution. MiniLM initialization uses a lock per resolved directory.
RRF uses exact fractions for ordering and retains floating-point scores
for JSON. Unrepresentable component scores raise `ValueError`.

Before and after the corrections, all 18 dense and BM25 lists matched
the Stage 3 digest above. All nine full RRF unions and MiniLM scoring
pools also matched in order. The SHA-256 digests of the ordered UUID lists
were `381e1967897a66011f34188c2a00aa0ad828373b7b27a83dc01c23862d6fcf99`
for RRF and `aa344f7f6cb775b96bac324ca2ba798a1092b5f9f86b8f35e8dbfeb118d07ada`
for MiniLM. The ranks and candidate counts in the table above reproduced.

Across 18 warm calls per run, median fusion time rose from 0.143 to
0.261 ms. Median MiniLM scoring time was 1,071.3 ms before and 1,218.9 ms
after. Combined retrieval and reranking took 1,122.5 and 1,274.2 ms.
Peak process memory was 1,106.1 and 1,100.3 MiB respectively. Other
verification jobs shared the CPU during the second run, so the total
latency difference includes contention. The original 125-point Qdrant
fingerprint matched throughout verification.

## Pending work
- Independent review of Stage 6 retrieval judgments and results.
- Investigation loop, three hypotheses with evidence-backed tests, structured citations, five-fault diagnosis.
- Broaden and verify detection evaluation across the intended fault suite.
- All subsequent roadmap milestones: verified patches, sandbox, critic, bounded retry, PRs, benchmark and ablations, fine-tuning/serving, dashboard, documentation, safety and launch.
- Foundation and detection implementation completeness: confirm from repository; do not infer all tasks are done just because Phase 3 has started.

## RAG Stage 5

On 25 December 2026, the WSL RAG suite passed **230 tests** in 24.95 seconds
with `SHIRA_RAG_INTEGRATION=1`, offline model loading and four CPU threads.
This includes the 210 existing tests and 20 new cases in
`rag/tests/test_generations.py`. The verification wrapper restricted live
Qdrant writes to isolated generation collections. The dependency check
(`pip --python rag/.venv/bin/python check`) reported no broken requirements. All 13 direct
pins matched the installed versions across 80 packages.

`rag/generations.py` adds versioned manifests, a single writer, verified
vector reuse, atomic publication, pinning, rollback and explicit cleanup.
`rag/index.py` adds isolated collections and inventory verification.
`rag/embeddings.py` shares the passage prefix with the input hash.
`rag/bm25.py` derives the sparse index from the same payloads.
`rag/hybrid.py` validates generation identity. `rag/__main__.py` adds
generation commands and routes searches through the active pin.

Live CPU E5 and Qdrant results on synthetic runbooks and a temporary adoption
copy of the approved collection follow. Moved chunks count as metadata-only.

| Operation | Unchanged | Added | Modified | Metadata only | Deleted | Reused | Embedded | Published |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Legacy adoption | 125 | 0 | 0 | 0 | 0 | 125 | 0 | Yes |
| Initial fixture | 0 | 3 | 0 | 0 | 0 | 0 | 3 | Yes |
| Repeat | 3 | 0 | 0 | 0 | 0 | 3 | 0 | No |
| Incremental | 0 | 1 | 1 | 1 | 1 | 1 | 2 | Yes |
| Full rebuild | 3 | 0 | 0 | 0 | 0 | 0 | 3 | Yes |

Incremental and full builds matched on payloads, vectors within absolute
tolerance 0.000001 and complete hybrid results with MiniLM. The live test
injected inference and upsert failures. The previous generation remained
readable, the abandoned staging collection was explicitly cleaned and rollback
succeeded. Local tests also simulated partial writes, validation failure,
failed pointer replacement, corrupt vectors and lost pointers. A hybrid request
retained its original generation when publication occurred between branches.

The original `shira_dense_v1` still has 125 approved points. The full ID,
payload and vector SHA-256 before and after testing was
`1194f3b7358ecc2d35cc85c49569874f2e44e60d6e9d49d127def6455ce94351`.
No test collections remain. The production index still uses the legacy
collection. Adoption requires an explicit command. Published generations
require retained Git objects and local storage. See the
[Stage 5 guide](rag/README.md#stage-5-incremental-indexing).

### Stage 5 final review

The live WSL suite passed **235 tests** in 38.18 seconds. The five added
regressions cover a changed but normalized legacy vector, lost retained IDs,
symlinked files, verification expiry and generation changes during retrieval.
The pointer now carries a checksum. A verified pin starts the existing
30-second window, avoiding a second vector download on the first search.
Full checks after expiry verify the stored digest. Hybrid retrieval checks
the original generation throughout the request.

The final run checked the audited fingerprint before adoption without copying
production points. Only synthetic fixtures wrote to Qdrant. The original
125-point fingerprint matched and no fixture collections remained. All 13
direct pins matched and the dependency check passed for 80 installed packages.

## RAG Stage 6

The frozen v1 benchmark uses 60 questions, 20 development and 40 held-out.
Of these, 18 and 37 respectively are answerable. The five unanswerable
questions are reported separately. The 170 source-grounded, model-assisted
positive judgments await independent human review. All UUIDs and citations
matched the 125 approved chunks. The nine previous diagnostics stayed in
development. No ranking or score was used to derive the labels.

The benchmark ran against the original read-only collection with the
approved E5 and MiniLM revisions, BM25 k1=1.5 and b=0.75, RRF k=60, 20
candidates per branch and 30 fused candidates for reranking. Two complete
runs reproduced all ordered candidate lists and final results. No settings
or judgments changed after scoring. See the [methodology and commands](rag/README.md#stage-6-retrieval-evaluation).

### Macro averages on answerable questions

Candidate R measures recall over each method's actual pool. RRF uses the
entire union and MiniLM uses its first 30 entries. P, R and H denote
precision, recall and hit rate. All final rankings use five slots.

| Split | Method | Candidate R | P@1 | R@1 | H@1 | P@3 | R@3 | H@3 | P@5 | R@5 | H@5 | MRR@5 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| development | BM25 | 0.846 | 0.500 | 0.240 | 0.500 | 0.407 | 0.436 | 0.722 | 0.378 | 0.622 | 0.833 | 0.606 |
| development | dense | 0.920 | 0.611 | 0.224 | 0.611 | 0.463 | 0.481 | 0.778 | 0.400 | 0.665 | 1.000 | 0.742 |
| development | RRF | 0.980 | 0.722 | 0.341 | 0.722 | 0.537 | 0.589 | 0.944 | 0.411 | 0.672 | 0.944 | 0.833 |
| development | MiniLM | 0.980 | 0.833 | 0.354 | 0.833 | 0.537 | 0.560 | 0.889 | 0.444 | 0.696 | 0.944 | 0.872 |
| held-out | BM25 | 0.885 | 0.486 | 0.223 | 0.486 | 0.360 | 0.440 | 0.649 | 0.330 | 0.684 | 0.811 | 0.589 |
| held-out | dense | 0.942 | 0.649 | 0.343 | 0.649 | 0.459 | 0.621 | 0.838 | 0.324 | 0.701 | 0.865 | 0.745 |
| held-out | RRF | 0.962 | 0.649 | 0.312 | 0.649 | 0.514 | 0.677 | 0.838 | 0.389 | 0.816 | 0.919 | 0.753 |
| held-out | MiniLM | 0.962 | 0.703 | 0.326 | 0.703 | 0.505 | 0.637 | 0.811 | 0.378 | 0.747 | 0.865 | 0.761 |

### Recall@5 by category

| Split | Category | n | BM25 | Dense | RRF | MiniLM |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| development | lexical | 4 | 0.639 | 0.608 | 0.714 | 0.664 |
| development | semantic | 3 | 0.194 | 0.361 | 0.444 | 0.306 |
| development | api | 3 | 1.000 | 0.833 | 0.833 | 1.000 |
| development | config | 3 | 0.833 | 0.722 | 0.722 | 0.722 |
| development | history | 3 | 0.833 | 0.833 | 0.833 | 1.000 |
| development | multi | 2 | 0.029 | 0.647 | 0.368 | 0.397 |
| held-out | lexical | 6 | 1.000 | 0.944 | 1.000 | 1.000 |
| held-out | semantic | 7 | 0.571 | 0.643 | 0.857 | 0.643 |
| held-out | api | 7 | 0.752 | 0.673 | 0.902 | 0.859 |
| held-out | config | 7 | 0.929 | 0.929 | 0.952 | 0.976 |
| held-out | history | 7 | 0.357 | 0.476 | 0.548 | 0.357 |
| held-out | multi | 3 | 0.347 | 0.403 | 0.458 | 0.597 |

### Observations

RRF achieved the highest observed held-out recall@5 of 81.6% and hit
rate@5 of 91.9%. MiniLM reduced recall@5 to 74.7% and raised median
latency from 51.48 ms to 1,269.87 ms. MiniLM
increased first-place hits from 24 to 26 of 37, while top-five hits fell
from 34 to 32. Its input pool retained the same mean recall as the full
union. For these judgments, the five-result selection accounted for the
loss. The 30-candidate cutoff removed no positives from the fused pools.
BM25 matched or exceeded dense recall@5 on the lexical and API subsets.
The history questions expose difficulty distinguishing historical hunks
from near-identical current content. MiniLM led recall@5 for configuration
and multi-evidence questions.

RRF without reranking is the recommended candidate default for future
Investigation Agent integration, subject to downstream incident-level
evaluation. MiniLM remains available as an optional component. Production
defaults remain unchanged.

On `semantic-04`, BM25 found both payment simulation chunks in its top
five. Dense placed them eighth and ninth. Fusion raised them to third
and fourth. On `multi-05`, MiniLM moved two more Alloy excerpts into
the first five, increasing recall from 3/8 to 5/8. On `history-10`, RRF
placed the original Alloy source fifth. MiniLM dropped it from the top five.
On `semantic-08`, neither the order model nor creation handler made any
method's top five, despite both appearing in the fused pool. On
`history-06`, BM25 missed all four Compose hunks in its candidates.
Dense recovered three, but none reached the fused top five.

Three held-out multi-evidence questions have six to eight positives each.
Their mean recall@5 ceiling is 76.4%. The benchmark counts chunks, so a
current source and its historical addition can both earn credit. These
numbers describe retrieval against the present judgments. They cannot
establish incident diagnosis accuracy or generalization to other repositories.

All methods returned evidence for all five unanswerable questions. BM25
returned 24 of 25 possible results and each other method returned 25.
These retrievers have no verified abstention mechanism.

### CPU timing

The isolated run used WSL2 on an Intel i5-12450H, 12 logical CPUs,
four OpenMP and MKL threads, Python 3.12.16, PyTorch 2.11.0+cpu,
Sentence Transformers 6.3.0, Transformers 5.27.1 and Qdrant 1.18.0.
The project HEAD was `89ec8b0` with local Stage 6 changes. Fresh-process
setup took 49.7 ms for tokenizers, 1179.8 ms for dense setup, 97.6 ms for the
full legacy audit, 862.4 ms for BM25 including ingestion and
20.7 ms for BM25 on preloaded payloads. E5 loaded in 9095.1 ms and
MiniLM in 207.9 ms after E5 initialization. The first pass overlapped
the ANN experiment. The table uses the separate repeat without competing
experiments. Two development warm-ups preceded three passes over 60
questions. Branch, embedding, fusion and reranking times are nested
within the MiniLM call. The end-to-end timings include integrity checks.

| Operation | n | Mean ms | P50 ms | P95 ms |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 180 | 0.727 | 0.720 | 1.038 |
| dense | 180 | 53.072 | 52.562 | 64.498 |
| RRF | 180 | 52.026 | 51.477 | 62.411 |
| embedding | 180 | 33.782 | 33.620 | 42.088 |
| dense_branch | 180 | 50.296 | 49.762 | 59.454 |
| sparse_branch | 180 | 0.500 | 0.503 | 0.609 |
| fusion | 180 | 0.277 | 0.271 | 0.358 |
| reranking | 180 | 1196.176 | 1215.005 | 1411.707 |
| MiniLM | 180 | 1247.825 | 1269.874 | 1463.237 |

An isolated fresh generation measured the cost of pinning and integrity
checks. The inventory row measures a separate full verification on the pin.
This cost is outside the steady-state timings above.

| Operation | n | Mean ms | P50 ms | P95 ms |
| --- | ---: | ---: | ---: | ---: |
| pin | 10 | 728.269 | 730.344 | 760.059 |
| inventory | 10 | 50.967 | 50.387 | 54.080 |
| sparse_pin | 10 | 695.872 | 685.045 | 752.717 |

### Synthetic HNSW verification

A disposable Qdrant 1.18.0 instance indexed all 20,000 unit vectors in
15.13 seconds from collection creation to green status, including uploads.
The 60,000 KiB vector set exceeded the 10,000 KiB full-scan threshold.
An earlier run with indexing during upload left 2,336 points unindexed.
The final run deferred indexing until upload completed. It retained m=16,
ef_construct=100, search ef=100 and cosine. Segment telemetry at detail
level 4 recorded 100 unfiltered HNSW searches, 100 exact searches and
zero plain scans after warm-up.

| Operation | n | Mean ms | P50 ms | P95 ms |
| --- | ---: | ---: | ---: | ---: |
| exact | 100 | 5.737 | 5.605 | 7.069 |
| ann | 100 | 3.693 | 3.518 | 4.648 |

Overlap with exact neighbors was 0.380 at one, 0.316 at five, 0.312 at
ten and 0.327 at twenty. The earlier concurrent run with indexing during
upload had recall@20 of 0.3005. Exact rankings reproduced across both
runs. Graph construction can vary even with a fixed vector seed.
The final ANN run was faster than exact search and lost many neighbors
on independent random vectors. The results describe this synthetic
workload only. No production collection or storage volume was used.

### Final review of v1

The development query `lexical-02` omitted the `PAYMENTS_URL` definition
in Gateway diff `36b61da6-02fe-5c86-9a05-aad2d2c20676` at `b81bcad`.
The definition is unchanged context in old lines 3–8 and new lines 3–22.
V1 includes comparable historical evidence elsewhere. The omission affects
the completeness of development judgments. A corrected set requires a
new version and a fresh evaluation. V1 and its reported results remain
frozen. The held-out split is unaffected.

The independently recomputed per-query metrics, macro and category tables,
timings and ANN recall matched the saved results. A direct cosine search
over regenerated synthetic vectors reproduced all 100 exact top-20 lists.
The evaluator now rejects short reranker output. New pin reports identify
the disposable generation's vector digest instead of the legacy reference
fingerprint. These checks leave the original measurements intact.

### Verification

The complete WSL suite passed **253 tests** in 23.08 seconds, including
the 235 existing tests and 18 new evaluation cases. Live E5, MiniLM and
Qdrant checks ran with writes restricted to disposable test collections.
All 13 direct pins matched and the dependency check passed for all 80
packages. The original collection retained all 125 approved points and
the full ID, payload and vector fingerprint
`1194f3b7358ecc2d35cc85c49569874f2e44e60d6e9d49d127def6455ce94351`.
No experiment containers, volumes or fixture collections remained.
The reports are in ignored `data/rag-evaluation/`. Production continues
to use the legacy collection.

## Investigation Agent Stage 1

The starting checkpoint was `df739e0a5239d8f4c895e7267bf6d6815b844013`
with 92 reachable commits and synchronized main branches. The new
`agent/` package implements a provider-neutral async session, ChatGroq,
Pydantic validation, native tool requests, local accounting, bounded
retries, deterministic mock and replay, and OpenTelemetry instrumentation.
The [agent guide](agent/README.md) describes the API and verification commands.

The isolated Python 3.12.16 environment passed the dependency check with
all ten direct pins matched across 47 installed packages. The existing
RAG environment passed with 13 pins and 80 packages. The WSL offline agent
suite passed **98 tests** with socket and DNS access blocked. The 20 added
cases cover component reservations, overages, cancellation during backoff,
HTTP error usage and wrong text responses. A previous sandbox run stalled
and was interrupted. The real LangChain and Groq SDK request path was
exercised with synthetic HTTP responses.

The owner executed `agent/.venv/bin/python -m agent.smoke --live` on
`openai/gpt-oss-120b`. Text and strict JSON finished with `stop`, and
the validated tool request finished with `tool_calls`. The three successful
requests used 382 prompt and 188 completion tokens, 570 total. The 133
reasoning tokens were included in completion usage. Reported latency
totaled 1,558.5 ms, averaging 519.5 ms. Codex made zero live requests.
The [agent guide](agent/README.md) records individual probes and headers.
Billing status and account-wide limits remain unverified.

The final review corrected undercharging when either input or output
usage was missing and preserved valid usage from HTTP failures. The new
text assertion checks the requested word. The original live text probe
verified a nonempty completion. The correction changes only the local
assertion, leaving the successful wire format and structured and tool
validation intact. The 32,000-token ceiling remains configurable. The
three-to-five-call illustration of 9,216–15,360 tokens is an estimate.

Tempo returned 404 for the fixed trace ID and 200 for a recent trace.
The prior client accessed `batch_count` on the error response. The
server's bare service parameter also returned mixed services, and
shortened Tempo IDs failed the 32-character lookup validator. The
server now uses `tags=service.name=payments` for payment searches and
restores leading zeroes. The client selects a current trace and checks
success before reading batch counts. Tempo readiness reached 200 after
startup. The live smoke found ten traces and retrieved one batch.
The configured retention is 24 hours. The exact reason for the old
trace's absence is unknown.

All **253 RAG tests** passed with live local integration and production
writes blocked. Five MCP server suites and the Code integration passed
**146 tests** and 41 subtests. The other four client scripts passed.
Health MCP returned 200 for all four services in a separate check.
Nine evaluation unit modules passed **35 tests** and 16 subtests. The
original collection retained 125 approved points with fingerprint
`1194f3b7358ecc2d35cc85c49569874f2e44e60d6e9d49d127def6455ce94351`.
The two untracked planning files retained their starting hashes.

The agent workflow, tool execution, hypothesis testing and checkpointing
remain pending.

## V1 baseline B1 — 2026-12-25

The starting checkout was `f3565a1bc1f018c09fc31e8dad377a9741185925`
with 113 reachable commits, synchronized local tracking refs and an empty
index. The approved sequence is B1 security, B2 isolated capture,
B3 one-call diagnosis, B4 scoring, B5 pilot, B6 causal scenarios, then
iterative comparison, hardening, controlled remediation and release.

Added `agent/baseline/` for strict incident and evidence records, source
authorization, cloud projection and diagnosis validation. Added synthetic
tests in `agent/tests/test_baseline.py`. The boundary denies direct Code
and Git access, raw operational content and unreviewed RAG disclosures.
It separates observable symptoms, supported causes, uncertainty and
operational failures. See the [agent guide](agent/README.md) for the
approved operations, limits and integration obligations.

The focused offline suite passed **121 tests**. The initial sandbox
regression run stalled on the first mocked Groq adapter test after 65
LLM tests. The complete WSL run passed **219 tests** including all 98
existing cases, with the socket and DNS blocks and in-memory HTTP transport
intact. All ten direct dependency pins matched and pip check passed.
No live inference, service changes, Qdrant access or dependency changes
were needed. The planning files retained their starting hashes.

The final B1 review restricted HTTP status and route success claims to
service responses, rejected healthy verdicts with a full-window zero
request rate, and made uninitialized RAG reviews fail closed. The expanded
offline suite passed **124 B1 tests** and **98 existing agent tests**.

B2 requires isolated services and telemetry, separate evaluator truth
storage, trusted local identifiers, bounded windows and recovery checks.
The application boundary does not isolate processes or constrain direct
use of generic providers. No production RAG summaries are approved for
cloud disclosure. The collector, provider execution and benchmark runner
remain future work.

## V1 baseline B2 — 2026-12-25

Started at `2af0f017e3b14b95a8a5cd610b5591342e2f9b37` with 122
reachable commits. Added the [capture package](evaluation/capture/README.md)
with a standalone Compose definition, bounded direct sources, evaluator
custody, recovery, quarantine and ownership-checked teardown. The tests
use doubles for the lab and an unprivileged Landlock child for filesystem
access denial. The Compose 5.4 model was rendered offline using a
nonexistent socket and synthetic image IDs.

The offline suite passed **45 B2 tests**. The ordinary agent suite stalled
in the sandbox's mocked transport. A test-only event loop wake-up every
20 ms allowed all **222 agent tests** to pass with DNS and socket blocking
intact. No application code or existing tests were changed for that run.

WSL exposed Docker Desktop's default socket and no separate lab context or
rootless engine. The namespace probe was denied. No engine was started or
queried for live capture. The separate engine, isolated reader, actual
telemetry completeness, recovery, repeatability and resource overhead
remain unverified. B2 is pending live acceptance. No pilot cases were frozen.

The independent review confirmed that the unprivileged WSL host supports
systemd, Bubblewrap namespaces and /dev/fuse. The mapping helpers lack
file capabilities and setuid bits. No lab engine was provisioned. B2 now
rejects ambiguous counter labels, fractional counts and malformed trace
timing or statuses. Cleanup respects recorded resource membership and
publication refuses to replace an existing export. **50 B2 tests** and
**222 agent tests** passed offline. The sandbox denied writes to a local
socket pair, delaying asyncio thread notifications until the next timer.
The agent rerun used the same test-only wake-up described above.

### B2 live acceptance — 2026-12-26

The owner enabled the UID and GID mapping capabilities. The private
Docker 29.10.2 lab ran as a transient rootless user service on WSL
with a distinct socket, daemon ID and data root. The default Docker
Desktop context stayed unchanged. The lab retained four images and
its build cache. The service stopped with zero containers, incident
networks or volumes remaining.

The final run passed **4 live tests** in 330.98 seconds. Five alternating
healthy and symptomatic captures each recorded ten GET /orders requests,
two service health observations, a route counter delta of ten per service,
ten matching access records per service and ten correlated server-span pairs.
The injected delay produced a 525.39 ms client median. Each case passed
six recovery probes. Three deliberate failure cases stayed quarantined
after recovery and cleanup. These covered failure after activation, empty
and unavailable Tempo data, and simulated interruption with journal recovery.

Four earlier attempts stayed quarantined while timing checks were corrected.
HTTPX can finish at response headers before the ASGI body finishes. The
parser now checks linked dispatch events, matching statuses and the bounded
response sequence. Host monotonic timing bounds client duration while UTC
bounds evidence. Across all runs, 14 complete exports passed digest and
isolation checks. Seven quarantined cases produced no exports.

The ordinary WSL offline run passed **53 B2 tests** and **222 agent tests**
with network blocking and no event-loop workaround. Dependency checks passed.
These direct observations establish capture fidelity for the tested cases.
MCP evidence parity remains a prerequisite for B5.

## V1 baseline B3 and B4 — 2026-12-26

Started at `f49f09e76240e906d2fd005e31387e8ced9ac6c0` with 133 reachable
commits. B3 connects the B1 contracts, B2 handoff and existing LLM
session. The trusted broker scopes dispatch, normalizes observations
and enforces one attempt. The isolated worker checks the request and
validates the diagnosis. The direct capture and MCP-shaped paths retain
distinct provenance. See the [agent guide](agent/README.md).

**B3 PASS.** The real Bubblewrap worker passed user, PID, network and
mount namespace checks. The first demo exposed runtime locale and working
directory variables and a decoded-JSON validation error. The worker now
allows only the required environment keys and validates the decoded object.
The metric fixture was corrected to fit the incident rather than relaxing
the five-minute lookback rule. A mock HTTP transport verified the exact
structured payload, one send and no retry. **39 B3 tests** and **275 existing
offline tests** passed before B4 began. The ten-file B3 gate digest was
`634cc1a1a24648451d22fd2b11d6e0af6ed6cb465c8b0e17d34df08073cc8e05`.
It hashes sorted relative paths, a NUL separator and each file's binary
SHA-256 digest in sequence.

**B4 PASS.** The [offline evaluator](evaluation/baseline/README.md) keeps
judgments private until execution ends. The review corrected missing
manifest classification and unknown usage accounting. Tests cover ordered
scoring, truth swaps, unsupported assertions, incomplete measurements and
atomic publication. The 12-case engineering fixture retained three
exclusions and four failures among nine attempts. Five investigations
completed. The scripted symptom tally was 3/8 and causal accuracy was
unavailable. These are arithmetic checks with mock replies.

The full WSL suite passed **334 tests**, including **20 B4 tests**.
The B3 snapshot remained identical. The lab stayed stopped. Before B5,
verify evidence parity with isolated MCP sources and explicitly authorize
the live structured request. No pilot or live investigation was run.

## V1 baseline B5 — isolated parity gate

Starting point `def7a4761bfcf693924777c4767223cb85cd6e49`, 151 commits.
**Gate 1 PASS** for Gateway GET /orders. The private rootless lab ran
Prometheus 3.5.0, Loki 3.7.0 and the existing B2 stack. Three diagnostic
attempts were quarantined while resolving Health MCP's JSON text response
and Tempo's search delay and missing external root marker. All six runs
recovered and cleaned up. The engine stopped with no incident containers,
networks or volumes. The three accepted cases matched the direct workload
on health, ten requests, ten access records, ten linked server pairs and
mean duration. The independent 5xx rate remained empty in every case.

The offline suite passed 348 tests including 14 new parity checks. The
existing Metrics, Logs and Traces suites passed 72 tests. The pinned HTTP
500 case passed B3's isolated worker with a mock reply. An in-memory
HTTP transport verified a single 8,693-byte Groq request. The 8,732
provider-neutral input estimate includes the schema and framing.

### B5 compatibility measurement 1 — Gate 2 FAIL

The owner ran the single authorized Groq smoke request with
`openai/gpt-oss-120b`. It returned a structured response that failed
evidence validation with `unsupported_observation`. Diagnosis was null.
The pilot was blocked at this point. The request fingerprint was
`77fceeaa09936917ce227022bb820bb414dac90eedbe352e5fdd7dc1a2a22b3f`.

| Measurement | Owner-reported result |
| --- | ---: |
| Provider attempts / wire sends | 1 / 1 |
| Wire bytes | 8,693 |
| Estimated input / completion limit | 8,732 / 1,024 |
| Reported prompt / completion / total tokens | 2,265 / 942 / 3,207 |
| Reasoning tokens included in completion | 785 |
| End-to-end / provider latency | 2,302.9600709996885 / 2,035.275026000818 ms |
| Timeout | No |

The one-use marker remains in place. The rejected response was not
retained. Offline review reproduced the original fingerprint and found
eleven individually sufficient HTTP 500 records. Mixing a supporting
record with a health or metric citation reproduced the same rejection
on synthetic inputs. The original rejected fields remain unknown.
The [offline review](evaluation/baseline/README.md) records a proposed
prompt clarification. No additional live call or pilot scoring occurred.

### B5 corrective pass — fresh smoke prepared

The owner approved the `baseline-v2` prompt and bounded rejection
diagnostics. The omission of the individual citation rule is a plausible
contributor to the first rejection. The exact original claim is unknown.
The validator and scoring rules remain unchanged. See the
[offline review](evaluation/baseline/README.md) for the new prompt digest.

The fresh isolated HTTP 500 case matched ten access records and ten
Gateway–Orders trace pairs. All 15 sealed records and the cloud projection
passed verification. The new request fingerprint is
`c64c003181d3059d97148cd34abfedde0050b293ed5c369dc804298d9c2082f7`.
The input estimate is 8,812. The in-memory HTTP transport observed one
8,773-byte request. The lab recovered and stopped with no incident
containers, networks or volumes. The credential was unavailable to the
session. At preparation time the fresh marker was unused. Gate 2 remained FAIL pending the
authorized owner-run smoke. No pilot was started.

### B5 compatibility measurement 2 — Gate 2 FAIL

The owner ran the separately authorized `baseline-v2` smoke with
`openai/gpt-oss-120b`. The request fingerprint was
`c64c003181d3059d97148cd34abfedde0050b293ed5c369dc804298d9c2082f7`.
The result remains `failure=provider` with null rejection, diagnostic
and diagnosis. The cause, HTTP status and provider code are unknown.

| Measurement | Owner-reported result |
| --- | ---: |
| Provider attempts / wire sends | 1 / 1 |
| Wire bytes | 8,773 |
| Estimated input / completion limit | 8,812 / 1,024 |
| Reported prompt / completion / total / reasoning tokens | null / null / null / null |
| End-to-end / provider latency | 2,334.19 / 2,119.37 ms |
| Timeout | No |

Offline review reproduced both request fingerprints and verified both
consumed markers. The capture journals and sidecar metadata contain no
provider failure details. The earlier smoke runner discarded the normalized
error category. Future reports carry bounded provider diagnostics as
described in the [baseline README](evaluation/baseline/README.md).
The second measurement remains unchanged. No live request or pilot
execution occurred during this review.

### B5 compatibility measurement 3 — Gate 2 FAIL

The owner reported HTTP 400, `invalid_request`, non-retryable in the
`http_error` stage for the third `baseline-v2` smoke. The consumed case
had request fingerprint
`10db988224e7abe7b01833001f92b6e82d378a2c13c788888b4756d0bd3ebbfc`.
No provider code, live usage or latency figures were supplied for this
measurement. The offline reconstruction yielded 8,861 wire bytes and
an 8,900-token input estimate. These are preparation measurements.

All three fingerprints reproduced with the same strict Diagnosis schema
and inference parameters. The first used the earlier prompt. The second
and third used `baseline-v2`. The third error body is unavailable.
The adapter now distinguishes an explicit HTTP 400
`json_validate_failed` code from an unclassified bad request. This is
prospective diagnostic coverage. The three original outcomes stand.
The WSL offline suite passed 400 tests. No new Groq request was made
during the review.

### B5 compatibility measurement 4 — Gate 2 FAIL

The owner reported HTTP 400 with `json_validate_failed`, classified as
`structured_output_failed`, and provider latency of 2,316.67 ms.
The original request fingerprint was
`9efae5fa28b03e625efbd3ec99462d9470f77ca433db9ffe73fd1182267bcabe`.
The completion allowance was 1,024. The original marker remains consumed.
The error code alone cannot establish a token cutoff.

### B5 controlled completion experiment — prepared offline

The owner approved `smoke4-4096-v1` for the exact Smoke 4 handoff.
Its experiment SHA-256 is
`63c36bde57da7076a0d7f38d4eeb9f11feead46d7bf3f723cdb129bc9f9aecd4`.
The 8,953-token estimate plus 4,096 requires 13,049 tokens. The previous
13,024 ceiling rejected that reservation before any attempt. The owner
approved the extra 25 tokens for this experiment alone.

The two 8,914-byte HTTP bodies differed only in `max_completion_tokens`.
The original body SHA-256 was
`af65217ce16ebb3b2cc088b53e97df8aaa17093d1d5ea90fd1b7b172e671606d`.
The experimental body SHA-256 is
`647e224f34db0b77efbd8708b44ebea00641b8ac4fa83d9df71ba26e43bf9360`.
The transport checks this digest before sending. The isolated mock
diagnosis passed, and 408 offline tests passed. All four original
markers remain consumed. The experiment marker is unused. No live
attempt occurred in this session.

### B5 Gate 2 PASS — owner-executed controlled experiment

The owner reported one attempt and one wire send for `smoke4-4096-v1`
using `baseline-v2`, `openai/gpt-oss-120b` and the 4,096-token allowance.
The request, wire and experiment hashes matched the preceding record.
The experiment marker is now consumed. Offline validation of the four
citations against the frozen handoff passed. All four earlier failures
and their original 1,024-token settings remain recorded above.

| Measurement | Owner-reported result |
| --- | ---: |
| Input / completion / total tokens | 2,304 / 879 / 3,183 |
| Reasoning included in completion | 763 |
| End-to-end latency | 2,210.5514760005462 ms |
| Provider latency | 2,013.1070499992347 ms |
| Failure / rejection / diagnostic | null / null / null |
| Timed out / passed | false / true |

The validated diagnosis was Gateway HTTP 500, cause inconclusive,
root cause null, missing corroboration and unverified cause.
The four observation references were `ev_e50378ebd1937d6f`,
`ev_6fadfaad527d0162`, `ev_d713e13ad56c8fe8` and `ev_b331c016209dd8f1`.
The successful response used fewer than 1,024 completion tokens.
The budget hypothesis remains inconclusive.

### B5 pilot freeze — before live authorization

The private evaluator froze 12 fresh isolated MCP captures under
`baseline-pilot-v1` and `shira-baseline-v1` scoring. All 12 passed
parity, recovery, cleanup and disclosure checks. One interrupted
preparation before activation was quarantined after ownership-checked
cleanup. No smoke cases entered the pilot. The lab stopped with no
remaining incident resources.

The nine complete cases comprise three healthy, three HTTP 500 and
three latency workloads. Three additional cases have deliberately
limited evidence and expect inconclusive results. The holdout is by
incident, with shared workload families. No causal labels were assigned.

The frozen manifest SHA-256 is
`fa7763b94e3a8a66d8bdda3642174cbcac8045729f7f43eaeea6bcd370094052`.
The configuration SHA-256 is
`c02e15966dbd9db4358000b77947fe6e46898a677d852968a75b5dbd40fa1520`.
The pilot reserves 140,998 tokens across at most 12 attempts with
65 seconds between cases. The full offline suite passed 419 tests.
At freeze time the pilot marker and receipt directories were empty.
See the [pilot procedure](evaluation/baseline/README.md).

### B5 closed — measured one-call baseline

The owner completed the authorized `baseline-pilot-v1` run with
`shira-baseline-v1` scoring. The read-only review verified all 12
markers and receipts, the frozen order, the evidence and judgment
digests, and the disclosed requests. It revalidated all 26 citations
in the four accepted diagnoses and independently reproduced the scores.

| Measure | Result |
| --- | ---: |
| Planned / attempted / eligible | 12 / 12 / 12 |
| Completed / operational failures / timeouts | 4 / 8 / 0 |
| Completion rate / failure rate | 33.33% / 66.67% |
| Symptom accuracy / health classification | 4/9 / 4/9 |
| Correct abstention / unsupported cause | 4/9 / 0/12 |
| Citation validity / evidence support | 5/5 / 4/5 |
| Genuine causal accuracy | Unavailable, zero independently labeled cases |
| Provider attempts / wire sends | 12 / 12 |
| Estimated input tokens | 91,846 |
| Reported input / completion / total tokens | 23,608 / 11,600 / 35,208 |
| Reasoning tokens included in completion | 10,215 |
| End-to-end mean / median | 2,002.19 / 1,859.86 ms |
| Provider mean / median | 1,822.49 / 1,671.61 ms |

Correct outcomes by family were HTTP 500 **3/3**, latency **1/3**,
healthy **0/3** and limited evidence **0/3**. All four accepted diagnoses
were correct. Overall symptom accuracy was 4/9. All four abstention
credits came from correct symptoms with unresolved causes. None of the
three limited-evidence cases produced a valid inconclusive diagnosis.

Six generic validation failures have unknown exact causes. The
`invalid_diagnosis` case reached evidence validation with health and
metrics only. The retained category cannot identify the exact rule.
The `unsupported_observation` case cited a real 516.76 ms average for
the route. The frozen rule required a span over 300 ms, and the limited
view withheld spans. That case entered both citation denominators with
a valid reference and unsupported claim. The other seven failures had
no assessable claim under the scoring rules.

| Frozen identity | SHA-256 |
| --- | --- |
| Manifest | `fa7763b94e3a8a66d8bdda3642174cbcac8045729f7f43eaeea6bcd370094052` |
| Configuration | `c02e15966dbd9db4358000b77947fe6e46898a677d852968a75b5dbd40fa1520` |
| Prompt | `d1f049f3cffc2f35d4c085a4ab2d7c88eb19c5f4f3fcf71700be0ffc85184e73` |
| Diagnosis schema | `1d926f16e59b5732423bdd11c7500855db3facca4d2b4f05fda8956100877301` |
| Evaluated implementation | `fca6daeb48d0c4a885cb9a7e4e2e537772ac08cd6541fe7d1d0a0c8e290ee7c4` |
| Retained report | `a5316f0b522255c7767c043ac1be71519af5e7a14f727673db89565f2bf2217d` |

The implementation digest covers the evaluator's selected source files,
including local edits at the starting revision. The owner retains the
original private artifacts outside Git. The [evaluation guide](evaluation/baseline/README.md)
describes the custody and reproducibility limits. The held-out incidents
came from familiar workload families. The pilot provides no estimate of
generalization to unfamiliar faults. The owner accepted B5 as a measured
baseline.

## B6 genuine causal vertical-slice acceptance — 2026-12-27

Two isolated engineering cases passed. Both produced HTTP 500 through Orders
and Gateway. The PostgreSQL stop produced a classified checkout failure.
The private Orders serialization regression produced an application exception
after a successful checkout and read. The deterministic validator accepted
the respective causes and rejected database attribution for the serialization
case. The structured log and span are separate telemetry records emitted by
the same operation. Neither run contacted an LLM.

| Live check | Elapsed including shutdown | Sampled private-service peak | MCP lookup |
| --- | ---: | ---: | --- |
| Healthy reference | 73.59 s | 115.1 MiB | 502.22 and 524.44 ms |
| PostgreSQL unavailability | 93.37 s | 113.5 MiB | 490.91 ms reference, 491.52 ms fault |
| Orders serialization | 55.23 s | 120.5 MiB | 215.02 ms reference, 203.61 ms fault |

The memory samples cover the private service cgroup. They do not measure
total system memory. The serialization variant became ready on its third
probe, 2.951 seconds after container startup, with 40.86 seconds left in
the activation lease. Two initial probes encountered connection refusal
while the process was running without a listening socket.

Five earlier runs remain quarantined. Omitted internal span attributes
first broke reference parsing. A narrow log interval then returned no
Gateway access line. The next search found the request with incomplete
root metadata, and the following search returned no candidates. The host
now authorizes one measured trace through a private, expiring receipt.
Tempo search reliability remains unresolved. The first serialization
activation stopped after one unavailable health probe. Its retained
records cannot establish the exact cause. Bounded readiness polling
and private process diagnostics were added before the successful run.

The PostgreSQL acceptance predates the serialization readiness correction.
Both used local B6 sources on the published B5 checkpoint. The final review
restricted direct service changes to the active intervention or reversal,
rejected contradictory HTTP metadata and cyclic links, required the
successful checkout before a serialization failure and enforced integer
status values. Offline replay of the original MCP responses and Orders
logs reproduced both cases' facts, provenance and diagnoses. No live case
was repeated during publication review.

The full offline agent, capture, baseline and causal suites passed **563
tests**. All ten direct agent pins matched and pip check passed. The five
quarantines, three successful cases, frozen B5 fingerprints and planning
files matched their retained hashes. Both fault runs verified recovery
and removal of all incident resources. The private lab stopped.

The [B6 runbook](evaluation/causal/README.md) records commands and
limitations. The two cases establish engineering feasibility. A causal
model benchmark and the other proposed fault families remain pending.

## B6 causal benchmark v3 — 2026-12-28

Eight fresh captures passed the isolated engineering gates. PostgreSQL
unavailability produced a checkout failure. The private Orders variant
raised a serialization exception after a successful read. Both propagated
HTTP 500. The two controls verified healthy workloads. The development and
held-out splits each contain four independent incidents, including a
limited view with the original symptom and causal records withheld.
Recovery and cleanup passed for each capture. The lab stopped.

Separate model-assisted reviews checked the original receipts and the
corrected implementation. Six findings were reproduced and closed.
The comparator now requires causal improvement. The isolated worker receives
only the allowlisted projection. The evaluator recomputes scores from
authoritative receipts, counts typed citation rejections and marks partial
runs provisional. Per-attempt token checks reject inconsistent totals.
Validation failures require a response-bearing attempt. All eight worker
projections and exact request fingerprints matched the reviewed inputs.

The full offline suite passed **668 tests**, including **105 benchmark
tests**. The guarded Groq runner passed mocked transport checks for both
splits. The draft reserves 30,360 tokens per split. These are local
reservations. The benchmark remains unfrozen, with no causal model results.
The owner must approve the draft and comparison policy, verify free-plan
eligibility and quota, and separately authorize each split. The future
LangGraph investigator has yet to be implemented.

The trusted evaluator controls the private artifacts and independent pins.
The reviewer identity is a procedural attestation. Four held-out cases
cover familiar mechanisms and support no claims of statistical significance
or unfamiliar-fault generalization. The [benchmark protocol](evaluation/causal/BENCHMARK.md)
records the review, freeze and execution boundaries.

## B6 development and LangGraph candidate — 2026-12-29

The owner approved and froze v3 and the causal-first policy after a fresh
model-assisted review. The owner ran the single-call development split once.
The authoritative verifier reproduced the scores and accounting from four
receipts. All four cases completed with correct symptoms and health
classification, two supported causes, one correct causal abstention and
eight resolved citations. There were zero unsupported causes, healthy false
positives, operational failures or recorded security violations. Four sends
used 6,189 tokens. Median usage was 1,554 tokens and median end-to-end
latency was 1,832.91840 ms.

The LangGraph candidate passed 37 offline graph tests and 32 guarded
execution tests. The full offline suite passed 737 tests. Mocked HTTP and a
synthetic clock exercised the live profile, including conditional
reconsideration, pacing, timeout, cancellation and receipt verification.
The original baseline report passed verification before and after testing.
The [candidate runbook](evaluation/causal/candidate/README.md) describes
the separate owner authorization, quota checks and independent pins.

The owner subsequently ran the LangGraph development split once. The
authoritative verifier matched the pinned report, authorization, journal
chain and four receipts. All four investigations ended after the first
response. Correctness matched the baseline on every case, with two
supported causes, one correct abstention and eight resolved citations.
There were no unsupported causes, healthy false positives, operational
failures or recorded security violations. Four sends used 6,049 tokens,
including 2,284 reasoning tokens within 2,632 completion tokens. Median
usage was 1,536 tokens. Median end-to-end latency was 1,663.12910 ms.

The paired runner passed 37 new synthetic tests and the full offline suite
passed 774 tests. Both historical reports passed verification before and
after testing. The controller binds both profiles before dispatch, verifies
the baseline first and requires a second, separately pinned authorization
for the candidate. At that checkpoint, held-out execution was pending. The four development cases
cover familiar mechanisms and both architectures reached the causal ceiling.
The unchanged gate retains the baseline if it also scores two of two on
held-out cases. The owner must approve both profiles and the pair before
either held-out run.

## B6 comparative evaluation closed — 2026-12-29

The owner completed both held-out runs with separate authorizations and
independent pins. The four cases tied, with zero net causal gain. Both
architectures reached the 2/2 causal ceiling. The unchanged policy retained
the single-call baseline as the V1 default. LangGraph remains an evaluated
alternative. The [B6 results](evaluation/causal/RESULTS.md) contain the
measurements, decision and limitations.

The original candidate development verifier rejected the later held-out
subdirectory. The separate read-only coexistence verifier checks the pinned
paired execution and exact development journal. All four reports passed
verification, and the comparison reproduced the owner's result. The
evaluated code, profiles and retained records stayed unchanged. The 23
focused tests and all 797 affected offline tests passed.

Eight incidents produced 16 architecture-case evaluations, 16 sends and
24,552 consumed tokens. All 16 recorded worker isolation checks passed.
No live reconsideration occurred. The earlier B5 validation failures
remain part of the historical record.

Next, integrate the selected investigator into the operational incident
workflow, then integrate approved retrieval and evidence boundaries.
Validate safety and reliability before implementing limited, human-approved
restart and recovery verification. Complete documentation, demonstration
and V1 release afterward. Direct Code and Git MCP access remains withheld.
Proposed pull requests require separate scope and safety checks.

## C1 operational review — 2026-12-29

The [manual workflow](agent/README.md#c1-manual-investigation) reused the
single-call prompt and validator. Review tightened the host-only Orders
query, request correlation, report binding, pipe deadlines and cancellation.
The local deployment started from a stopped state and returned to that
state. Three ordinary Gateway requests returned HTTP 200. The first
search was empty. The second found a trace and exposed a Gateway authority
mismatch. After the exact loopback alias correction, the third confirmed
the linked HTTP responses and stopped on missing read evidence.

The focused C1 suite passed 55 tests and the full affected offline suite
passed 852 tests with credentials removed and external networking blocked.
The 50 ms timeout regression passed. The frozen B5 and B6 records,
implementation fingerprints, owner pins and planning-file hashes matched.

All three mock-mode reports were structurally valid. No inference was
reached. No provider sends, fault activations or benchmark reruns occurred.
Publication requires a complete local investigation. The next decision is
whether to authorize narrow Orders operation instrumentation and repeat
bounded local acceptance. C2 retrieval and remediation remain deferred.

## C1 operational acceptance — 2026-12-30

The Orders Compose command now selects a dedicated operational entrypoint.
The original application file remains pinned by the historical image builder.
The list path uses one session connection, one ordered read and the original
serializer. An empty result skips serialization. The eight networkless
Orders tests exercised actual SQLAlchemy transaction events, OpenTelemetry
parentage, exception propagation and disclosure with disposable data.

One Gateway request returned HTTP 200. After 19 seconds, the 30-second
mock investigation found exactly one candidate. The host verified the
HTTP chain, peer, successful checkout and `read_ok`. The isolated worker
and validator accepted a healthy diagnosis with one citation, one mock
attempt and zero wire sends. The total was 1,792.62 ms. The deployment
returned to its stopped state. Metric counter pairs were unavailable.
The [runbook](agent/README.md#c1-manual-investigation) records the limits.

The approved RAG snapshot still points to the original Orders file and an
earlier Compose configuration. Before C2, review the new entrypoint and
Compose revision explicitly. Keep the previous corpus and its approvals
intact until a separately reviewed update. No live faults, model requests,
RAG changes or remediation occurred.

## C2 operational retrieval acceptance — 2026-12-30

The owner approved one adoption from the unchanged snapshot
`b9309538517c066fc47f463ba5e78e4de9874d9a`. A stopped-volume backup
restored to isolated storage and passed the legacy audit. Adoption reused
all 125 vectors with zero document embeddings. The owner independently
verified and retained the generation and manifest pins. Both collections
matched the original exact vector inventory before and after the search.
The approved source ranges and disclosure policy stayed unchanged.

The Python in-memory cosine search normalized stored vectors in place.
The isolated Qdrant server preserved its exact digest across repeated
searches, client reopening and a restart. The C2 adapter now verifies
the entire inventory after retrieval as well as at pin time.

Loki initially returned 503 during readiness checks. No workload ran
until the endpoints were ready. One Gateway request returned 200. After
19 seconds of ingestion, the host verified one trace, the HTTP chain,
access peer and timing, checkout and read. The metric pairs were empty.
The isolated investigator accepted one `reads_database` summary from five
results and returned a validated healthy diagnosis with one mock attempt,
zero external sends and no fallback. Collection took 1,436.26 ms, cold
retrieval 18,606.28 ms and investigation 246.84 ms. The report total was
20,292.46 ms. The deployment returned to its stopped state.

The retrieval timeout test now starts from a validated synthetic view.
The graph timeout test controls setup time and synchronizes cancellation
with provider entry. Both retain real asyncio timeouts and passed five
repeated checks. Disabling timeouts in a disposable process failed both
tests. Four legacy CLI cases needed separate fixture repositories once the
checkout had an active generation.

The full offline agent and evaluation suite passed 890 tests. The RAG
suite passed 261 tests with four opt-in live tests skipped. The focused
C2 counts were 38 agent and 12 retrieval tests. All dependency pins and
both dependency checks passed. The historical benchmarks, retained
artifacts and planning files matched. The [C2 runbook](agent/README.md#c2-opt-in-operational-retrieval)
records the local check, recovery procedure and limitations. No live
model requests, benchmark reruns or corpus expansion occurred.

## C3 operational safety — 2026-12-31

The operational host now checks projected citation support, provider
exchange consistency, accepted charges and contradictory operation spans.
Retrieval cleanup drains the terminated child's pipe. The new host-only
eligibility contract rejects all current restart proposals. Application
requirements pin observed direct versions. The base images and transitive
dependencies are still mutable.

The C1 and C2 mock checks each used one ordinary Gateway request and
one isolated attempt with zero external sends. Both returned an accepted
healthy diagnosis. C2 retrieved the approved summary with no fallback.
The two request windows each contained one count and sum sample. C3
distinguishes these insufficient samples from absent series. The exact
vector inventory matched before and after. All services returned to stopped.

Final review added checks for altered wire sizes, projected operation
order, operations after failure, target identity and UTC expiry. The
retrieval child now runs in a separate process group with bounded cleanup.
The full offline agent and evaluation suite passed 924 tests, including
34 C3 safety cases. The RAG suite passed 261 tests with four live opt-ins
skipped. The cached Orders image passed eight tests. The Metrics, Logs
and Traces MCP servers passed 72 tests. Disposable negative controls
detected disabled timeouts and missing pipe cleanup. Both dependency
checks and the historical integrity checks passed.

The [C3 safety notes](agent/README.md#c3-operational-safety-and-c4-handoff)
record the findings, limits and proposed C4 scope. No remediation was
executed.

## C4 isolated recovery implementation — 2026-12-31

The [C4 workflow](agent/README.md#c4-isolated-orders-recovery) adds
one isolated lab action for an unexpectedly stopped Orders container.
The existing C3 policy still denies operational remediation. The C4
investigator uses a separate HTTP 502 contract. The process stop reason
remains unknown. The owner must approve a specific proposal and retain
its approval digest before the executor can consume a one-use claim.

The 74 focused tests exercised the real networkless worker, mock and
exact replay inference, a fake executor and a mocked Engine transport.
The successful synthetic investigation made one fake dispatch and
verified a fresh HTTP 200, checkout, read and unchanged empty fixture.
Lost acknowledgement and interrupted persistence blocked redispatch.
The first full run exposed a negative test that used a timestamp from
pytest collection. The fixture now creates a future timestamp at test
execution. Production deadlines remain unchanged. The complete offline
agent, capture, baseline and causal rerun passed 998 tests in 301.85
seconds with credentials removed and external networking blocked.

The B5 and B6 verifiers, historical capture checks, C2 manifest and
corpus checks, owner pins and recovery backup checksums passed. The
vector digest was checked against the stored manifest offline. No
provider, benchmark, Docker action or fault activation ran.
### C4 isolated controller and acceptance preparation

The C4 controller now provisions a separately owned rootless lab with
an internal network, a fixed read-only probe, a disposable PostgreSQL
database and the operational Orders image. It checks the Gateway access
record directly from the owned container. Two deterministic synthetic
orders replace the empty fixture for lab acceptance. The lifecycle
journal binds preparation, the healthy baseline, one controlled stop
and scoped cleanup. A separate approval still gates recovery.

The focused recovery suites passed 90 tests. The complete offline suite
passed 1,014 tests in 314.85 seconds. The six cached image identities,
all agent and RAG dependency pins, historical evaluations, owner pins,
approved corpus and backup checksums matched. No lab was created.
Actual telemetry, outage, recovery and cleanup await the separate owner
authorization in the [C4 runbook](agent/README.md#proposed-real-acceptance-procedure).

### C4 isolated readiness check — 2026-12-31

The owner authorized one isolated session and independently retained
the plan and fixture pins. The separate rootless engine loaded the six
verified cached images. The controller created seven containers and
one private network, then seeded the disposable database. Preparation
took 17.606 seconds. The follow-up readiness check found that the
pinned Tempo 2.9.0 image had exited with code 2. Its command rejected
`-usage-reporting.enabled`. The lab had six active network members
instead of seven. No baseline request, controlled stop, model attempt
or recovery dispatch occurred. The two-record HTTP invariant remains
unverified.

The controller removed the seven owned containers and the network in
2.211 seconds. The private engine had no remaining containers, volumes
or lab network. Its transient service stopped. The production inventory
matched the original snapshot. The 52 lifecycle records, owner pins and
Tempo diagnostic remain private.

The controller now uses `-reporting.enabled=false`, the option listed
by the pinned binary. It checks process state after startup and requires
direct telemetry and Orders readiness before seeding or marking the lab
ready. All 92 focused tests and 1,016 affected offline tests passed.
The full run took 293.28 seconds with credentials removed and external
networking blocked. The corrected configuration needs a new authorized session.
The previous session is closed and publication remains blocked.

### C4 corrected readiness and expired session — 2026-12-31

The cached image and startup review confirmed the corrected Tempo flag.
The controller now polls only a running Tempo instance returning HTTP
503 during preparation, within the existing preparation budget. The
93 focused tests and all 1,017 affected offline tests passed.

The new private lab verified all seven network members, Tempo and
Orders readiness, and healthy peer services. Preparation took 31.997
seconds. The two synthetic orders were inserted after readiness in
0.113 seconds. The session expired before the independent lab pin and
healthy workload. The incident window never opened. No controlled fault,
investigation or recovery dispatch occurred.

The private daemon had stopped. After verifying the seven stored
identities and disabled restart policies, the controller reopened the
daemon for cleanup only. It confirmed zero running containers, removed
the seven owned containers and network, and verified an empty inventory
in 0.949 seconds. The daemon stopped and the 52 lifecycle entries were
retained. The production services remained stopped with their original
IDs. The wider Docker inventory digest changed, and the default bridge
had a new creation timestamp during WSL restoration. The production
inventory was stable across the cleanup itself.

The two-record HTTP read-back, correlated baseline and recovery remain
unverified. The expired session is closed. Publication requires a fresh
owner-authorized session and actual recovery acceptance.

### C4 healthy baseline and stopped-state evidence — 2026-12-31

A fresh owner-authorized lab passed all seven readiness checks. The
owner independently retained the plan, fixture and lab pins. Preparation
took 35.874 seconds, including a 0.136-second fixture insert. The single
healthy Gateway request returned HTTP 200 with a correlated Orders trace,
successful checkout and read, and the exact two-record digest. The
baseline took 8.136 seconds, including telemetry ingestion. The Gateway
server span lasted 183.064 milliseconds.

After the owner ready signal, one controlled stop reached the exact Orders
container. The process exited 0.532 seconds after the stop intent. The
direct readiness probe failed with `EAI_AGAIN` during name resolution.
The controller requires connection refusal or a definitive missing name.
The temporary resolver error left the lifecycle at `stopping`. A separate
diagnostic confirmed the exited container and healthy peers, but the
probe again returned the same temporary DNS error. No outage workload,
investigation, proposal, approval or recovery dispatch followed.

Scoped cleanup removed the seven containers and network in 2.497 seconds.
The private daemon stopped with zero lab resources. The production
inventory matched the snapshot taken at this session's start. The
54 lifecycle records and diagnostic remain private. The implementation
and test files matched the 1,017-test preflight. Publication remains
blocked pending independently verified stopped-state readiness evidence
and actual recovery acceptance.

### C4 network diagnostic and endpoint contract — 2026-12-31

A separately authorized diagnostic used only Gateway, Orders with
disposable SQLite, and Tempo on an internal rootless bridge. The healthy
Docker resolver returned one address. The hostname and direct IP both
served HTTP 200. One controlled stop removed the Orders endpoint and
cleared its IP. Docker's embedded resolver returned SERVFAIL and
Python reported `EAI_AGAIN`. The direct connect timed out after four
seconds. One Gateway request returned HTTP 502. The existing C4 rules
verified its access record, failed client span, intended destination and
`httpx.ConnectError`. The experiment ended with an empty lab inventory,
an inactive daemon and 36 retained private records. No recovery ran.

The v2 plan and outage evidence bind the healthy endpoint to the exact
container and network. The host rechecks the binding before stopping,
then requires removal, no IP reuse and a failed direct connection.
The temporary DNS error cannot qualify. The recovery path verifies a
newly assigned endpoint against the same container and network and
checks that it remains stable through the recovery workload. The 111
focused tests passed. The earlier journals remain readable under their
original bindings.

### C4 direct endpoint revalidation — 2027-01-01

The v2 lab passed the healthy two-order baseline, then recorded one
controlled stop and a direct connection timeout at the removed endpoint.
Gateway returned HTTP 502. The final readiness inspection failed, and a
separate read-only probe reported host unreachable (errno 113). The
controller rejected the capture before inference. Cleanup removed the
seven lab containers and bridge. The production inventory matched its
initial snapshot. The closed journal retains 55 records.

The v3 probe distinguishes host unreachable during connect from DNS
errors, network unreachable and response timeouts. Repeated inspections
can alternate between the two observed connect failures only while
the retained endpoint, target, network and stop timestamp agree.
All 115 focused tests passed after correcting two synthetic fixtures.
Actual recovery still requires a new owner-authorized session.

### C4 v3 isolated outage and approval expiry — 2027-01-01

The full offline agent, capture, baseline and causal suite passed
1,039 tests, including the 115 focused recovery tests. Both environments
passed dependency checks. The isolated lab passed readiness and its
single healthy HTTP 200 baseline with checkout, read and the exact
two-record fixture. One controlled stop removed the verified endpoint.
Direct probes recorded a connect timeout and host unreachable. The
19.651-second capture verified Gateway HTTP 502, the matching access
record, failed Orders client span, stopped target and healthy peers.
One isolated mock attempt accepted `orders_process_unavailable` with
unknown stop reason and zero provider sends.

The owner pinned the investigation and locally approved the proposal.
The independent approval pin was absent at the two-minute expiry.
The journal contains no claim or wire record. No recovery was dispatched
or verified. Scoped cleanup removed all seven containers and the bridge,
stopped the private engine and preserved 55 lifecycle records. Production
inventory matched its initial snapshot. Publication remains blocked.

### C4 owner approval and isolated recovery — 2027-01-01

The owner terminal now checks and exclusively retains the investigation
and approval digests without manual substitution. It validates the
proposal against the original evidence, requires the exact typed
approval phrase and checks expiry before and after pinning. A disposable
terminal rehearsal measured 0.153 seconds of processing, including
proposal generation, plus 0.301 seconds of simulated response time.
The rehearsal made zero dispatches. All 131 focused tests and all 1,055
affected offline tests passed with credentials removed and external
networking blocked. Both environments passed dependency checks.

The new authorized lab passed readiness and a single HTTP 200 baseline
with checkout, read and both pinned synthetic records. One controlled
stop removed the verified Orders endpoint. A 16.696-second capture
confirmed the Gateway HTTP 502, matching access record, failed Orders
client span, stopped target and healthy dependencies. One networkless
mock attempt accepted `orders_process_unavailable` with unknown stop
reason and zero external sends.

The owner approved the exact proposal locally and the owner process
retained the independent approval pin. The host rechecked the bindings
and persisted one claim and one wire record. The single Engine start
was acknowledged. Independent checks verified the same running target,
direct readiness, fresh correlated HTTP 200, checkout, read, healthy
dependencies and the original two-record digest. Verification took
14.593 seconds. The `c4-recovery-v1` report recomputed against the
private records before and after cleanup. The report spans 97.406
seconds from proposal through recovery, including owner review.

Scoped cleanup removed the seven containers and bridge and stopped
the private engine. The production inventory matched its initial
snapshot. The 55 lifecycle records and private execution records were
preserved. B5 and B6 report checks, historical pins, the approved
corpus, C2 retained generation bindings and backup checksums passed.
This single isolated recovery used mock inference. It establishes
neither live model accuracy nor production remediation readiness.

### C5 live operational acceptance — 2027-01-01

The [C5 acceptance record](agent/README.md#c5-live-operational-acceptance)
documents three accepted live diagnoses and one host-side prevention
check. The owner confirmed the free plan and quota before dispatch.
Two healthy checks passed in the first lab. Its lease expired before
the stop. After WSL restarted, the original private daemon was used for
cleanup only. All eight owned containers, including the temporary
Qdrant copy, and the private bridge were removed. The production
inventory fingerprint differed across the interruption. Its cause
remains unresolved. Production services were stopped at both checks.

The owner separately authorized a new lab and the unused outage slot.
The one-use continuation verified the original plan, healthy receipts
and clean journal. One controlled stop produced a correlated Gateway
502, failed Orders connection and confirmed stopped target. C1 rejected
the incomplete HTTP chain before inference. The outage investigator
accepted the supported diagnosis with unknown stop reason. The owner
approved the exact proposal and independently pinned the approval.
One acknowledged start restored the same container. The fresh HTTP 200,
checkout, read, readiness, healthy peers and two-record digest passed.
Verification took 9.272 seconds. The recovery report recomputed before
and after cleanup. The second lab's production inventory matched its
starting snapshot.

Three sends consumed 3,828 tokens against 21,233 reserved, with zero
retries. The full offline suite passed 1,070 tests. All 23 dependency
pins and both pip checks passed. B5 and B6 results, the published C4
report, historical journals, owner pins, C2 retained bindings, approved
payloads and backup checksums verified. This is a bounded lab acceptance.

## First-session read-only reconciliation
1. Read all four context files.
2. Inspect git status, relevant history and repository layout (avoid secrets and generated data).
3. Map actual services, compose/telemetry, faults/ground truth, benchmark format, detectors, MCP implementations and tests against the roadmap.
4. Identify mismatches, missing prerequisites and uncertainties. Report observed vs documented status and the next suggested steps.
5. Do not edit, install, commit, push, inject faults or implement RAG during initial reconciliation unless explicitly authorized.

## Future update format
For every verified milestone, add date, task, changed paths, commands/test results, commits (if authorized), architecture decisions, unresolved issues and the next approved task. Keep failures and open questions visible.
