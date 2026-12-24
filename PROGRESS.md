# Shira — Current handoff and progress

The initial handoff came from the owner and the original workbook. The workbook's status cells are outdated. The RAG sections below record checks performed against the repository.

## Current checkpoint

- Phase 3, Investigation Agent. The six MCP servers precede the RAG milestone.
- Stage 1 was approved, committed and pushed at `0b3cda5`. Stage 2 local embedding generation, Qdrant indexing and dense retrieval are implemented and awaiting owner review.
- Hybrid retrieval, reranking, incremental publication and retrieval evaluation remain pending.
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
- Stage 2 changes are unstaged and awaiting review.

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

## Pending work
- BM25 hybrid retrieval, rank fusion, reranking, incremental index publication and retrieval evaluation.
- Investigation loop, three hypotheses with evidence-backed tests, structured citations, five-fault diagnosis.
- Broaden and verify detection evaluation across the intended fault suite.
- All subsequent roadmap milestones: verified patches, sandbox, critic, bounded retry, PRs, benchmark and ablations, fine-tuning/serving, dashboard, documentation, safety and launch.
- Foundation and detection implementation completeness: confirm from repository; do not infer all tasks are done just because Phase 3 has started.

## First-session read-only reconciliation
1. Read all four context files.
2. Inspect git status, relevant history and repository layout (avoid secrets and generated data).
3. Map actual services, compose/telemetry, faults/ground truth, benchmark format, detectors, MCP implementations and tests against the roadmap.
4. Identify mismatches, missing prerequisites and uncertainties. Report observed vs documented status and the next suggested steps.
5. Do not edit, install, commit, push, inject faults or implement RAG during initial reconciliation unless explicitly authorized.

## Future update format
For every verified milestone, add date, task, changed paths, commands/test results, commits (if authorized), architecture decisions, unresolved issues and the next approved task. Keep failures and open questions visible.
