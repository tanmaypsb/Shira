# Shira — Current handoff and progress

This initial record is synthesized from the owner's project handoff and the original workbook. The actual repository was not inspected when preparing this file. All reported results below must be reconciled against the checkout; they are not newly executed tests. The workbook's status cells were all "Not started" and are outdated relative to the handoff. Do not use them to calculate current completion.

## Current checkpoint

- Phase 3, Investigation Agent. The six MCP servers precede the RAG milestone.
- The owner completed RAG learning, selected the architecture, and authorized Stage 1 only. Stage 1 ingestion, chunking and citations are implemented and awaiting owner review.
- Stage 2 includes indexing and retrieval. Stage 3 covers retrieval evaluation. Neither stage has started.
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
- No changes were staged, committed or pushed. Review the implementation and test results before authorizing any Git action.

## Pending work
- Qdrant indexing, BM25 hybrid retrieval, rank fusion, reranking, and retrieval evaluation.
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
