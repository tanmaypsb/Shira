# Shira — Architecture and engineering decisions

## Purpose
AI-powered self-healing incident response in a controlled microservices environment: detect, collect evidence, investigate, identify root cause, recommend/generate remediation, verify the fix. Portfolio-grade AI and systems engineering, not a chatbot.

## Current state and intended flow
The handoff reports an existing Dockerized Gateway, Orders, Payments, Inventory application using FastAPI/PostgreSQL, Prometheus metrics and distributed tracing, and six investigation MCP servers (Git MCP specifically verified read-only; verify exact behavior of others). Actual files/ports/relationships must be inspected. The flow below is a conceptual target, not a claim that the entire pipeline is running:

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

Stage 1 implements ingestion and token counting with tokenizer files only. The indexing, search and reranking design remains approved future work.

Snapshot approvals bind paths to exact Git blobs. Restricted Python selections
retain original source coordinates and cannot expand into full-file history.
The future index manifest should track logical file identity separately from
revision-specific citation IDs and the embedding input fingerprint. See the
[Stage 1 citation contract](rag/README.md#citations).

## Investigation and remediation invariants
Collect live evidence, propose and test three competing hypotheses, cite actual log and code locations and acknowledge insufficient evidence. Never fabricate an incident or force a diagnosis. Keep agent state/retries bounded and recorded. Generated fixes must be tested in isolated resource-limited environments, challenged by critic, audited and human-approved before merge; avoid unapproved live changes.

## Evaluation and safety
Ground-truth root-cause and correct-fix annotations must remain independent from generated answers. Evaluate detection precision/recall/time-to-detect, root-cause accuracy, fix success, cost and latency. Keep test scenarios separable from model training and RAG answer leakage. Log failures, retain reproducible configurations and conduct original ablations. Human approval, command allowlist and audit log are original requirements.

Before held-out investigations, enforce the same evidence restrictions across
RAG, Code MCP and Git MCP. Direct file reads, search, commit messages, diffs and
blame can otherwise reveal excluded material. Stage 1 applies the policy only
to ingestion. Automated filters supplement human review of exact content.

## Decision record
The owner approved the RAG stack after completing the RAG learning phase. See the design above and [Stage 1 corpus policy](rag/README.md).
