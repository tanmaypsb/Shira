<div align="center">

<img src="https://github.com/user-attachments/assets/2670899a-f2c9-4b19-a981-60343f395831" alt="Shira Logo" width="280">

# Shira

**Evidence-bound incident investigation and human-approved recovery for a microservices lab**

[![Release](https://img.shields.io/badge/release-v1.0.0-blue)](https://github.com/tanmaypsb/Shira/releases/tag/v1.0.0)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB)](agent/requirements.txt)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)


[Quick start](#quick-start) · [Architecture](#architecture) · [Results](#measured-results) · [Safety](#security-model) · [Limitations](#limitations-and-roadmap)

</div>

## Overview

An HTTP error does not identify its cause. In a service chain, the same Gateway failure can originate in database checkout, application serialization, or an unavailable upstream process. Shira collects bounded operational evidence, correlates it to one request, and asks a single-call investigator for a structured diagnosis. A trusted host checks citations and causal support before reporting a result. Missing corroboration remains visible instead of becoming an invented root cause.

V1 is a **manual, read-only investigation workflow** for Gateway `GET /orders`. Approved retrieval can add architectural context. A separate, owner-authorized isolated lab supports one recovery action: starting the exact verified stopped Orders container after explicit human approval. Shira does not detect incidents autonomously or repair production services.

### V2 Stage 1 · External applications

The `python -m shira` backend discovers Python and Node.js projects, registers services in a private SQLite database and collects evidence through configured read-only adapters. It runs independently of the demonstration stack. Reports cite observed HTTP errors or stopped runtimes and leave the cause unresolved. The six scoped MCP servers bind each session to one service and registration revision. HTTP integrations require an explicit port on `127.0.0.1` or `[::1]`.

The Stage 1 review recorded **576 passing tests and 2 skipped**. Disposable Python and Node.js services and MCP stdio sessions ran in an isolated network. Docker, Prometheus, Loki and Tempo responses were simulated. See the [V2 setup and verification guide](shira/README.md).

### V2 Stage 2 · Monitoring and investigation

The development workflow adds deterministic monitoring, durable incident state, optional model-assisted investigation and application-specific hybrid retrieval. Routine polls use no model calls. The host validates citations and requires corroborated trace and log evidence for supported dependency failures. The [Stage 2 guide](shira/STAGE2.md) covers the commands, limits and offline comparison.

## Capabilities

| Area | Implemented V1 behavior |
| --- | --- |
| Evidence collection | Host-scoped Health, Metrics, Logs and Traces MCP reads; bounded Orders Loki reads for supported failure evidence; request and time-window correlation. |
| Investigation | One structured model attempt, no automatic retry or reconsideration; deterministic symptom, causal and citation validation. Mock, replay and explicit live Groq modes. |
| Diagnoses | Healthy `200`; supported database checkout or serialization failures behind `500`; inconclusive cause when corroboration is insufficient. Missing or ambiguous evidence can stop before inference. |
| Optional retrieval | Approved 125-chunk corpus; CPU E5 + BM25 with reciprocal rank fusion (RRF), Qdrant generation and exact vector checks. Reviewed context stays separate from incident evidence. |
| Isolated recovery | Correlated `502` and independently verified stopped Orders process; exact proposal, local owner approval, durable one-use claim, fixed Docker start and independent recovery checks. |
| Evaluation | Frozen causal comparison, retrieval evaluation, offline regressions and three live operational acceptance calls. [LangGraph](evaluation/causal/RESULTS.md) remains an evaluated alternative. |

The active manual path handles `200` and `500`. The stopped-process `502` path has a separate lab-only contract. Neither a database failure nor a serialization exception permits the recovery action.

## Architecture

```mermaid
flowchart LR
    subgraph Lab[Isolated application lab]
        GW[Gateway] --> ORD[Orders]
        ORD --> PG[(PostgreSQL)]
    end
    subgraph Telemetry[Operational telemetry]
        PROM[Prometheus]
        ALLOY[Alloy]
        LOKI[Loki]
        TEMPO[Tempo]
    end
    PROM -- scrape --> GW
    PROM -- scrape --> ORD
    GW -- OTLP traces --> TEMPO
    ORD -- OTLP traces --> TEMPO
    GW -- container logs --> ALLOY
    ORD -- container logs --> ALLOY
    ALLOY --> LOKI
    subgraph Host[Trusted host: scope, credentials and validation]
        TR[Manual trigger] --> COL[Fixed host broker and Loki read]
        COL --> COR[Correlate HTTP, logs and spans]
        COR --> PROJ[Typed evidence + ev_ citations]
        RAG[Optional approved RRF retrieval] --> CTX[Reviewed context + ctx_ citations]
        PROJ --> CHECK[Exact worker request check]
        CTX --> CHECK
        CHECK --> API[One host-controlled provider request]
        VAL[Diagnosis and citation validator]
        VAL --> REP[Structured investigation report]
        REP --> ELIG[Separate 502 lab eligibility check]
        ELIG --> PROP[Exact proposal + owner approval]
        PROP --> CLAIM[Durable one-use claim]
        CLAIM --> START[Fixed Docker Engine start]
        START --> VERIFY[Independent recovery verification]
    end
    OWNER[Human owner] --> PROP
    API --> PROVIDER[Groq, explicit live mode]
    PROVIDER --> VAL
    subgraph Worker[Networkless isolated investigator]
        W[Verify bounded projection]
    end
    subgraph MCP[Networkless evidence worker]
        MW[Health / Metrics / Logs / Traces MCP]
    end
    COL --> MW
    MW --> COR
    PROM --> COL
    LOKI --> COL
    TEMPO --> COL
    PROJ --> W
    CTX --> W
    W --> CHECK
```

The model receives only approved typed facts and opaque citations. It cannot choose collection endpoints, query Docker, run tools or authorize recovery. The host keeps raw telemetry, credentials, target identities, corpus provenance and owner records private. Context citations (`ctx_`) cannot satisfy operational causal citations (`ev_`). See [architecture decisions](ARCHITECTURE.md) and the [agent runbook](agent/README.md).

### Technology stack

| Layer | Components |
| --- | --- |
| Services | Python, FastAPI, PostgreSQL, Docker Compose |
| Observability | OpenTelemetry, Prometheus, Loki, Tempo, Grafana Alloy |
| Evidence access | Health, Metrics, Logs and Traces MCP servers; fixed host-side Loki reads |
| Investigation | Python, Pydantic contracts, Bubblewrap networkless worker, Groq `openai/gpt-oss-120b` (explicit live mode) |
| Retrieval | E5 embeddings, BM25, RRF, Qdrant; optional MiniLM reranker in the evaluation toolkit |
| Recovery | Separate rootless Docker lab, owner-controlled local approval, durable claim and restricted Engine start |

Code and Git MCP servers exist for development, but the operational investigator has no direct access to them. LangGraph is implemented and evaluated; V1 uses the single-call path.

## Quick start

These commands were verified from a full checkout on Arch Linux under WSL2. The offline demonstration uses a synthetic response and makes **no provider or Docker request**. Use a non-root Linux account with CPython 3.12, `pip` with `--python` support, `/usr/bin/bwrap`, `/usr/lib`, `unshare` and enabled unprivileged user namespaces. Dependency installation requires package access; the demonstration itself runs without network access.

```bash
git clone https://github.com/tanmaypsb/Shira.git
cd Shira
python3.12 -m venv --without-pip agent/.venv
pip --python agent/.venv/bin/python install --only-binary=:all: -r agent/requirements-dev.txt
pip --python agent/.venv/bin/python check
unshare --user --map-current-user --net env -i HOME="$HOME" PATH=/usr/bin:/bin agent/.venv/bin/python -B -m agent.baseline.investigator --demo
```

Expect `mode=offline_mock`, HTTP `500`, `causal_status=inconclusive` and `root_cause=null`. The worker verifies the bounded request before accepting the synthetic reply.

### Investigate local telemetry

This optional path needs Docker Desktop WSL integration, Docker Compose v2, Bash and curl. Use a **disposable trusted lab**: Compose publishes service ports, including PostgreSQL, and Alloy reads the Docker socket. The following commands build the service images and start only the dependencies needed for this investigation. Create `.env` only for a fresh lab; the command refuses to overwrite it.

```bash
(umask 077; set -C; python3.12 -c 'import secrets; print("POSTGRES_DB=shira"); print("POSTGRES_USER=shira"); print("POSTGRES_PASSWORD=" + secrets.token_hex(24))' > .env)
docker compose build gateway orders payments inventory
docker compose up -d --no-build --wait --wait-timeout 90 gateway prometheus loki alloy
for url in http://127.0.0.1:8000/health http://127.0.0.1:8001/health http://127.0.0.1:9090/-/ready http://127.0.0.1:3100/ready http://127.0.0.1:3200/ready; do
  curl -fsS --max-time 5 -o /dev/null -w '%{http_code} %{url_effective}\n' "$url" || break
done
curl -fsS --max-time 10 -o /dev/null -w 'Gateway HTTP %{http_code}\n' http://127.0.0.1:8000/orders
sleep 19
env -u GROQ_API_KEY agent/.venv/bin/python -B -m agent.operational --lookback-seconds 30 --mock
```

For a complete healthy result, inspect the `c1-operational-v1` report for `collection=ready`, `validation=accepted`, `diagnosis.outcome=healthy`, one mock attempt and zero provider wire sends. Delayed or ambiguous traces and missing operation evidence can stop inference; a null investigation means no model attempt occurred. The supported lookback is 1–45 seconds. Stop the disposable Compose services with `docker compose stop` when finished. The [C1 guide](agent/README.md#c1-manual-investigation) explains the report and replay modes.

Optional C2 retrieval requires a separately provisioned, independently pinned approved generation and the dedicated RAG environment. It is **not** required for C1. Follow the [C2 guide](agent/README.md#c2-opt-in-operational-retrieval) and [generation procedure](rag/README.md); do not substitute an unverified Qdrant collection.

### Human-approved recovery

Recovery is an isolated acceptance procedure, not a general CLI for arbitrary containers. The [C4 runbook](agent/README.md#c4-isolated-orders-recovery) describes the dedicated rootless engine, seven-container lab, synthetic two-record fixture and owner pinning. A healthy baseline precedes one separately authorized Orders stop. The host then requires a matching Gateway `502`, failed client span, independently verified stopped target, direct readiness failure and healthy dependencies.

The owner reviews and types approval for the **exact** proposal digest. Only then can the executor persist a one-use claim and send one fixed Engine start to the immutable target ID. Fresh readiness, correlated Gateway and Orders `200`, successful checkout and read, dependency health and an unchanged fixture determine recovery. An uncertain dispatch is reconciled read-only; it is never retried automatically. Mock or replay investigation cannot authorize ordinary recovery.

## Measured results

### Causal architecture comparison

The [B6 protocol and results](evaluation/causal/RESULTS.md) evaluated eight independently captured incidents twice, giving 16 architecture-case evaluations. Each split had two distinguishable failures, a positive healthy control and a limited-evidence case requiring abstention. The frozen policy required an additional supported cause for LangGraph to replace the single-call baseline.

| Investigator | Split | Correct cases | Supported causes | Abstentions | Tokens | Median end-to-end |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Single-call | Development | 4/4 | 2/2 | 1/1 | 6,189 | 1,832.92 ms |
| LangGraph | Development | 4/4 | 2/2 | 1/1 | 6,049 | 1,663.13 ms |
| Single-call | Held-out | 4/4 | 2/2 | 1/1 | 6,352 | 1,405.11 ms |
| LangGraph | Held-out | 4/4 | 2/2 | 1/1 | 5,962 | 1,653.78 ms |

All 16 attempts passed worker isolation and used one provider send each, consuming 24,552 tokens. Both held-out runs tied on all four cases with zero additional supported causes. LangGraph remains an evaluated alternative; single-call remains V1's default. This small benchmark covers familiar mechanisms and does not establish general accuracy. The earlier [B5 pilot](PROGRESS.md#b5-closed--measured-one-call-baseline) also retains validation failures.

### Retrieval evaluation

On the approved 125-chunk snapshot, the [held-out retrieval evaluation](rag/README.md#stage-6-retrieval-evaluation) measured four methods on 37 answerable questions. RRF without reranking had **81.6% recall@5** and **91.9% hit rate@5**. Optional MiniLM reranking had 74.7% recall@5. Warm median retrieval was **51.48 ms** for RRF and **1,269.87 ms** for MiniLM in that evaluation. Those timings exclude full operational subprocess startup. One development judgment omission remains recorded; retrieval has no verified abstention for unanswerable questions.

### Operational acceptance

| Check | Inference | Provider sends | Recorded tokens | Result |
| --- | --- | ---: | ---: | --- |
| C4 isolated recovery | Mock | 0 | — | One owner-approved start; independent recovery in **14.593 s** |
| C5 healthy | Live | 1 | 1,118 | Accepted, evidence-cited healthy diagnosis |
| C5 healthy + approved context | Live | 1 | 1,292 | Accepted with `reads_database` context; **44.794 s** retrieval plus **993.58 ms** provider time |
| C5 stopped Orders | Live | 1 | 1,418 | Accepted `orders_process_unavailable`; one owner-approved start; independent recovery in **9.272 s** |

C5 used three live `openai/gpt-oss-120b` calls, zero retries and 3,828 reported tokens against 21,233 reserved. The outage investigation identified service unavailability; the reason for the stop remained unknown. Both recovery demonstrations verified the same container, fresh correlated HTTP `200`, checkout, read, healthy dependencies and preservation of both synthetic records. The most recent full affected offline run passed **1,070 tests**. These are acceptance checks, not estimates of production reliability or general model accuracy. The owner attested to free-tier eligibility and quota; the project did not independently verify billing status with the provider.

## Security model

- **Trusted host:** fixes incident scope, endpoints, retrieval query, model budget and exact request; keeps credentials and private provenance outside the worker and model projection.
- **Isolated worker:** has no network, Docker socket or command authority. The host compares its projection and validates model output, citation existence and semantic support.
- **Approved context:** requires corpus approval, generation and manifest binding, source-range checks and exact server-backed vector inventory verification before and after search. Context cannot prove current incident causality.
- **Recovery boundary:** a model diagnosis never grants action authority. Fresh host evidence, independent owner report binding, exact proposal approval and pin, durable one-use claim and pre-dispatch identity checks precede the sole lab-only start action. The safety claim is at most one authorized dispatch attempt under trusted local-owner and preserved-registry assumptions, not exactly-once external execution.
- **Failure handling:** missing evidence can prevent inference; ordinary retrieval unavailability can fall back to evidence-only investigation; integrity or disclosure violations fail closed. No automatic model retry, approval, remediation retry or unrestricted tool use is available.

## Repository map

| Path | Purpose |
| --- | --- |
| [`apps/`](apps/) | Gateway, Orders, Payments and Inventory services |
| [`mcp-servers/`](mcp-servers/) | Evidence MCP servers and separate development Code/Git servers |
| [`agent/`](agent/) | Operational investigator, evidence boundaries, reports and isolated recovery |
| [`shira/`](shira/) | V2 application registry, scoped adapters, MCP interfaces and local retrieval |
| [`rag/`](rag/) | Approved corpus, generation management and retrieval evaluation |
| [`evaluation/`](evaluation/) | Frozen capture, baseline and causal benchmark protocols and results |
| [`infrastructure/`](infrastructure/) | Prometheus, Loki, Tempo and Alloy configuration |

## Limitations and roadmap

V1 supports a narrow route and a single isolated recovery action. It has no autonomous alert-to-investigation loop, general fault coverage, production remediation or automatic PR generation. The three live calls are too few to establish live abstention or general diagnostic accuracy. Shared log/span instrumentation can share failure modes. Short windows can lack usable Prometheus counter pairs, and Tempo discovery can be delayed or ambiguous. The 44.794-second C5 retrieval shows that warm retrieval benchmarks do not predict cold operational latency.

Across a WSL interruption during C5, the **production inventory fingerprint changed for an unresolved reason**. Production services were stopped at both checks; the second isolated lab's inventory matched before and after cleanup. No causal explanation for that inventory change is claimed. Direct application dependencies are pinned, but transitive dependencies and mutable base or infrastructure images limit build reproducibility.

The original seven-phase roadmap includes broader detection evaluation, additional incident families, patch and PR generation, larger benchmarks, fine-tuning and a dashboard. Those remain future work; the [progress record](PROGRESS.md) distinguishes completed milestones from open items.

## License

Shira's original repository code and documentation are available under the [MIT License](LICENSE), copyright © 2027 tanmaypsb. Third-party dependencies, models and container images retain their own licenses and notices.
