# Shira RAG

This package loads approved Git objects and returns citation-ready LangChain
documents. The Stage 1 commands inspect the corpus and print counts and exclusion
reasons. Stage 2 adds local E5 embeddings, a persistent Qdrant collection and a
LangChain dense retriever. Stage 3 adds local BM25 and side-by-side search.
Stage 4 adds reciprocal rank fusion and optional local MiniLM reranking.
Stage 5 adds incremental updates and atomic local publication of index generations.
Stage 6 evaluates retrieval and verifies HNSW traversal in a disposable instance.

## Corpus policy

Run `python -m rag --show-policy` before ingesting. The policy defaults to snapshot
`b9309538517c066fc47f463ba5e78e4de9874d9a`.

| Source | Allowed paths or commits |
| --- | --- |
| Python code | `apps/gateway/app/main.py`, `apps/inventory/app/main.py`, `apps/payments/app/main.py`, and the reviewed ranges of `apps/orders/app/main.py` below |
| Configuration | `docker-compose.yml`, `infrastructure/alloy/config.alloy`, `infrastructure/loki/loki-config.yaml`, `infrastructure/prometheus/prometheus.yml`, `infrastructure/tempo/tempo.yaml` |
| Git history | Messages and approved-path diffs for `891be56`, `b81bcad`, `ff98e9a`, and `57a613f`. The policy stores the full IDs. |
| Runbooks and incident reports | Empty by default. Approve each Markdown or plain-text file under `docs/runbooks/` or `docs/incidents/` by its exact path and Git blob ID. |

Every other path and history revision is excluded. This covers unapproved Orders
code, `fault-injector/`, `evaluation/`, generated data, environment files,
the workbook, working-tree edits, and test fixtures. Only regular UTF-8 blobs
within the size limit are eligible. Credential and benchmark markers are checked
on both sides of a historical change. Re-review content and add held-out scenario
markers before changing the corpus or admitting incident reports. Pattern checks
are a backstop for corpus review. They cannot identify every secret or recognize
arbitrary prose that gives away a held-out answer.

`CorpusPolicy.sources` holds one `ReviewedSource` per approved code or configuration
path. A new snapshot can reuse an approval only when its Git blob ID still matches.
Review a changed blob and replace its approval explicitly. Select a whole file,
ordered disjoint inclusive line ranges, or qualified Python symbols such as
`Service.check_health`. Symbol selection includes decorators. Orders requires a
restricted selection. The loader rejects overlapping or ambiguous symbols, and
keeps the original line numbers when it extracts a slice. A history approval
applies to the commit message and the diff of eligible whole files only.
Restricted selections never open the full source through history.

The CLI reports excluded inputs by revision, approved path when applicable, and
reason code. Examples include `unapproved_blob`, `credential_marker` and
`invalid_symbol_selection`. Paths outside the allowlist are never enumerated.

### Approved Orders and Alloy scope

- `apps/orders/app/main.py` at snapshot `b930953`, blob
  `147450b7eab6ebc04815e20fd3ad9058d4b9df96`. Include lines 1–22 for ordinary
  imports, 27–104 for database setup, schemas and the app, line 146 for metrics,
  and 149–235 for startup, health, serialization and order handlers. Exclude
  the control import at 24, middleware and comments at 107–145, endpoints from
  238 onward, and all of `apps/orders/app/fault_control.py`.
- `57a613f927eaeb49efbf1264045c9c68e911654e` for Alloy service-label relabeling.
  The corpus includes the reviewed commit message and only the
  `infrastructure/alloy/config.alloy` diff. The benchmark and fault-related
  changes in this commit are excluded.

## Local verification

Run from the repository root with `uv` available. The managed interpreter and
virtual environment are local to this checkout.

```bash
UV_PYTHON_INSTALL_DIR="$PWD/rag/.venv-python" uv venv --python 3.12 --managed-python rag/.venv
uv pip install --only-binary :all: --python rag/.venv/bin/python \
  --index https://download.pytorch.org/whl/cpu -r rag/requirements-dev.txt
rag/.venv/bin/python -c 'import sysconfig; from pathlib import Path; (Path(sysconfig.get_path("purelib")) / "shira_rag.pth").write_text(str(Path.cwd()) + "\n")'
rag/.venv/bin/python -m pytest -q rag/tests
rag/.venv/bin/python -m rag --show-policy
```

The local `.pth` entry makes the package importable from subdirectories. Recreate
it after moving the checkout. Git discovers the worktree root from the current
directory or `--repo`. Relative tokenizer paths resolve from that root.

Use the `tokenizer.json` files from these Hugging Face revisions.

- [intfloat/e5-base-v2](https://huggingface.co/intfloat/e5-base-v2/blob/f52bf8ec8c7124536f0efb74aca902b2995e5bcd/tokenizer.json)
- [cross-encoder/ms-marco-MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2/blob/233902d25c440f23af6f7d6e94d2946bac0bee0a/tokenizer.json)

Place the files under the ignored `rag/.tokenizers/` directory and pass them
explicitly.

```bash
rag/.venv/bin/python -m rag \
  --e5-tokenizer rag/.tokenizers/e5.json \
  --minilm-tokenizer rag/.tokenizers/minilm.json
```

Both revisions have the same tokenizer file SHA-256
`d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66`.
The loader verifies the files, parsed configuration and BERT special-token
layout before ingestion. The defaults target 320 tokens per chunk, reserve 128 MiniLM query tokens, and
cap both model inputs at 512. Counting includes the E5 passage prefix, special
tokens, and MiniLM pair overhead. Adjust the limits via CLI flags or
`TokenLimits`. `TokenBudget.fits_pair` checks actual query-passage pairs before
reranking. The splitter probes at most 4,096 characters at a time
to bound work on oversized lines.

## Citations

File chunks retain exact source slices, with 1-based inclusive line and
character columns at the pinned revision. Commit message chunks cite Git
message lines and the commit ID. Diff chunks carry separate old and new line
ranges, paths and revision IDs. Diff chunks omit column fields because the
rendered prefixes shift source columns. Additions and deletions can have only
one side. A rename is represented as a removal and addition where each path
is independently eligible. Document IDs identify revision-specific slices.

The chunk UUID includes the revision and coordinates. Moving a slice or advancing
the snapshot can change that UUID even when its `content_sha256` is unchanged.
Stage 5 retains the new citation and checks the effective E5 input separately
before reusing a vector.

## Stage 2 local dense retrieval

Use the Stage 1 tokenizer files above and download the approved E5 assets once.
Only this setup step needs access to the model host. The loader verifies all nine
files against the pinned revision and loads safetensors locally with remote code
disabled. The default CPU build uses the pinned PyTorch CPU wheel.

```bash
revision=f52bf8ec8c7124536f0efb74aca902b2995e5bcd
rag/.venv/bin/hf download intfloat/e5-base-v2 \
  config.json modules.json 1_Pooling/config.json sentence_bert_config.json \
  special_tokens_map.json tokenizer.json tokenizer_config.json vocab.txt model.safetensors \
  --revision "$revision" --local-dir "rag/.models/e5-base-v2/$revision"
docker compose --profile rag up -d --no-deps qdrant
rag/.venv/bin/python -m rag status
rag/.venv/bin/python -m rag build --device cpu --batch-size 8
rag/.venv/bin/python -m rag search "Why does GET /orders return 422 for a large page size?" \
  --filter service=orders --filter source_type=code --top-k 3
```

Qdrant binds to `127.0.0.1:6333` and persists data in the Compose
`qdrant_data` volume. Only the HTTP port is published. Inference uses local files and the Qdrant client
connects only to loopback. Use `--model-dir` to select a different local directory
containing the same verified assets, or `--port` for another loopback port.
The installed PyTorch `2.11.0+cpu` wheel lacks CUDA support, even when WSL
can see the NVIDIA GPU. With a CUDA-capable PyTorch
installation, `--device cuda` or `--device cuda:N` checks device availability
before loading the model.

The embedding adapter applies `passage: ` and `query: ` before encoding and checks
the Stage 1 limits before inference. Empty and oversized inputs fail explicitly.
Each vector has 768 dimensions and unit length. The default search returns up to
20 LangChain documents. Each carries its original ID, text, citation metadata
and cosine score. Repeated `--filter` flags combine exact matches on
`source_type`, `service`, `path`, `revision`, `symbol`, `heading` or `incident_id`.
Scores rank candidates within a query and are not probabilities.

Both `DenseIndex.build(embeddings)` and `DenseIndex.search(query, embeddings=...,
top_k=20, filters={})` require the verified E5 adapter and matching token limits.
The retriever accepts the query text and uses this same path. Offline tests use
`E5Embeddings.for_testing` and `DenseIndex.for_testing` with a synthetic identity
and a separate collection name. The test index rejects real Qdrant clients.

The CLI and all retrievers' `invoke` and `ainvoke` calls disable automatic
LangSmith tracing before LangChain sets up callbacks. This is scoped to the
retriever call. Explicit or inherited callback handlers, an explicit LangChain
tracer, and enclosing chains can still observe inputs and results. Use only
trusted local callbacks and keep external tracing off in the surrounding application.

### Integrity and recovery

The collection `shira_dense_v1` stores the Stage 1 UUID as the point ID and
`chunk_id` in its payload. A build checks the collection owner, model revision,
snapshot, corpus fingerprint, vector settings and existing payloads. A changed
corpus, foreign point, conflicting payload or unrelated collection with the
same name causes an error. Stage 2 never deletes or replaces collections.

Run `rag/.venv/bin/python -m rag status` to inspect `missing_points`,
`invalid_points` and `complete`. Status and builds always scan all expected
points. Each vector must contain 768 finite numbers and have a Euclidean norm
within an absolute tolerance of 0.00001 of one, allowing float32 rounding.
The first search on an unverified index performs the same scan. For up to 30
seconds after successful verification, each search still checks collection
identity, the complete set of IDs and payloads, and the vectors returned by
Qdrant. It skips downloading the other vectors. A fresh CLI process has no
cached verification.

This assumes a single trusted local writer. An external vector-only change to
an unreturned point can go undetected until the next full scan. The checks
validate vector structure and the declared model identity. They cannot prove
that an otherwise valid vector came from the expected text. Re-embedding and
comparing vectors provides that additional check.

Ordinary `build` retries insert only missing points and stop on invalid
vectors. To repair, inspect status, stop other writers and explicitly run
`rag/.venv/bin/python -m rag build --repair-invalid`. The Python equivalent
is `index.build(embeddings, repair_invalid=True)`. The command rechecks ownership
and payload equality after inference, then updates only invalid vectors using
the point ID, chunk ID and content hash. It preserves payloads and valid
vectors, fills missing points, and verifies the result again. Do not use this
option to resolve conflicting payloads or ownership.

Status also reports HNSW settings and the server's indexed vector count.
The 125-point corpus is small enough for exact scanning. Approximate search
verification uses a separate synthetic fixture in Stage 6.

Run the complete suite after building the collection with the live service and model available.

```bash
SHIRA_RAG_INTEGRATION=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  rag/.venv/bin/python -m pytest -q rag/tests
pip --python rag/.venv/bin/python check
```

The integration test checks the approved payloads, vector norms, repeat builds,
metadata filtering, ranking limits and exact-search agreement for an unindexed
collection. It also checks that BM25 indexes the same approved corpus and
preserves the original citations. Without `SHIRA_RAG_INTEGRATION=1`, this
test is skipped.

## Stage 3 local BM25 retrieval

Install the updated `rag/requirements.txt` in the existing RAG environment.
BM25 uses `rank-bm25==0.2.2` and the two local Stage 1 tokenizer files for
chunking. It needs the Git repository and approved objects. It runs without
model weights, Docker or a Qdrant connection. The CLI builds an in-memory
index each time. For repeated searches, keep a Python index instance alive.

```bash
rag/.venv/bin/python -m rag search "GET /orders 422" --method bm25 --top-k 5
rag/.venv/bin/python -m rag search "reserve_stock" --method bm25 \
  --filter service=inventory --filter source_type=code --k1 1.5 --b 0.75
rag/.venv/bin/python -m rag search "Why does GET /orders return 422 when the page size is too large?" \
  --method compare --top-k 20
```

The default search method is `dense`. Comparison requires the Stage 2 setup
and checks that both indexes have the same snapshot and corpus fingerprint.
Each result includes the original UUID in `id`, the text in `page_content`,
and the citation fields and raw score in `metadata`. Comparison labels the
two lists `cosine` and `bm25`. Use ranks and shared IDs to compare them.
The raw scores have different scales.

### Lexical matching

Queries and documents use the same case folding and identifier splitting.
The tokenizer keeps each complete lexeme, then expands path segments,
dot-separated names, hyphens, underscores, camel case and acronym boundaries.
It retains numbers, including runs of three or more digits inside error names.
It removes punctuation around words and keeps common words. A lexeme contributes
at most 16 distinct forms, in encounter order. Repeated occurrences count toward
document term frequency. Each distinct query term contributes once.

| Input | Tokens |
| --- | --- |
| `GET /orders/{order_id}` | `get`, `/orders/{order_id}`, `orders`, `{order_id}`, `order_id`, `order`, `id` |
| `HTTPStatusCode 422` | `httpstatuscode`, `http`, `status`, `code`, `422` |
| `PAYMENTS_URL` | `payments_url`, `payments`, `url` |
| `httpx.AsyncClient` | `httpx.asyncclient`, `httpx`, `asyncclient`, `async`, `client` |
| `apps/orders/app/main.py` | `apps/orders/app/main.py`, `apps`, `orders`, `app`, `main.py`, `main`, `py` |

For each chunk, the index adds terms from its approved path, service, symbol
and heading once if absent from the body. This makes filenames searchable
while preserving the original text. Exact filters use the same seven fields
as dense search and combine with AND. BM25Okapi calculates document frequency
and average length across the whole corpus. Filters restrict eligible documents
before Top-K, so a document keeps its score across filters. The defaults are
20 candidates, `k1=1.5` and `b=0.75`. The supported range for `b` is [0, 1].

The inclusive range for `k1` is `2^-52` through `2^53 - 1`
(`2.220446049250313e-16` through `9007199254740991`). BM25Okapi multiplies
term frequency by `k1 + 1`. The lower bound is the binary64 spacing at 1.
The upper bound is the largest integer for which adding 1 still advances
the value by exactly one. These limits keep both contributions distinguishable
and leave room for multiplication. Even a 64-bit Python sequence's maximum
term count multiplied by `k1 + 1` stays below `2^116`, far below binary64 overflow.
Invalid parameters fail before indexing. A NaN or infinite score anywhere
in the score array aborts the query before ranking. The CLI rejects non-finite
JSON values and prints no partial results.

A candidate must share at least one term with the query. Common terms can
score zero or below zero under BM25Okapi's IDF calculation. These matches
remain eligible. Ties resolve by ascending UUID. Empty, unmatched and
fully filtered queries return an empty list in Python. The CLI rejects
blank queries. An exact identifier can still rank below a document with
multiple constituent matches.

```python
from pathlib import Path
from rag.bm25 import BM25Index
from rag.budget import TokenBudget
from rag.retriever import BM25Retriever
from rag.sources import GitCorpus

corpus = GitCorpus(Path.cwd())
tokenizers = corpus.root / "rag/.tokenizers"
budget = TokenBudget.from_files(tokenizers / "e5.json", tokenizers / "minilm.json")
index = BM25Index(corpus, budget)
retriever = BM25Retriever(index=index, filters={"service": "inventory"})
documents = retriever.invoke("reserve_stock")
```

Rebuild the sparse index after approving a new snapshot or changing chunk
limits. See the [development comparisons](../PROGRESS.md#rag-stage-3) for
rank, overlap and latency measurements.

## Stage 4 hybrid retrieval

Hybrid search uses the same approved corpus, tokenizer files, local E5 weights
and running Qdrant service as dense search. It builds BM25 in memory. The
default `search` still uses dense retrieval. `--method compare` still returns
the dense and BM25 lists. The three new methods use the same query and exact
metadata filters on both branches.

```bash
rag/.venv/bin/python -m rag search "GET /orders 422" --method hybrid
rag/.venv/bin/python -m rag search "GET /orders 422" --method rerank \
  --filter service=orders --filter source_type=code
rag/.venv/bin/python -m rag search "GET /orders 422" --method compare-all \
  --candidate-k 20 --rrf-k 60 --rerank-k 30 --top-k 5 --rerank-batch-size 8
```

Each branch returns up to `--candidate-k` results, default 20. The retriever
checks the snapshot and corpus fingerprint before searching. It merges by
original UUID and rejects duplicate IDs within a branch or conflicting text
or citations across branches. A document present in only one branch remains
eligible. Two empty branches return an empty list without loading MiniLM.

Reciprocal rank fusion uses `RRF(d) = sum(1 / (k + rank(d)))` over branches
containing the document. Ranks start at one. The default `--rrf-k 60` gives
the first result in a single branch a contribution of `1/61`. The constant
must be a positive integer below `2^53`. Larger values reduce the influence
of rank differences. The raw cosine and BM25 scores remain diagnostic fields.
RRF sorts by the exact rational sum. The displayed `rrf_score` retains
the original floating-point sum for JSON, so distinct ranks can display
the same score at extreme constants. Use `rrf_rank` for the actual order.
Reranking sorts by descending logit. Both methods break exact ties by
ascending UUID. Non-finite or unrepresentable component scores raise
`ValueError`.

`--method hybrid` returns up to `--top-k` fused results, default five, without
loading MiniLM. `--method rerank` scores the first `--rerank-k` fused results,
default 30, and returns up to five by default. Limits and batch sizes must
be positive integers. Final Top-K cannot exceed twice the branch limit,
and the reranking limit must cover final Top-K when reranking is enabled.
The actual union may be smaller if branches overlap or filters exclude hits.
`compare-all` runs each branch once and reports both candidate lists, the
final RRF and reranked lists, and the fused and reranked candidate counts.
The standalone dense and BM25 defaults remain 20 results.

Each result retains its original `id`, `page_content` and citation metadata.
Hybrid metadata includes `dense_rank`, `dense_score`, `bm25_rank`, `bm25_score`,
`rrf_rank` and `rrf_score`. An absent branch has null rank and score. The
active `score` is the RRF value or the raw MiniLM logit, also recorded as
`rerank_score` for reranked results. Logits can be negative. Compare ranks
within a query. Each method has its own score scale.

### Local MiniLM setup

The approved [MS MARCO MiniLM-L6-v2 model](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2)
uses the Apache 2.0 license. Its six-layer English cross-encoder scores each
query and passage jointly. The 90.9 MB weights run on CPU with the existing
Transformers and PyTorch pins. Download only the two required assets once.
The verified Stage 1 MiniLM tokenizer supplies the pair encoding.

```bash
revision=233902d25c440f23af6f7d6e94d2946bac0bee0a
rag/.venv/bin/hf download cross-encoder/ms-marco-MiniLM-L6-v2 \
  config.json model.safetensors --revision "$revision" \
  --local-dir "rag/.models/ms-marco-MiniLM-L6-v2/$revision"
```

Use `--reranker-dir` for another local directory with the same assets.
The loader verifies both SHA-256 hashes and caches the model by resolved
directory on the first nonempty reranking request. Concurrent requests for
the same directory share one initialization. Different directories can load
independently. Only successful loads enter the four-entry cache. A failed
load releases the lock and can be retried. A new CLI process starts with
an empty cache. Inference runs in evaluation and inference mode, with
eight pairs per batch by default. The query and original chunk text use BERT
pair separators and segment IDs. Each pair must fit the configured query and
combined budgets, at most 512 tokens including special tokens. Batches pad
only to the longest pair. Oversized pairs, missing or mismatched assets,
inference failures, invalid scores and inconsistent snapshots fail the
request. The CLI emits strict JSON on success and an error on failure.

For repeated Python searches, reuse the existing indexes and embedding adapter.
Omit `reranker` for RRF alone. Both `invoke` and `ainvoke` use the local tracing
guard described above.

`HybridRetriever` freezes its configuration fields and validates limits,
filters and model settings at execution, including after `model_copy`.
`compare(query)` returns the query, corpus identity, both branches, the
fused union and final results from one operation. It checks identity before
retrieval, before selection and before returning. Selection is internal.
To change the query, call the retriever again with the new text.

```python
from rag.hybrid import HybridRetriever
from rag.reranker import MODEL_DIR as RERANKER_DIR, MiniLMReranker

hybrid = HybridRetriever(
    dense_index=dense_index, sparse_index=sparse_index, embeddings=embeddings,
    reranker=MiniLMReranker(budget, corpus.root / RERANKER_DIR),
)
documents = hybrid.invoke("GET /orders 422")
```

The Stage 2 live test command also runs the Stage 4 integration test when
both models are available. See [Stage 4 diagnostics](../PROGRESS.md#rag-stage-4)
for measured CPU latency, memory and ranking changes.

## Stage 5 incremental indexing

Use the existing CPU environment, local assets and running Qdrant profile.
Inspect the approved policy first. Each update reads the exact Git objects in
that policy. A working-tree edit or new commit grants no source approval.

```bash
python -m rag --show-policy
python -m rag generation-status
python -m rag update --adopt
python -m rag update
python -m rag search "GET /orders 422" --method rerank
python -m rag rebuild
python -m rag rollback GENERATION_ID
python -m rag cleanup ABANDONED_ID
```

Choose one initial command. `update --adopt` copies verified vectors from
`shira_dense_v1` into a new collection when the approval, model, payloads
and inventory match. Adoption also checks the audited Stage 4 SHA-256 over
sorted point IDs, payloads and vectors. A mismatch stops adoption before any
write. Plain `update` starts with fresh embeddings if there is no
active generation. `rebuild` always computes one embedding per distinct input.
Use it if the active vectors fail verification. `build` and `status` still
address the legacy collection. Searches use the active generation when present.

The ignored `data/rag/` directory holds the writer lock, one versioned JSON
manifest per generation and `active.json`. The pointer lists published UUIDs
and the SHA-256 of each manifest. A checksum protects the pointer against
accidental edits, including loss of retained generation IDs. A manifest records the approved snapshot,
blobs, paths and ranges, history approvals, exclusion fingerprint, chunk IDs,
content hashes, citations, effective input hashes, model contract, tokenizer
and chunk limits, lexical defaults, collection metadata, expected count and
stored vector digest. It contains no chunk bodies, model weights or held-out
terms. BM25 is rebuilt in memory from the same approved payloads. Query-time
ranking options remain configurable. Supply the generation's token limits for
search if they differ from the defaults.

Updates report `unchanged`, `added`, `modified`, `metadata_only` and `deleted`.
Matching uses UUID, then exact input hash, then logical location. `moved` is a
subset of metadata-only changes. With identical text in several locations,
the pairing is deterministic and describes a best-effort move. Reuse depends
on the SHA-256 of the exact `passage: ` input and matching model, tokenizer,
normalization, dimension and embedding budget. `embedded` counts unique inputs
sent to E5. `reused` includes repeated inputs within the new generation.
A verified no-change update writes no points or new generation.

Use `generation-status` to check the active collection and list published and
abandoned IDs. Rollback rechecks the target's Git objects, exclusions,
configuration, payloads and vectors before switching the pointer. Cleanup
accepts only an unpublished ID with a matching staging record, ownership and
payloads. Published generations remain available to readers and for rollback.
Keep their Git objects, manifests and collections together.

Python callers can use `GenerationStore(client, corpus, budget).pin()` once per
request and pass its `dense` and `sparse` indexes to `HybridRetriever`. Reuse
that pin through reranking. A new pin verifies the full vector digest and
reconstructs BM25. Dense search reuses that verification within the existing
30-second window, still checking all payloads and returned vectors. After
expiry it rechecks the digest. Sparse-only search reads the same approved snapshot without
opening Qdrant or loading E5. A long-lived pin continues to use its original
generation. Use a trusted local WSL filesystem with working `flock` and
atomic rename. All writers must share the same directory and Qdrant instance.
External collection edits, multi-host coordination and power-loss recovery
are outside these guarantees.

The live tests verify the adoption fingerprint without copying the original
collection. Only synthetic fixtures create and remove isolated collections.

## Stage 6 retrieval evaluation

Run these commands from the repository root with the dedicated environment,
the existing local model files and the original Qdrant collection available.
Run one experiment at a time for latency measurements.

```bash
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
rag/.venv/bin/python -B -m rag.evaluate validate
rag/.venv/bin/python -B -m rag.evaluate run --split all --repeats 3
rag/.venv/bin/python -B -m rag.evaluate pin
rag/.venv/bin/python -B -m rag.evaluate ann
```

Use `--split development` or `--split held-out` to run a single split.
Each command writes its latest JSON report under ignored `data/rag-evaluation/`
except `validate`, which checks the dataset offline. The report includes
configuration, software, hardware, Git HEAD, candidate and final UUIDs,
per-query metrics, raw timing samples and aggregate tables. The normal run
checks the audited legacy fingerprint before and after retrieval. It uses
the frozen Git snapshot and never publishes a generation.

### Judgments

`rag/evaluation/v1.jsonl` contains source-grounded, model-assisted judgments
pending independent human review. Its SHA-256 is
`68fdea2f50d0a5f1f12783668872b1ae4e4b1f32deb218cb6f106016ecdc6c1c`.
The evaluator checks the exact dataset hash, the 125-document corpus hash,
unique IDs and normalized query text, split counts, answerability, UUIDs
and citations. Each positive maps a UUID to its path, revision and inclusive
lines. Diffs show both revisions and ranges. A missing side uses `---`.
The benchmark is outside the allowlist and contains no incident labels.

| Category | Development | Held-out |
| --- | ---: | ---: |
| Lexical | 4 | 6 |
| Semantic | 3 | 7 |
| API | 3 | 7 |
| Configuration | 3 | 7 |
| Git history | 3 | 7 |
| Multi-evidence | 2 | 3 |
| Unanswerable | 2 | 3 |

All nine prior diagnostics are in development. The judgments were prepared
from the approved chunks before scoring. A positive contains direct evidence
for at least one requested fact or a necessary step in a multi-part answer.
An identifier mention, import or heading alone is insufficient. Historical
hunks can count when they show the same behavior. Questions about a specific
change require evidence from that revision. A single query can have several
positives, including overlapping historical and current evidence. The split
separates questions, with shared source material across splits. Reviewers
should inspect both the positives and omitted evidence before treating these
labels as definitive. A revised judgment set requires a new version.

The final review identified one omitted development judgment. The
`lexical-02` query for `PAYMENTS_URL` also has direct evidence in
`36b61da6-02fe-5c86-9a05-aad2d2c20676`, the Gateway diff at `b81bcad`
with old lines 3–8 and new lines 3–22. The unchanged definition appears
in its context. V1 retains the original nine positives and published
measurements. Correcting that judgment requires a new benchmark version.
The tracked labels can be read through Code and Git MCP unless those
tools enforce the same exclusions before held-out investigations.

### Metrics and timing

Use the first occurrence of each UUID. At K = 1, 3 and 5, precision divides
the number of positives returned by K even for a short list. Recall divides
that count by all judged positives. Hit rate is one if any positive appears,
otherwise zero. MRR@5 averages the reciprocal rank of the first positive in
the first five, using zero for a miss. Macro averages weight each answerable
question equally within its split or category. The five unanswerable questions
have separate return counts. Retrieval has no abstention rule.

Candidate recall uses the actual BM25 or dense list of up to 20, the entire
deduplicated RRF union, or the first 30 fused candidates for MiniLM. Each
method returns up to five final results. All four use the same unfiltered
corpus and default settings. The evaluator checks both hybrid paths against
the standalone branches and the pre-reranking order. It compares UUIDs,
with raw scores used only within their own retrieval methods.

Cold timings cover tokenizer loading, dense setup, inventory verification,
BM25 construction and model initialization in a fresh process. Disk caches
can be warm. BM25 setup includes Git loading and chunking. The preloaded
measurement times just construction from the approved payload map. Two
development queries warm all four methods. The benchmark then rotates method
order deterministically for each query and repetition. End-to-end timing
includes production retrieval, integrity checks and selection, excluding
report assembly and JSON output. MiniLM stage timers are nested. The dense
branch includes query embedding. Each repetition must reproduce the rankings.
P50 is the median and P95 uses linear interpolation.

### Isolated experiments

The `pin` and `ann` commands require Docker and the locally cached, pinned
Qdrant image. Each launches a separate container with temporary storage,
a dynamic loopback port, four CPUs and a 2 GiB memory limit. Cleanup removes
only that container and its anonymous storage. The pin experiment builds
fresh embeddings in an isolated generation, warms once and times ten full
pins, inventory checks and sparse-only pins. This measures reconstruction
and integrity overhead separately from steady-state retrieval.

The pin report records the disposable generation's own vector fingerprint.
The original report's `collection_fingerprint` referred to the legacy
reference collection. The ANN experiment generates 20,000 independent 768-dimensional float32
Gaussian vectors and 100 independent queries with NumPy seed 20261225.
All are normalized and checked. It uses cosine, m=16, ef_construct=100
and search ef=100. It disables indexing during upload, then restores the
10,000 KiB indexing threshold to avoid a small unindexed tail. It waits
for all vectors to be indexed and checks the
full-scan threshold. Five query pairs warm the server. The 100 timed pairs
alternate exact and approximate order, with no payloads or filters.
Recall@K measures overlap with the exact top K divided by K. The experiment
requires segment telemetry showing HNSW and exact searches and zero plain
scans. Random high-dimensional vectors have different geometry from E5.
RRF without reranking is the recommended candidate default for future
Investigation Agent integration, subject to incident-level evaluation.
MiniLM remains optional. See the [measured results](../PROGRESS.md#rag-stage-6).
