# Shira RAG Stage 1

This package loads approved Git objects and returns citation-ready LangChain
documents. The command-line entry point prints counts and exclusion reasons. Stage 1 does not
persist an index or load model weights.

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
uv pip install --only-binary :all: --python rag/.venv/bin/python -r rag/requirements-dev.txt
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
`TokenLimits`. `TokenBudget.fits_pair` checks actual query-passage pairs for the
future retrieval stage. The splitter probes at most 4,096 characters at a time
to bound work on oversized lines.

## Citations

File chunks retain exact source slices, with 1-based inclusive line and
character columns at the pinned revision. Commit message chunks cite Git
message lines and the commit ID. Diff chunks carry separate old and new line
ranges, paths and revision IDs. Diff chunks omit column fields because the
rendered prefixes shift source columns. Additions and deletions can have only
one side. A rename is represented as a removal and addition where each path
is independently eligible. Document IDs identify revision-specific slices.

For future incremental indexing, use `(repo_id, source_type, path)` as the logical
file identity, adding `incident_id` for reports and the commit ID for historical
sources. Track the approved blob and chunker version for each source. The chunk
UUID includes the revision and coordinates, so moving a slice or advancing the
snapshot changes its citation ID. Use the SHA-256 of the final rendered embedding
input plus model revision and preprocessing version for vector reuse. The existing
`content_sha256` covers the original chunk text. A future manifest must replace
obsolete citation IDs and remove deleted sources from both indexes.
