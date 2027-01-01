# Shira V2 · Application registry and investigation

The V2 backend runs from the Shira checkout using the existing agent environment
(Python 3.12, Pydantic and HTTPX). It reads a local project and its configured
sources. It requires no service stack, provider key, model weights or V1 corpus.
Run the commands from the Shira checkout with a trusted local account.

## Onboard a project

Set `PROJECT` to an absolute, canonical project directory. Discovery recognizes
Python manifests (`pyproject.toml`, `requirements.txt`, `setup.cfg`, `setup.py`)
and Node.js `package.json`. It skips hidden and dependency directories. It
never runs application code or infers which endpoints are safe to contact.

```bash
shira() { agent/.venv/bin/python -B -m shira "$@"; }
shira discover "$PROJECT"
```

Registration is an explicit operator decision. This example assumes a Python
service at the project root and a local HTTP endpoint. Replace the endpoint
with the actual read-only health URL. For Node.js use `"language":"node"`.
Use the discovered relative directory for a service in a monorepo.

```bash
python3 - "$PROJECT" <<'PY' | shira register
import json, sys
print(json.dumps({
    "name": "catalog", "root": sys.argv[1],
    "services": [{"name": "api", "language": "python", "directory": ".",
                  "integrations": [{"adapter": "http", "url": "http://127.0.0.1:8080/status"},
                                   {"adapter": "code"}, {"adapter": "git"}]}]
}))
PY
shira list
```

Set `APP` to the returned ID. Registration checks configuration and project
identity. Validation probes each configured integration. Investigation returns
a report with a fresh incident ID, bounded window and evidence references.

```bash
shira validate "$APP" api
shira investigate "$APP" api --seconds 60
```

A stopped runtime or HTTP error supports a symptom. Other results are
inconclusive. A successful probe alone cannot establish overall health.
Evidence records distinguish observed, empty, unavailable, rejected and
timeout results. Live probes describe the observation time. The 1–900 second
lookback applies to historical telemetry. Stage 1 uses deterministic reporting
and leaves the cause unknown.

## Integration settings

| Adapter | Settings in addition to `adapter` | Observation |
| --- | --- | --- |
| `http` | `url` with explicit loopback port and path | HTTP status |
| `prometheus` | `url` origin and `label` for one job | Single in-window `up` sample |
| `loki` | `url` origin and `label` for service | Up to 50 matching entries |
| `tempo` | `url` origin and `label` for root service | Up to 20 matching traces |
| `local_logs` | `file` relative to service directory | Count in the last 200 lines of a bounded tail with ISO timestamps |
| `process` | `pid` and Linux `start_ticks` from field 22 of proc stat | Same-user process in service directory |
| `docker` | Full 64-character `container` ID | State from local Engine inspection |
| `code` | None | Source file count |
| `git` | None | Local repository HEAD |

HTTP integrations accept only `http` or `https` with `127.0.0.1` or `[::1]`
and an explicit port. The endpoint must be reachable from the backend's
network namespace. Hostnames (including `localhost`), remote addresses,
embedded credentials, query strings and fragments are rejected. Health
requires a fixed path. Telemetry integrations accept an origin only and build
their own queries from the configured label. A loopback address establishes
where the request goes. The operator must verify which local service owns
that port and whether the label uniquely identifies it. The optional
`token_env` names a dedicated `SHIRA_SOURCE_*_TOKEN` environment variable.
Only its name is stored. The host resolves its value for the configured request.
Redirects, proxy discovery and automatic retries are disabled. Docker access
requires a trusted local socket. The adapter only implements inspection.

The private SQLite registry defaults to `~/.local/state/shira-v2`. Use
`--state` before the command to select a separate absolute directory.
To update a registration, supply the full configuration to
`shira register --replace "$APP"`. A new revision invalidates existing
MCP bindings and selects fresh retrieval storage. Only validated registrations
are cached (32 entries). Observations and credentials are read afresh.

## Scoped MCP

Use the existing MCP environment with the checkout on its import path.
Each process exposes one read tool bound to a single service and revision.

```bash
mcp-servers/health/.venv/bin/python -B -m shira.mcp health --application "$APP" --service api
```

Choose `health`, `metrics`, `logs`, `traces`, `code` or `git` according to the
registered sources. The corresponding existing server script also accepts
`--application` and `--service` with the checkout on `PYTHONPATH`. The V1
fixture launches use their original no-argument entrypoints. V2 MCP tools
expose typed observations without raw logs, source text, shell commands
or configurable query strings. The backend is a trusted host process.

## Approved retrieval storage

An operator can index reviewed source files by exact SHA-256. The approval
is a JSON object with a `files` array of `path` and `sha256` pairs. Paths are
relative to the selected service. Review the content and digest independently
before indexing. The existing secret and evaluation marker checks supplement
that review. Indexing replaces only the selected service's approved chunks.

```bash
shira index "$APP" api < approved-files.json
shira search "$APP" api 'request handler'
```

Each application revision has its own private SQLite FTS5 database. Search
returns up to five excerpts with `ctx_` citations for the local operator.
Context stays outside incident evidence and model requests. V1 hybrid
retrieval and recovery remain specific to the published fixture workflow.

### Relationship to Qdrant hybrid retrieval

Stage 1 FTS5 supports local lexical search over explicitly approved files.
It has its own ranking, chunk boundaries and citations. It does not write to
Qdrant or supply candidates to the existing hybrid retriever.

For application-specific hybrid retrieval, the registry can identify the
application, revision and service whose reviewed corpus is eligible. A future
integration needs a separate approval binding from that scope to an immutable
source revision, a generation manifest and a dedicated Qdrant collection.
It must verify those bindings before lookup and reject stale revisions.
The existing [generation store](../rag/generations.py) supplies the matching
dense and BM25 indexes. The [hybrid retriever](../rag/hybrid.py) checks that
both belong to the same generation and fuses their rankings with reciprocal
rank fusion. The host must retain the existing vector checks before and after
search and review any context before disclosure. The V1 operational selector
is specific to its approved corpus. A SQLite excerpt or citation alone cannot
authorize disclosure or establish an incident cause.

## Verification scope

Run the offline checks from the repository root using the existing MCP
environment with pytest installed:

```bash
env -u GROQ_API_KEY mcp-servers/health/.venv/bin/python -B -m pytest -q -p no:cacheprovider shira/tests
```

The isolated integration check ran disposable Python and Node.js HTTP
processes, local log files, real Git repositories, SQLite and six MCP stdio
sessions. The network namespace had only loopback. Prometheus, Loki and Tempo
used simulated HTTP responses. Docker inspection used a simulated Engine
response over a disposable Unix socket. No real Docker Engine, Qdrant server
or model provider participated. The host's Docker inventory was unavailable
and a listener remained on port 5432. The isolated check establishes
independence from the demo, while the host's full service state is unknown.
