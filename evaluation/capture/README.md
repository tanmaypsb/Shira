# B2 isolated incident capture

B2 captures observable behavior for a disposable Gateway → Orders workload.
The engineering cases are healthy traffic, forced HTTP 500 and a 500 ms
pre-handler delay. The latter two establish symptom visibility only. No
pilot split, scoring, diagnosis, LLM call or RAG indexing is performed.

## Offline checks

Run from the repository root in the existing agent environment.

```bash
agent/.venv/bin/python -B -m pytest -q -p no:cacheprovider evaluation/capture/tests/test_capture.py
agent/.venv/bin/python -B -m pytest -q -p no:cacheprovider agent/tests
pip --python agent/.venv/bin/python check
```

The offline fixture denies Docker calls, socket connections and DNS. The
lifecycle uses synthetic responses, controllable failures and temporary
directories. The Linux x86-64 Landlock test restricts a child process to
reading one export. It checks that the child cannot open private records or
write the export. It does not establish Docker or network isolation.

## Prerequisites for explicitly authorized live verification

Use a dedicated, independently attested rootless Linux Docker engine.
The WSL lab uses a separate rootless engine and the Docker Desktop CLI
and Compose plugin. Never point the capture runner at the Desktop socket.
After a WSL restart, check that the CLI, Compose plugin and Desktop socket
are available, then restart the private transient service and reverify
the lab identity. The following prerequisites must
be independently verified before running live cases.

- A separately provisioned engine with its own storage and no production
  telemetry collectors, a named `shira-lab-…` context and a user-owned
  Unix socket under `/run/user/<uid>/`. The parent must be private.
  Obtain the lab and production IDs from a trusted operator. The runtime
  checks the context endpoint, socket inode, rootless mode and lab ID.
  The supplied production ID is an operator attestation. B2 does not query
  the production daemon. Unset Docker host, context and config overrides.
- Preload reviewed PostgreSQL 17, Tempo 2.9, Orders and Gateway images in
  that engine. Use the existing Dockerfiles and record the actual image IDs.
  The runner does not build, pull or install anything. Use the same immutable
  images for repeatability. The helper uses the Gateway image's Python.
- Supply a private JSON file outside the checkout with keys `context`,
  `engine_id`, `production_id` and `images`. The last is an object with
  `postgres`, `tempo`, `orders` and `gateway` keys containing bare 64-digit
  lowercase hexadecimal image IDs. Keep credentials outside this file.
- Provide an evaluator-owned 0700 directory under the Linux home directory
  or /tmp, outside the repository. Use a private, trusted evaluator
  account. An unprivileged Bubblewrap reader must successfully isolate
  user, PID and network namespaces and mount only the selected handoff
  read-only along with the system runtime. A failed probe blocks live
  execution. Separate files or permissions under one unrestricted account
  do not provide investigator isolation.

The standalone Compose file uses JSON syntax accepted by Compose. B2
checks its hash, the fully rendered model and container configuration.
There are no host ports, named volumes or Docker socket mounts. PostgreSQL
and Tempo each have a 256 MiB tmpfs limit. The only host binds are the
read-only Tempo configuration and client script. The runner supplies a
fresh disposable database password through a restricted subprocess
environment. It records explicit project and resource identities before
startup. Each incident uses a fresh internal network and one Orders worker.

The following commands are for an approved, verified lab only. The
integration tests require explicit opt-in and a private configuration
and root. They exercise repeated healthy and forced-500 captures, one
latency case, stale trace replay, failure after activation, missing and
unavailable Tempo data, and reconciliation of an interrupted activation.

```bash
agent/.venv/bin/python -B -m evaluation.capture.run --live --lab "$LAB_JSON" --root "$LAB_ROOT" --scenario healthy
SHIRA_B2_LIVE=1 SHIRA_B2_LAB="$LAB_JSON" SHIRA_B2_ROOT="$LAB_ROOT" \
  agent/.venv/bin/python -B -m pytest -q -p no:cacheprovider evaluation/capture/tests/test_capture_integration.py
```

## Capture and recovery

Readiness has a 90-second budget. It verifies database startup, health,
an inactive controller, three successful preflight requests per service,
metric baselines, access logs and a complete canary trace. The measured
window covers health and counter snapshots around ten sequential Gateway
GET /orders requests. It is bounded to 60 seconds and validated against
the B1 incident contract. Each request has a fresh trace context. Delayed
trace collection has 30 seconds. Span starts must fall inside the matching
request. Server finalization may extend past the last response byte only
within the measured gap before the next request or incident end. When
HTTPX closes its span at the response headers before Orders sends the
body, the parser requires correlated ASGI dispatch events and matching
statuses on both servers. UTC bounds govern evidence timestamps. The
client's monotonic duration must fit inside the host's monotonic command
interval. Timeouts use monotonic deadlines.
Each response is bounded to 1 MiB, with a 10 MiB raw capture budget and
100 records per source. Oversized or inconsistent records are rejected.

Activation intent is journaled before the control call. Recovery checks
the controller even after a lost acknowledgement, disables only the matching
fault and verifies three successful requests each through Orders and Gateway.
The recovery budget is 30 seconds. The permitted median is the measured
preflight median plus half that median, with the allowance bounded to
50–150 ms for scheduling jitter. The live acceptance cases passed these
provisional tolerances. Each new workload requires its own preflight.

Complete exports require both service health observations, counter
deltas for ten requests, ten matching access records per service, and
ten correlated Gateway and Orders server-span pairs. Missing, empty,
unavailable, rejected and failed observations cannot be converted into
healthy measurements. A failure quarantines the case. The runner verifies
ownership and removes only the exact containers and internal network. It
does not prune the engine. A failed cleanup must be reconciled by the
evaluator using the recorded case ID.

```bash
agent/.venv/bin/python -B -m evaluation.capture.run --live --lab "$LAB_JSON" --root "$LAB_ROOT" --reconcile "$INCIDENT_ID"
```

Reconciliation checks engine and resource ownership. When the complete
owned stack is still running it attempts controller reconciliation and
recovery. It never restarts services or publishes an interrupted case.
If the helper is unavailable, removal of the isolated stack is distinct
from verified recovery. A missing or conflicting ownership record requires
manual inspection by the lab operator.

## Evidence custody and fidelity

The evaluator keeps truth, raw responses, the request ledger, provenance
mappings and the manifest under `private/<incident_id>/`. Only the
allowlisted export under `exports/<incident_id>.json` is eligible for
handoff. Require a complete manifest and matching SHA-256 before release.
No scenario names, control responses, arbitrary text, HTTP bodies, headers,
SQL, raw trace IDs or private paths enter the export. The intended
investigator must receive a single read-only file through an isolated
process with no Docker socket, private storage, control routes or general
repository access. The reader probe is an acceptance check, not a future
investigator launcher.

| Direct capture | Existing MCP difference |
| --- | --- |
| Direct health status | Health MCP uses fixed localhost origins and can return response bodies. |
| Per-route metric counter snapshots | Metrics MCP queries five-minute service aggregates in Prometheus. |
| Owned container access records | Logs MCP queries selected Loki error patterns with relative lookbacks. |
| Isolated Tempo lookup by generated trace ID | Traces MCP searches by service and then retrieves batches by ID. |
| Private request ledger | Verification evidence only, outside the investigator's allowed sources. |

B2 retains direct backend identities. B3 owns trusted normalization,
dispatch authorization and B1 disclosure. **Before B5**, verify MCP
evidence parity against the same isolated workload, including origin,
route, status, time boundaries, aggregation, missing-source behavior and
trace linkage. Resolve differences or explicitly revise the pilot's
permitted evidence. Never silently substitute evaluator measurements for
MCP observations. The live forced-500 cases produced route-labelled counters
and complete trace pairs. Missing labels or incomplete traces still fail
the completeness checks.
