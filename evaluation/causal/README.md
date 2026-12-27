# B6 causal checks v1

These are two isolated engineering checks. Each uses a fresh UUID4, one measured
Gateway request and an Orders diagnosis. The checks use no model, pilot case
or production service. A passing offline suite establishes contract and
simulated lifecycle behavior. Runtime acceptance requires separate authorization
for each live command.

## Offline verification

From the repository root, with the existing agent environment and Bubblewrap
user namespaces enabled, run

```bash
agent/.venv/bin/python -B -m pytest -q -p no:cacheprovider --tb=short agent/tests evaluation/capture/tests/test_capture.py evaluation/baseline/tests evaluation/causal/tests
pip --disable-pip-version-check --no-cache-dir --python agent/.venv/bin/python check
```

## Before either live command

Follow the private engine and custody prerequisites in
[B2](../capture/README.md) and the scoped MCP worker setup in
[B5](../baseline/README.md). Use a trusted, exclusive rootless lab daemon
with the preloaded B2 images, local Docker builder, Compose plugin and the
attested lab JSON. Verify the private data root and distinct Desktop socket
before starting. Leave Docker environment overrides unset. The Orders base
needs a local unqualified repository tag that resolves to the attested image
ID. The builder must resolve that tag locally. Stop if any requirement fails.

Set `LAB_JSON` to the absolute path of the private attestation. Set `B6_ROOT`
to an existing evaluator-owned 0700 directory outside the repository, under
the Linux home directory or /tmp. Use a new directory for B6. The runner
uses an explicit verified socket and a fresh internal network. It has no
host ports, Docker socket mounts, named volumes or external collectors.
The existing Tempo and capture containers are part of the ownership record.
Prometheus and Loki are unnecessary for these two checks.

## Commands for separately authorized runs

**Healthy reference only**

```bash
agent/.venv/bin/python -B -m evaluation.causal --live --lab "$LAB_JSON" --root "$B6_ROOT" --healthy-only
```

This mode forbids an activation lease. It verifies the reference twice and
checks the isolated projection. A successful journal ends in
`reference_verified` with no incident export or evaluator diagnosis.

**PostgreSQL unavailability**

```bash
agent/.venv/bin/python -B -m evaluation.causal --live --lab "$LAB_JSON" --root "$B6_ROOT" --scenario database
```

Require an empty Orders table, database reachability and successful direct
and Gateway requests. Stop only the owned PostgreSQL container. Check
unavailability independently from the capture helper. A real checkout failure
must propagate as HTTP 500. Restart PostgreSQL, wait for network readiness
and restart the reference Orders container to initialize the schema. Check
the equivalent empty dataset and successful traffic. PostgreSQL uses
disposable tmpfs storage. Recovery does not preserve data.

**Orders serialization**

```bash
agent/.venv/bin/python -B -m evaluation.causal --live --lab "$LAB_JSON" --root "$B6_ROOT" --scenario serialization
```

Insert one fixed synthetic order after verifying an empty table. Check the
exact row and successful reference serialization through both routes. Stop
the reference, start the private variant on the same Orders alias, then
verify the same row. The readiness probe checks the owned process, the
network alias and the expected Orders health response. It polls transient
failures while reserving 25 seconds of the original 45-second lease for
the workload. Terminal failures stop the workload. Startup diagnostics
and bounded failure logs stay private. A successful database read must precede an exception
and HTTP 500. Stop the variant, restore the reference and verify the row
and healthy requests again.

The reviewed source starts from the pinned Orders file. Both private layers
use the same checkout, read and serialization instrumentation. The sole
variant change replaces `record.quantity * record.unit_price` with
`record.quantity * record.missing_price`. The patch digest covers both lines
in that order with LF terminators. The build context contains only the two
Python files and a Dockerfile. The journal records the base, derived image
IDs, pinned source digests and patch digest.

## Acceptance and failure handling

Each run uses one Gateway, one active Orders worker, PostgreSQL, Tempo and
the capture helper. Serialization adds one alternate container. PostgreSQL
and Tempo each have a 256 MiB tmpfs limit. Allow about one to four minutes
per run with preloaded images. This is a planning estimate. The preparation,
activation, recovery and cleanup budgets are 90, 45, 30 and 45 seconds.
The host creates a single-use, in-memory authorization for the measured
Gateway request. It binds its UUID4, private receipt, observation window,
lab identity, socket, resource IDs and pinned mounts. The journal records
the registration for audit only. The scoped Traces MCP lookup has at most
four reads within 20 seconds and the enclosing phase deadline. The fault
lookup runs before recovery, within the activation lease. Requests without
a trusted receipt retain scoped discovery with at most ten searches and
four reads under the shared 20-second limit. The lookup must establish
the complete HTTP chain, operation and peers before evidence is eligible.
Search and lookup durations are recorded separately. Docker retrieval
uses padded second boundaries. Only an access line for the matching
server peer, route and status within the measured request and its bounded
500 ms tail is eligible. Missing logs can be polled for up to six seconds.

The measured request must have a matching Gateway server, Gateway HTTP client
and Orders server trace chain, plus exactly one 500 access line per service.
The Orders access line supplies the parent HTTP status. An operation carries
an outcome and null HTTP status. The structured Orders log must match the
trace and operation span IDs and fall inside the span. The cloud projection
uses only typed facts, opaque IDs, a local group and relative times. Raw
telemetry, source digests, evaluator truth and intervention records stay local.
The log and span are separate records from the same instrumented operation.
They corroborate the operation class, while database reachability and image
identity remain evaluator-only checks.

## Engineering results and scope

The two live fault cases passed with the same HTTP 500 symptom. In the
database case, the checkout failed after the owned PostgreSQL stop.
In the serialization case, checkout and read succeeded before the
application exception. The validator accepted the two corresponding causal
diagnoses and rejected database attribution for the serialization case.
The evaluation binds the expected outcome to the exact evidence digest.

The PostgreSQL run used the earlier implementation with incident-bound
authorization. The serialization run added bounded startup checks.
Publication review tightened the HTTP and operation checks and constrained
container transitions. Both retained cases passed offline replay against
the final validators. The full offline command above passed 563 tests.
See the [progress record](../../PROGRESS.md) for timings and failed attempts.

The cases do not establish model root-cause accuracy. No causal LLM
benchmark has run. Tempo search reliability remains unresolved. Other
proposed fault families remain outside this implementation. The private
lab requires a trusted evaluator and exclusive engine ownership. The
controller enforces the lease while running. There is no independent watchdog.

## Publication and reconciliation

Accept only a complete private manifest with verified recovery, cleanup,
isolation, an export matching its digest and independent truth bound to that
export. Stop on the first discrepancy. Never repeat an uncertain activation.
The runner removes owned containers, the network and verified derived tags.
It does not prune shared build caches. A hard kill or engine outage can interrupt
cleanup. The lease limits the running controller and does not guarantee
autonomous reversal after controller loss.

For an interrupted case, use its exact private incident ID after confirming
the original controller has exited and reattesting the same lab. Reconciliation
only cleans up verified resources and leaves the case quarantined.

```bash
agent/.venv/bin/python -B -m evaluation.causal --live --lab "$LAB_JSON" --root "$B6_ROOT" --reconcile "$INCIDENT_ID"
```

If ownership is missing or conflicts, stop for operator review. Verify the
private engine has no remaining incident resources and stop it normally
after the authorized check. Keep the private evidence and journal outside Git.
