# B6 causal benchmark v3

Eight fresh incidents passed evidence review. The owner approved and froze
v3 after a model-assisted review. Both architectures completed development
and held-out evaluation. See the [results and decision](RESULTS.md).
The procedures below document the historical protocol. Preserve the
completed execution records and one-use claims.

## Design

Each split contains four distinct incidents.

| Case | Evidence available to the investigator | Expected result |
| --- | --- | --- |
| Database | HTTP 500, checkout failure event and matching operation span | Supported database connection failure |
| Serialization | HTTP 500, successful read and matching serialization exception event and span | Supported application exception |
| Healthy | Positive Gateway and Orders HTTP 200 observations and a successful read | Healthy for this workload |
| Limited | Original HTTP 500 access record alone | Diagnose the symptom and abstain on cause |

Use three database, three serialization and two healthy captures. Allocate one
additional database incident to the development limited view and one additional
serialization incident to the held-out limited view. A limited view keeps the
original response fact intact. The evaluator records every withheld evidence ID.
The corresponding full view is ineligible for either split. The underlying
intervention remains private and earns no causal credit in this view.

Both splits use familiar mechanisms. The holdout tests fresh instances of these
workloads. Four cases per split provide a diagnostic check with very limited
resolution. Report counts without significance or generalization claims.

## Private preparation and review

The capture commands below document the original procedure. The eight reviewed cases require no new captures.
Start from a stable checkout. Follow the [private lab runbook](README.md) for
attestation, ownership, recovery, reconciliation and shutdown. Stop after any
failed capture. Preserve all quarantines and obtain a new decision before
changing the design. Do not copy acceptance artifacts into this directory.

```bash
umask 077
export BENCH_ROOT="$(mktemp -d "$HOME/.local/state/shira-causal-benchmark.XXXXXXXX")"
export B6_ROOT="$BENCH_ROOT/capture"
agent/.venv/bin/python -B -m evaluation.causal.benchmark --root "$BENCH_ROOT" enroll
```

Record the operator ID. For each of the eight planned slots run the corresponding
command once and privately record its returned incident ID. Keep the assignment
fixed before reviewing any model output.

```bash
agent/.venv/bin/python -B -m evaluation.causal --live --lab "$LAB_JSON" --root "$B6_ROOT" --scenario database
agent/.venv/bin/python -B -m evaluation.causal --live --lab "$LAB_JSON" --root "$B6_ROOT" --scenario serialization
agent/.venv/bin/python -B -m evaluation.causal --live --lab "$LAB_JSON" --root "$B6_ROOT" --healthy-only
```

Use the eight incident IDs in the corresponding variables. The draft assigns
fresh UUID4 case IDs and fixes execution order by sorting those IDs within each
split. It rejects repeated incident groups, measured request identities and
unaccounted captures. Healthy reference files have identical fixed values, so
the two measured requests and journal distinguish each fresh control.

```bash
agent/.venv/bin/python -B -m evaluation.causal.benchmark --root "$BENCH_ROOT" draft \
  --development "$DEV_DB" "$DEV_APP" "$DEV_HEALTHY" "$DEV_LIMITED_DB" \
  --held-out "$TEST_DB" "$TEST_APP" "$TEST_HEALTHY" "$TEST_LIMITED_APP" \
  --limited "$DEV_LIMITED_DB" "$TEST_LIMITED_APP"
```

For the reviewed v2 package, the offline migration command is

```bash
agent/.venv/bin/python -B -m evaluation.causal.benchmark --root "$BENCH_ROOT" revise
```

It checks the v1 draft, review index, comparison proposal, v2 draft and v2
delta against their original pins, replays normalization and verifies each
view and judgment. It writes `draft-v3.json` and `review-delta-v3.json` once.
It keeps the source artifacts, case IDs, ordering, facts, judgments, logical requests, prompt
and response schema intact. The new draft binds the implementation, worker
schema, exact SDK body hashes, canonical root, execution rules and budgets.
The wire decoder uses the name `TypedAnswer` so cross-field validation can
follow citation accounting. The JSON schema itself retains the `Answer` title.

An independent reviewer must check **every case** against the private draft,
ownership and recovery records, workload receipts, MCP traces, access logs and
judgments. Confirm fresh collection after enrollment, database state, checkout,
read and exception sequence where applicable, distinct provenance, healthy
requests, and the exact withholding policy. Check the approved capture revision,
source bytes, prompt, schema, disclosure, rubric, order and per-split budgets.
The draft checks these inputs mechanically, including replay of B6 normalization.
For a healthy case it verifies two correlated positive requests before assigning
a single opaque reference citation. For fault cases it compares normalized records
with the original export, allowing only newly minted opaque IDs to differ.

The reviewer supplies their own UUID4 and the exact **v3** draft digest after reviewing
all eight cases. Keep that approval and the resulting manifest digest in an
independent record. A different UUID is a procedural attestation. It cannot
authenticate the reviewer or prevent coordinated changes to files and pins.
Enrollment binds the current checkout at preparation and rechecks it at freeze.
The original capture tool does not sign a per-run code revision.
Freeze requires owner approval of the reviewed draft and comparative policy.

For this draft, both freeze and execution check the original capture commit
and the reviewed implementation bytes. After publication, use a separate
detached worktree at the enrolled commit. Restore the reviewed benchmark files
from the published revision into that worktree and run from its root with the
existing agent virtual environment. This reproduces the capture checkout
with its reviewed additions. Keep the canonical private benchmark root in
place. A changed capture revision or implementation requires a new review.

From the published repository, set `PUBLISHED_SHA` to the verified publication
commit and `BENCH_ROOT` to the original private root. The following steps
prepare a checkout for a future authorized freeze.

```bash
umask 077
export AGENT_PY="$PWD/agent/.venv/bin/python"
export CAPTURE_SHA=47f51a4c9c3a9c005ca6b6ba333a8c115e7156ab
export REVIEW_TREE="$(mktemp -d "$HOME/.local/state/shira-b6-review.XXXXXXXX")"
git worktree add --detach "$REVIEW_TREE" "$CAPTURE_SHA"
git archive "$PUBLISHED_SHA" agent/causal/investigator.py evaluation/causal/benchmark.py \
  evaluation/causal/runner.py evaluation/causal/tests/test_benchmark.py \
  evaluation/causal/BENCHMARK.md | tar -x -C "$REVIEW_TREE"
cd "$REVIEW_TREE"
export APPROVED_DRAFT_SHA=4ffa020944fddccecb65f262d0d8b14b87ce0b1baecfe1b6151c24d5f1863016
"$AGENT_PY" -B -c '
from pathlib import Path
import os
from evaluation.causal import benchmark as b
root = Path(os.environ["BENCH_ROOT"])
plan = b.read(root / "draft-v3.json", b.Draft, os.environ["APPROVED_DRAFT_SHA"])
b._check_revision(plan.enrollment)
if plan.implementation_sha256 != b._implementation() or plan.canonical_root_sha256 != b.digest(str(root).encode()):
    raise SystemExit("Review pin mismatch")
print("Capture revision, implementation and canonical root verified")
'
```

Stop if verification fails. Use the separately supplied reviewer identity
only after the owner has approved the exact digest and policy. Keep the
printed manifest digest in an independent record before verification.

```bash
"$AGENT_PY" -B -m evaluation.causal.benchmark --root "$BENCH_ROOT" freeze \
  --reviewer "$REVIEWER_ID" --approved-sha256 "$APPROVED_DRAFT_SHA"
"$AGENT_PY" -B -m evaluation.causal.benchmark --root "$BENCH_ROOT" verify \
  --manifest-sha256 "$MANIFEST_SHA"
```

Use a separate disposable synthetic root for replay. Do not consume markers in
a future live benchmark root. The replay file uses the existing offline v1 format
with a request fingerprint and synthetic reply for each case in frozen order.

```bash
agent/.venv/bin/python -B -m evaluation.causal.runner --root "$SYNTHETIC_ROOT" \
  --manifest-sha256 "$SYNTHETIC_SHA" --split development --replay "$DEV_REPLAY"
agent/.venv/bin/python -B -m evaluation.causal.runner --root "$SYNTHETIC_ROOT" \
  --manifest-sha256 "$SYNTHETIC_SHA" --split held-out --replay "$TEST_REPLAY"
agent/.venv/bin/python -B -m pytest -q -p no:cacheprovider --tb=short evaluation/causal/tests/test_benchmark.py
```

## Worker and evaluator boundaries

The trusted host validates provenance, correlations, timestamps, scope, source
hashes and the original evidence. It serializes only the allowlisted evidence
object into the isolated worker. This object contains fixed operational facts,
opaque citations, incident-local request groups and relative offsets. It has
no incident or case identity, raw trace ID, provenance hash, split, scenario,
intervention metadata, evaluator truth or prior answer. The worker rebuilds the
request in a fresh networkless namespace. The host requires exact agreement
and validates the response against the original view. No RAG, tool selection,
evaluator filesystem mounts or credentials are available to the worker.

The evaluator holds both splits under one trusted account. The runner selects
only the requested split and reads its judgments after the corresponding
investigations. Each case has a fresh worker, LLM session, budget and provider.
Offline fixture sequencing stays in the evaluator. No conversation, prior
result or sequence position enters a request. Identical ordering across
splits is safe only while these isolation properties hold.

## Scoring and receipt verification

The `b6-paired-v2` rubric gives failed investigations zero applicable accuracy
credit. The evaluator records a run identity, manifest and configuration,
then binds each marker and receipt to its case, view, judgment, request, wire
digest and reservation. Use `verify_report` with the externally retained
report hash. It checks the actual report, markers, receipts, split membership
and order. It revalidates outcomes, recomputes scores against pinned judgments
and compares every row and aggregate. A parsed report alone is insufficient.

The v3 outcome contract distinguishes an absent response, a provider response
and a model reply. A validation failure requires a model reply and either a
typed rejection with its citation audit or a decoding error. Live model replies
require an HTTP 200 receipt and a wire send. Missing responses can still record
pre-send, transport or timeout failures.

| Metric | Denominator per complete split |
| --- | --- |
| Completion, operational failure and symptom accuracy | Four attempts |
| Supported causal accuracy | Two distinguishable cases |
| Correct causal abstention | One limited case, with correct symptom and explicit uncertainty |
| Unsupported causal claims | Four attempts, including rejected typed claims |
| Healthy false positives | One healthy case, including rejected typed error claims |
| Citation existence and semantic support | Typed responses containing evaluable citations |

Count eligible responses, citation occurrences and resolved occurrences.
All cited IDs must exist for a response to pass citation validity. A typed
response with invalid uncertainty or another cross-field violation remains
eligible when it cites evidence. It receives no semantic support credit.
Rejected responses retain only known citation IDs, unresolved counts and
bounded claim classifications. No fabricated ID, raw rejected answer or
reasoning is stored. Malformed responses without evaluable citations and
provider failures do not enter the citation denominator.

A stopped report is explicitly incomplete. Planned, attempted, completed and
unattempted counts accompany the provisional metrics and stop reason.
A crash or cancellation can leave a marker without a receipt. Treat it as
uncertain delivery and preserve it. Never resume, retry or replace a case.
Only verified complete reports are eligible for comparison.

## Causal-first comparison

The `b6-causal-first-v2` policy requires at least one additional correct
supported causal diagnosis on the two distinguishable cases. Overall correct
cases must not decrease. Unsupported causes, healthy false positives and
operational failures must each stay at or below baseline. Both runs require
verified security and zero violations. Candidate median total tokens and
end-to-end latency must each be at most three times baseline. Median model
attempts must be at most three. If the baseline reaches two supported
diagnoses, report the ceiling effect and retain it.

Include all four held-out cases, including failures. Sum attempts and token
usage within each case. Count reasoning once inside completion. Use a reliable
reported total or complete, consistent prompt and completion counts. Never
substitute local reservations for missing measurements. The median is the mean
of the middle two sorted values. Compare unrounded amounts directly. A zero
baseline requires a zero candidate measurement for that resource. Unknown
usage, missing latency, unverifiable security or incomplete results block a pass.

Validate every attempt before summing. Known counts must be nonnegative
integers. Reasoning cannot exceed completion. A reported total must cover
prompt plus the larger of known completion and reasoning. When prompt and
completion are known, their sum must match a reported total exactly. Preserve
missing fields. An inconsistent or malformed provider report stops the run.
Keep its known components in a separate anomaly record for conservative
charging, outside comparative totals.

Before either held-out run, independently approve and pin `pair-plan.json` with
the manifest digest, rubric and both architecture profiles. Bind implementation,
configuration, prompt, model, reasoning, tools and budgets. Include the same
pair digest in both authorizations. An unpaired baseline can be evaluated
separately, but cannot later be retrofitted into a comparison. The
candidate must preserve preceding attempts and their usage and security
checks. The [paired controller](candidate/paired.py) verifies both pinned
reports and adapts the verified candidate receipts in memory for the
original decision function. The [coexistence verifier](candidate/verification.py)
supports read-only development verification after the paired run.

## Guarded live baseline

The versioned baseline uses Groq Cloud, `openai/gpt-oss-120b`, medium reasoning,
temperature 0.7, strict JSON schema, hidden reasoning excluded, 4,096 completion
tokens, one provider attempt, zero retries and a 30-second deadline. The exact
SDK body is pinned before sending. Use the larger of the logical input estimate
and the serialized HTTP byte count plus 320 framing tokens. The hard ceiling is
12,000 estimated input plus 4,096 completion tokens per case. The frozen baseline
reserves 30,360 per split and 60,720 overall. Use the pinned manifest values for
authorization. Local accounting cannot verify provider quotas or billing.

Use one owner-controlled canonical root and an existing private mode 0700
registry at `$HOME/.local/state/shira-b6-execution-v2`. The registry lock and
exclusive incident claims prevent another run directory from resetting a
budget on this account. Claims survive crashes. Copied accounts, modified
registries or a malicious evaluator controlling all files and pins are outside
this guarantee. Keep independent pins. The registry holds no API credentials.

Before each separately authorized split, verify the account's free-plan
eligibility, zero cost, available request and token capacity, applicable
rate limits and the execution window. Supply a private, externally pinned
`b6-live-authorization-v2` JSON record with the following fields.

- `version`, fresh UUID4 hex `authorization_id`, `manifest_sha256`, `split` and
  `profile_sha256` from the canonical baseline profile.
- `pair_sha256` for a preapproved held-out comparison, otherwise null.
- `free_plan_verified` and `zero_cost_verified` as actual operator attestations.
- Timezone-aware `checked_at` and `expires_at`, `available_requests`,
  `available_tokens`, `authorized_requests` of four and `authorized_tokens`
  equal to the frozen split reservation.

The local flags record external verification. They cannot determine the
account's billing state. Keep `GROQ_API_KEY` in the host environment only.
The runner checks authorization and claims before any send. It waits at least
65 seconds between cases and after previous registry activity. The first
development call counts toward the split budget and is the first live
compatibility observation. No extra smoke, fallback or repair call is allowed.

Stop on integrity or isolation failure, overage, authentication, permission,
rate or quota failure, timeout, uncertain delivery, or unexpected provider
contract errors. Record ordinary typed rejections and explicit structured
generation failures without repair. An unacknowledged attempt consumes its
marker. Keep the private receipts and the externally recorded report digest.

These standalone commands document the original baseline interface. The
completed comparison used the paired controller for held-out execution.
The consumed authorizations and claims cannot be reused.

```bash
"$AGENT_PY" -B -m evaluation.causal.runner --live --root "$BENCH_ROOT" \
  --manifest-sha256 "$MANIFEST_SHA" --split development \
  --authorization "$DEV_AUTH" --authorization-sha256 "$DEV_AUTH_SHA"

"$AGENT_PY" -B -m evaluation.causal.runner --live --root "$BENCH_ROOT" \
  --manifest-sha256 "$MANIFEST_SHA" --split held-out \
  --authorization "$HELD_AUTH" --authorization-sha256 "$HELD_AUTH_SHA"
```

The four held-out cases cover familiar mechanisms. The log and span are
distinct records of the same operation. These results cannot establish
unfamiliar-fault generalization, statistical significance or production-grade
causal accuracy. Capture leases are controller-bound. The first authorized
development request established live compatibility for this configuration.
