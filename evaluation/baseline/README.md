# B4 offline evaluation

Run these commands from the repository root on WSL with the agent
environment and Bubblewrap. The lab stays stopped. The demonstration
uses synthetic inputs and scripted replies. Its ratios check arithmetic
and failure handling. They do not measure model performance or establish
a benchmark split.

```bash
agent/.venv/bin/python -B -m evaluation.baseline.runner --demo
agent/.venv/bin/python -B -m evaluation.baseline.runner --demo --json
agent/.venv/bin/python -B -m pytest -q -p no:cacheprovider evaluation/baseline/tests
agent/.venv/bin/python -B -m pytest -q -p no:cacheprovider agent/tests evaluation/capture/tests/test_capture.py evaluation/baseline/tests
pip --python agent/.venv/bin/python check
```

The demo creates a temporary private directory and prints the selected
format. For a persistent offline run, the trusted evaluator calls
`await evaluate(root, plan, provider)` with a validated `Plan` and a
`MockProvider` or `ReplayProvider`. This stage has no live execution mode.
The report records scoring version, ordered case references, settings,
model, current Git revision and a digest of implementation bytes including
local edits. Repeated inputs and replies reproduce scores and ordering.
Elapsed times vary.

## Custody and execution

Use an evaluator-owned 0700 directory outside the repository under the
Linux home directory or /tmp. Keep files private. The plan binds one to
64 unique case and incident IDs to independent SHA-256 pins. The evaluator
reads the following records by opaque ID.

| Relative file | Purpose |
| --- | --- |
| `private/<incident_id>/manifest.json` | Complete B2 manifest with recovery, cleanup and export digest |
| `exports/<incident_id>.json` | Pinned B2 handoff |
| `inputs/<incident_id>.json` | Synthetic missing-telemetry incident only |
| `judgments/<case_id>.json` | Separately pinned `Expected` record |
| `reports/<run_id>.json` | Private versioned report |

Only the trusted host reads the manifest. The B3 entry point receives
the incident and approved bytes or the synthetic missing-source transport.
The isolated worker sees sealed evidence and no private paths, case ID,
truth digest or label. The evaluator checks the accepted capture's request
fingerprint, citation map and diagnosis against the original data. It
opens the judgment only after execution ends. A judgment must match the
case, incident and input digest. SHA-256 pins depend on trusted custody.

Cases execute sequentially with no replacement or retry. The report is
written to a private temporary file, flushed and linked atomically without
overwriting an existing result. A failed write leaves no partial report at
the destination. Check the destination before retrying after a filesystem
error. A repeated run needs a fresh run ID. Keep all outputs outside Git.

## Scoring version shira-baseline-v1

The scorer receives only a validated diagnosis or a rejection category
and the independent judgment. The same rules can score future investigators
after their own evidence validation. Each ratio reports numerator and
denominator. A zero denominator is unavailable.

| Measure | Definition |
| --- | --- |
| Completion and failure | Validated diagnosis, including inconclusive, or operational failure over attempted cases |
| Symptom | Exact observable and HTTP status where applicable, including healthy, over eligible answerable cases |
| Health class | Healthy or diagnosed degraded over the same answerable cases |
| Causal | Correct symptom plus supported matching cause over cases with independent causal truth |
| Synthetic causal | Same rule with test-only causal labels, reported separately |
| Abstention | Inconclusive on insufficient evidence, or the correct symptom with an inconclusive cause when no cause is established, over cases requiring either |
| Unsupported cause | Explicit unsupported causal rejections over eligible cases |
| Citation validity | Existing, available references over assessable claim-bearing cases |
| Evidence support | Claims passing structural evidence checks over those same cases |

Missing, quarantined and invalid inputs remain listed as ineligible and
are skipped before execution. A missing, mismatched or invalid judgment
after execution is an attempted evaluation failure, ineligible for accuracy.
For eligible cases, a timeout, invalid diagnosis or provider error earns
no accuracy or abstention credit. An unsupported symptom or cause with
existing citations can pass citation validity while failing evidence support.
Malformed output without assessable claims is an operational failure.
An HTTP 500 or injected delay establishes a symptom only. B2 captures
cannot supply independent causal labels.

Elapsed, collection and provider times use monotonic clocks. Mean and
median use available samples, including measured failures. Successful
evidence calls count observed outcomes. A missing measurement stays
unknown, including incomplete totals. Reported usage and estimated input
are separate. Reasoning is included in completion usage. Cost requires
complete counts and operator-verified pricing for the model. The offline
runner supplies no pricing. Detection time requires measured onset and
detection events and is unavailable here.

The demonstration plans 12 cases. Nine are eligible and three are excluded.
Five complete, four fail and one of the four times out. Its symptom tally
is 3/8, health classification 4/8, abstention 3/8 and evidence support
4/6. One case has two supported symptoms and a scripted secondary choice.
No genuine causal denominator exists. Before B5, verify MCP parity and
the exact live structured request with explicit authorization.

## B5 isolated evidence parity

Use only the independently attested rootless lab. The parity command
requires the existing WSL MCP environment with Python 3.14 and MCP 1.30.0,
the agent environment and the four pinned B2 images. Preload the additional
images pinned in `parity.py`. Use a new private evaluator root outside the
checkout. No model calls are made by this command.

```bash
agent/.venv/bin/python -B -m evaluation.baseline.parity --lab "$LAB_JSON" --root "$LAB_ROOT" --scenario healthy
agent/.venv/bin/python -B -m evaluation.baseline.parity --lab "$LAB_JSON" --root "$LAB_ROOT" --scenario http_500
agent/.venv/bin/python -B -m evaluation.baseline.parity --lab "$LAB_JSON" --root "$LAB_ROOT" --scenario latency
agent/.venv/bin/python -B -m pytest -q -p no:cacheprovider agent/tests evaluation/capture/tests/test_capture.py evaluation/baseline/tests
```

The scoped capture uses a health probe during the observation window,
three raw metric queries, an access-log query, a trace search and ten
lookups. The evaluator waits for one-second scrapes on both sides of
the workload and allows 15 seconds for Tempo indexing before discovery.
The worker verifies actual service spans even when Tempo reports a missing
external root. The broker rejects unrelated origins, queries and lookups.
The evaluator checks the exact trace IDs against its private workload
ledger. The comparison uses the same ten requests and a 0.01 ms tolerance
for the same counter sums and counts, allowing floating-point conversion
noise. A mismatch quarantines the case.

| Engineering workload | Window | Access coverage | Mean duration, both paths | Linked pairs |
| --- | ---: | --- | ---: | ---: |
| Healthy | 6.79 s | 10 × 200 | 11.13 ms | 10 |
| Forced HTTP 500 | 7.41 s | 10 × 500 | 10.85 ms | 10 |
| Injected delay | 13.45 s | 10 × 200 | 517.75 ms | 10 |

The 5xx rate was empty. Healthy and delayed runs had no error series.
The forced-error series appeared after the initial scrape. The collector
retains missing data and does not infer a zero rate. Healthy requires
complete, positive access and trace evidence and matched request counts
and duration samples. These are scoped workload checks. They establish
neither general five-minute aggregate parity nor causal diagnosis accuracy.

The evaluator keeps the MCP evidence reference in the private journal.
The smoke command checks the completed manifest, export digest, scoped
evidence digest and request fingerprint. Use only independently pinned
values. Offline mode uses a mock reply. A live probe requires explicit
authorization, the existing credential and a verified free account.
Its exclusive marker prevents a second attempt for the same incident.

```bash
agent/.venv/bin/python -B -m evaluation.baseline.smoke --offline --root "$LAB_ROOT" --incident "$INCIDENT_ID" --evidence-sha256 "$EVIDENCE_SHA256" --request-sha256 "$REQUEST_SHA256"
```

### Gate 2 offline review

The first live measurement remains a failed investigation. The worker
returned `unsupported_observation` after schema and citation availability
checks. Each cited record must independently support the same symptom.
The HTTP 500 workload has one matching access-log record and ten matching
Gateway spans. Its successful health probe and two measured metrics are
context. The empty error-rate record is unavailable for citation. No
causal events were present. The response was transient, and the exact
rejected claim cannot be recovered.

The approved `baseline-v2` prompt replaces the sentence
“HTTP errors require a matching service response.” with the following.

> Every observation_refs ID must independently support the same symptom. For http_error cite only logs or spans with dependency=null whose status equals http_status.

The original instruction omitted the individual citation requirement.
That omission is a plausible contributor. The rejected claim remains
unknown. An in-memory preview on the original evidence produced request SHA-256
`bdd7c9dc88a170641331bd7943b9fa25690649c55f061c94e334f6a089aa71cc`,
an input estimate of 8,847 and an 8,808-byte mock HTTP body. This preview
is specific to the original evidence. Preserve the original marker.

The SHA-256 of the UTF-8 system instructions for `baseline-v2` is
`d1f049f3cffc2f35d4c085a4ab2d7c88eb19c5f4f3fcf71700be0ffc85184e73`.
The schema, model, evidence policy, validator, scoring and limits are
unchanged. After an observation rejection, the broker rechecks the typed
claim against the exact authorized records and reports only the category,
symptom, applicable HTTP status and up to eight distinct unsupported
observed IDs. Unknown or unavailable citations have a separate rejection.
An extraction failure yields only `diagnostic_unavailable` and preserves the
original rejection. Raw provider content and reasoning are discarded.

The HTTP 500 smoke gate requires a supported Gateway HTTP error with
an inconclusive cause, one attempt, one wire send and reconciled usage.
A valid abstention fails this particular gate. Use a fresh pin for each
explicitly authorized smoke case. A failed probe consumes its marker.

### Provider failure diagnostics

For a provider failure the smoke report can now include a normalized
category, processing stage, retry eligibility, HTTP status, an allowlisted
error code and a finite nonnegative Retry-After duration in seconds.
Unavailable optional fields are omitted. The report excludes raw errors,
headers, model output and credentials. The retryable flag describes the
error class. The baseline still permits one attempt and zero retries.

HTTP 429 indicates rate limiting unless an explicit quota code supplies
stronger evidence. Neither establishes a daily quota period. The SDK can
wrap the size and encoding guards as temporary connection errors.
The `response_guard` stage distinguishes these from transport failures.
The send counter records entry into the guarded HTTP send path. It cannot
establish server receipt. Absent usage retains the full local reservation.

The second owner-run smoke failed with `failure=provider` before these
diagnostics existed. [PROGRESS.md](../../PROGRESS.md) records all five
measurements. All five markers remain consumed.

For future HTTP 400 responses, an exact `json_validate_failed` code
produces `structured_output_failed` with no retry. A generic 400 remains
`invalid_request`. The adapter ignores failed generations, arbitrary
error text, schema paths and debug data. The third smoke preceded this
change. Its missing code cannot establish whether generation failed.
The experiment retains the same strict schema and local validation.

### Frozen Smoke 4 completion experiment

The explicit `--experiment smoke4-4096-v1` option requires the original
incident, evidence and request pins and the consumed Smoke 4 marker.
The report retains the original content fingerprint alongside the
versioned configuration fingerprint and the exact HTTP body digest.
The experiment uses a separate exclusive marker. Offline mode never
creates it. The ordinary investigator keeps its 1,024-token completion
allowance and 13,024-token ceiling.

Only an explicit HTTP 200 finish reason of `length` establishes the
`token_limit` diagnostic. An HTTP 400 with `json_validate_failed`
remains `structured_output_failed` regardless of any failed generation.
Neither case produces a diagnosis. The experiment preserves the strict
schema, local citation and causal checks, deadline and zero-retry policy.

### B5 pilot authorization and custody

The live entry point is `evaluation.baseline.pilot`. The B4 demo remains
offline. The trusted evaluator freezes the 12 completed handoffs in the
prescribed order using `pilot.freeze(root, ids)`. This creates a private
manifest, separate judgments and empty marker, receipt and report
directories. Keep the evaluator root outside the checkout and preserve
its contents. The manifest digest must be reviewed before authorizing
the run. The CLI requires `--live`, `--confirm-free-plan`, the private
root and the exact `--authorize-manifest` digest. The free-plan flag
records the operator's confirmation of account eligibility.

The held-out unit is a fresh incident. The workload families were used
for development. Three healthy, three HTTP 500 and three latency cases
use complete evidence. Three further captures test abstention using
health alone or health and metrics without logs and traces. The latter
views are deliberate omissions from complete captures. The investigator
never sees the withheld records or evaluator labels. There are nine
answerable cases and no independent causal ground truth.

The runner checks all inputs and the implementation digest before sending.
An exclusive lock serializes the run. A durable per-case marker precedes
each attempt. A scored receipt records the result and wire counts. The
runner waits 65 seconds before every subsequent send. It preserves failed
calls and rejected diagnoses. It pauses on rate or quota limits,
authentication, permission, invalid requests, unsupported capabilities,
timeouts, budget or scope failures, invalid truth or uncertain delivery.
Check the account and receipts before separately authorizing a resume.
The same command resumes only after a verified prefix of complete receipts.
A marker without a receipt blocks further execution. Never remove a
marker to repeat a case. The final report is published once.

### B5 measured baseline and retention

The completed pilot used Groq `openai/gpt-oss-120b`, medium reasoning,
temperature 0.7, strict JSON Schema, `include_reasoning=false` and the
`baseline-v2` prompt. It reserved 140,998 tokens across 12 cases with
4,096 completion tokens per case. All 12 cases were eligible and attempted.
Four completed (33.33%) and eight failed (66.67%), with zero timeouts.
The [closure record](../../PROGRESS.md) contains the exact measurements
and fingerprints.

The four accepted diagnoses were correct. Across the nine answerable
cases, symptom accuracy and health classification were each 4/9.
Abstention was 4/9, entirely from correct symptoms with unresolved
causes. None of the limited views produced a valid inconclusive result.
The pilot had no independent causal labels. It measured fresh incidents
from familiar workload families and cannot establish generalization to
unfamiliar faults.

Four accepted diagnoses and one rejected latency claim had assessable
citations. The rejected claim cited an observed route average without
the span required by the validator. Citation validity was 5/5 and
evidence support was 4/5. The six generic validation failures lack
specific reasons. The remaining `invalid_diagnosis` category also leaves
the precise rule unknown. The successful 4,096-token smoke consumed
879 completion tokens and leaves the earlier budget hypothesis unresolved.

The owner retains frozen evidence, judgments, markers, receipts and the
report in private local storage. Keep those records outside Git. With
that archive, the evaluator can reconstruct disclosed inputs, validate
accepted diagnoses and recompute scores. The hashes detect changes against
trusted pins. They provide no independent authentication against coordinated
modification of the records and pins. The repository alone lacks the
private inputs. Raw rejected responses were discarded, and a fresh model
call can produce a different answer. The historical manifest binds the
original Git revision and evaluated source digest. Publication changes
the Git revision, so the live runner rejects that manifest on the new HEAD.
