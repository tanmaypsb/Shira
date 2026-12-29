# LangGraph development and paired held-out comparison

The owner completed both live splits. The [results](../RESULTS.md) record
the single-call selection. The execution instructions document the
historical procedure. Preserve the consumed claims and receipts.

The candidate uses the frozen B6 development views and the V3 diagnosis and
scoring rules. The offline runner supports mock and replay. The guarded
development runner uses Groq with an independently pinned live profile.
Each profile binds the relevant source files, prompts, limits, LangGraph
version and frozen baseline configuration. The V3 comparison policy and
baseline implementation remain unchanged.

## Execution

`START → investigate → validate → END` is the ordinary path. A typed
`invalid_diagnosis` can route through `reconsider → investigate` twice
offline and once in a live investigation.
The host checks the citation audit again with the contract error isolated.
The symptom and any cause must already be supported, all IDs must resolve,
and usage must be complete and consistent. A healthy claim needs the exact
reference. An error claim needs a corroborated cause and both operation
citations. Limited evidence permits a valid inconclusive diagnosis and
terminates the investigation. Unknown citations, unsupported claims, decoding
failures, provider errors, timeouts and isolation failures end the case.

Each node sees the typed projection, current candidate, feedback, phase,
deadline, accounting and bounded outcome history. The local view and provider
remain in the trusted host. Each attempt checks the unchanged evidence in the
existing networkless worker. The first request is the frozen baseline request.
For reconsideration, the host replaces its system-prompt prefix with a fixed
instruction. Only the two messages and structured schema go to the provider.
Earlier answers, private metadata and evaluator judgments stay out of requests.

One LLM session shares a budget across all nodes. Offline execution permits
three attempts, eight node executions and a recursion limit of nine including
termination. Live execution permits two attempts, five node executions and
a recursion limit of six. The overall monotonic deadlines are 95 seconds
offline and 135 seconds live. The provider timeout is the smaller of 30
seconds and the remaining investigation time. Both profiles use zero retries.
Deadlines are cooperative. Cancellation propagates and the graph has no
checkpoint or resume mechanism.

Each attempt reserves the larger of the local estimate and serialized byte
count plus 320, then adds 4,096 completion tokens. The ceiling is 8,000 per
attempt and 24,000 per offline case or 16,000 per live case. Reservations
accumulate even when charges reconcile down. Missing usage retains the
reservation. Contradictions stop
execution and preserve typed anomaly information. Reasoning counts once
within completion. The offline provider sends zero network requests.

## Offline evaluation

Run the focused suite from the repository root with the agent environment
and Bubblewrap namespace support.

```bash
agent/.venv/bin/python -B -m pytest -q -p no:cacheprovider --tb=short \
  evaluation/causal/tests/test_graph.py evaluation/causal/tests/test_candidate_live.py
```

For a frozen development run, use the prepared capture-revision checkout
with the reviewed V3 files and the two candidate modules available under
their respective package paths. The frozen revision check must pass.
Use `evaluation.causal.candidate.runner.run(root, pinned, provider, output)`
with an empty owner-only temporary output directory under `/tmp`. Supply
the independent manifest pin and a MockProvider or ReplayProvider. Replay
entries must follow actual attempt order and match each logical request
fingerprint, including any reconsideration. The evaluator reads only the
development views and loads each judgment after that investigation finishes.

The runner publishes one receipt per attempted case and a report in the
disposable directory. It verifies the profile, case order, receipt digests,
request and projected wire fingerprints, response consistency, routing,
budget charges and scores. Use `verify_report(root, pinned, output, report_pin)`
with the separately retained report digest to repeat verification. Terminal
outcomes determine case scores. Resource totals cover all attempts. Earlier
rejections retain their bounded citation audits. Incomplete runs are
provisional. The offline report is ineligible for held-out comparison.

## Guarded live development

The live profile uses `openai/gpt-oss-120b`, medium reasoning, temperature
0.7, strict JSON schema and hidden reasoning excluded. Every attempt uses
a fresh adapter and the pinned serialized body. The host waits at least
65 seconds after the preceding receipt, including across case boundaries.
A reconsideration wait counts in end-to-end latency. Inter-case pacing
occurs outside the investigation. Two 30-second calls, a 65-second wait
and two five-second worker limits leave no overhead at their combined
maximum. The second call therefore receives only the remaining time.

The four-case ceiling is eight requests and 60,796 reserved tokens. The
limited view cannot qualify for reconsideration, so the routing rules
allow at most seven requests and 53,438 reserved tokens for these views.
The runner requires the full eight-request quota. The largest reservation
is 7,982 tokens. A local estimate cannot guarantee rate-limit acceptance.
Four 135-second deadlines plus three inter-case waits give a conservative
735-second schedule. Prior registry activity adds a 65-second initial wait.
Allow more than 800 seconds for this benchmark, plus local overhead.

The runner locks the existing owner-only registry. It consumes the candidate
authorization and claims all four candidate incident groups before sending.
Each dispatch has a durable claim and an ordered response receipt. The
report pins the final receipt in the hash chain. Verification reconstructs
each envelope, checks the claim sequence, pacing, usage, terminal outcome
and case scores, and recomputes totals and medians across attempts. Marker
timestamps come from the trusted local controller. A cancellation can leave
an unmatched claim. Preserve partial artifacts and stop. There is no resume,
repair call, paid fallback or replacement case.

### Historical development procedure

The development run is complete. Preserve its claims and receipts.

Use the prepared detached capture worktree with the reviewed V3 files.
Set `REVIEW_TREE`, `BENCH_ROOT` and `PINS` to the existing private paths.
From the published repository root, set `PUBLISHED_SHA` to the verified
candidate commit. Materialize the three candidate modules once. Keep the
original capture HEAD and do not overwrite existing files.

```bash
set -euo pipefail
umask 077
export AGENT_PY="$PWD/agent/.venv/bin/python"
test "$(git rev-parse HEAD)" = "$PUBLISHED_SHA"
test "$(git -C "$REVIEW_TREE" rev-parse HEAD)" = 47f51a4c9c3a9c005ca6b6ba333a8c115e7156ab
git archive "$PUBLISHED_SHA" agent/causal/graph.py evaluation/causal/candidate/runner.py \
  evaluation/causal/candidate/live.py | tar -xk -C "$REVIEW_TREE"
cd "$REVIEW_TREE"
MANIFEST_SHA=$(cat "$PINS/v3-manifest.sha256")
read -r -p 'Independently pinned live profile SHA-256: ' PROFILE_SHA
candidate=("$AGENT_PY" -B -m evaluation.causal.candidate.live --root "$BENCH_ROOT" \
  --manifest-sha256 "$MANIFEST_SHA" --profile-sha256 "$PROFILE_SHA")
"${candidate[@]}" preflight
```

Preflight reads only development views and never sends a request. After
separate owner approval, confirm the Free plan, zero-cost eligibility,
current project and organization quotas, absence of concurrent usage and
enough time before expiry. Retain the manifest and live profile digests
independently. Use a fresh UUID4 hex and actual UTC verification time.
The operator supplies the billing and quota attestations. The runner
cannot independently ascertain account billing.

Set `AUTH` to a new owner-only JSON file outside Git and the benchmark root. Use
`version` equal to `b6-langgraph-authorization-v1`, `authorization_id`,
`manifest_sha256`, `profile_sha256`, `split` equal to `development`,
`free_plan_verified` and `zero_cost_verified` set to true only after
verification, timezone-aware `checked_at` and `expires_at`, and integer
`available_requests` and `available_tokens`. Set `authorized_requests`
to 8 and `authorized_tokens` to 60796. Keep the authorization digest
independently and supply the credential only through the host environment.

```bash
read -r -p 'Independently pinned authorization SHA-256: ' AUTH_SHA
test "$(sha256sum "$AUTH" | cut -d' ' -f1)" = "$AUTH_SHA"
test -n "${GROQ_API_KEY:-}"
export GROQ_API_KEY
"${candidate[@]}" live --authorization "$AUTH" --authorization-sha256 "$AUTH_SHA"
```

Retain the printed report SHA-256 separately. The original command verifies
the development-only inventory. For both splits together, use the
[read-only coexistence procedure](#read-only-verification-after-both-runs).

```bash
read -r -p 'Independently retained report SHA-256: ' REPORT_SHA
"${candidate[@]}" verify --authorization-sha256 "$AUTH_SHA" --report-sha256 "$REPORT_SHA"
```

Both live development runs scored four correct cases, two supported causes
and one correct abstention. The candidate made four sends with no
reconsideration. It used 6,049 total tokens and had median end-to-end
latency of 1,663.12910 ms. The baseline used 6,189 tokens and had median
latency of 1,832.91840 ms. Four familiar cases cannot establish superiority.

## Paired held-out procedure

The separate `evaluation.causal.candidate.paired` controller uses the
original V3 baseline and the same evaluated graph. Its candidate profile
binds the evaluated profile and the paired controller source in the
configuration digest. The implementation digest, prompts, model, routing
and budgets stay fixed. The pair is a V3 `PairPlan` with the original
manifest and rubric. The proposal reads manifest metadata only.

Use the existing detached capture worktree with the reviewed V3 and
candidate modules already present. From the published repository root,
set `PUBLISHED_SHA`, `REVIEW_TREE`, `BENCH_ROOT` and `PINS` to the verified
commit and existing private paths. Install only the paired controller.

```bash
set -euo pipefail
umask 077
AGENT_PY="$PWD/agent/.venv/bin/python"
test "$(git rev-parse HEAD)" = "$PUBLISHED_SHA"
test "$(git -C "$REVIEW_TREE" rev-parse HEAD)" = 47f51a4c9c3a9c005ca6b6ba333a8c115e7156ab
git archive "$PUBLISHED_SHA" evaluation/causal/candidate/paired.py | tar -xk -C "$REVIEW_TREE"
cd "$REVIEW_TREE"
MANIFEST_SHA=$(cat "$PINS/v3-manifest.sha256")
paired=("$AGENT_PY" -B -m evaluation.causal.candidate.paired --root "$BENCH_ROOT" \
  --manifest-sha256 "$MANIFEST_SHA")
"${paired[@]}" propose
```

Obtain explicit owner approval of the two profiles and the pair. Retain
all three digests independently. Enter them from that record and install
the pair once in the canonical benchmark root and registry. This step
requires an empty held-out execution state and opens no held-out views.

```bash
read -r -p 'Baseline profile SHA-256: ' BP
read -r -p 'Candidate profile SHA-256: ' CP
read -r -p 'Pair SHA-256: ' PAIR
pins=(--baseline-profile-sha256 "$BP" --candidate-profile-sha256 "$CP" --pair-sha256 "$PAIR")
"${paired[@]}" prepare "${pins[@]}"
```

Each architecture requires separate explicit authorization. Before the
baseline, verify the free plan, zero cost, current project and organization
limits, no concurrent consumption and capacity for 12 requests and 91,156
reserved tokens. Verify the minute limit against the largest permitted
request. The baseline requires more than 380 seconds remaining before
expiry. The candidate requires a fresh check for eight requests, 60,796
reserved tokens and more than 800 seconds remaining. Allow additional
local overhead and operator time. The reservation ceilings are conservative.
The limited view cannot trigger reconsideration.

Create separate owner-only JSON files outside the benchmark root and Git.
Each requires a new UUID4 hex `authorization_id`, `manifest_sha256`,
`pair_sha256`, the appropriate `profile_sha256`, `split` of `held-out`,
timezone-aware `checked_at` and `expires_at`, integer `available_requests`
and `available_tokens`, and true `free_plan_verified` and
`zero_cost_verified` flags based on actual checks. The baseline uses
`b6-live-authorization-v2`, four authorized requests and 30,360 authorized
tokens. The candidate uses `b6-langgraph-held-out-v1`, eight authorized
requests and 60,796 authorized tokens. Use `authorized_requests` and
`authorized_tokens` for these ceilings. The candidate also requires
`baseline_authorization_sha256` and `baseline_report_sha256` from the
completed baseline. Save the digest of each authorization independently.

```bash
test -n "${GROQ_API_KEY:-}"
export GROQ_API_KEY
read -r -p 'Baseline authorization SHA-256: ' BA
"${paired[@]}" baseline "${pins[@]}" --authorization "$BASE_AUTH" --authorization-sha256 "$BA"
read -r -p 'Baseline report SHA-256: ' BR
base_pins=(--baseline-authorization-sha256 "$BA" --baseline-report-sha256 "$BR")
```

Stop if the baseline is incomplete or measurements are missing. Retain its
report digest independently. After separate candidate authorization and a
fresh quota check, run once. The controller verifies the baseline before
claiming candidate incidents. The variables `BASE_AUTH` and `CAND_AUTH`
refer to the two private JSON files.

```bash
read -r -p 'Candidate authorization SHA-256: ' CA
"${paired[@]}" candidate "${pins[@]}" "${base_pins[@]}" \
  --authorization "$CAND_AUTH" --authorization-sha256 "$CA"
read -r -p 'Candidate report SHA-256: ' CR
"${paired[@]}" compare "${pins[@]}" "${base_pins[@]}" \
  --candidate-authorization-sha256 "$CA" --candidate-report-sha256 "$CR"
```

The read-only comparison regrades both reports and uses the original
`b6-causal-first-v2` decision. A baseline ceiling of two supported causes
retains the baseline. Missing measurements, incomplete runs and unverified
security block acceptance. Preserve partial records and consumed markers.
The older standalone V3 runner permits an unpaired baseline. Use the paired
controller for both runs because an unpaired execution cannot enter this
comparison or be replaced.

## Read-only verification after both runs

The original development verifier requires an exact directory listing. The
paired controller adds a `held-out` subdirectory after development. Use
`verification.verify_development` for the combined inventory. It requires
the pinned pair and both held-out authorizations and reports, verifies the
comparison, then checks every development claim and receipt. The historical
execution modules retain their original fingerprints.

For the completed benchmark, run from the prepared capture worktree.
Set `SOURCE_ROOT` to the published checkout, `AGENT_PY` to its existing
agent interpreter, `BENCH_ROOT` to the canonical benchmark root and
`PINS` to the independent owner pins. The command imports the separate
verification module from the published checkout without copying it into
the historical worktree. It requires no provider credentials.

```bash
env -u GROQ_API_KEY "$AGENT_PY" -B - "$SOURCE_ROOT" "$BENCH_ROOT" "$PINS" <<'PY'
from pathlib import Path
from sys import argv
import evaluation.causal.candidate as package
from evaluation.causal import benchmark as b, runner as v3
from evaluation.causal.candidate import paired

source, root, pins = map(Path, argv[1:])
package.__path__.append(str(source / "evaluation/causal/candidate"))
from evaluation.causal.candidate import verification

def pin(name):
    return (pins / ("v3-" + name + ".sha256")).read_text().strip()

manifest = pin("manifest")
pair = verification.PairPins(*(pin("heldout-" + name) for name in (
    "baseline-profile", "candidate-profile", "pair", "baseline-authorization",
    "baseline-report", "candidate-authorization", "candidate-report")))
baseline_pin = "6d94c6d8701917495abe233fd7bfe35c54685a32adc859e2253bbe7d3ba76f75"
candidate_pin = "584358955286b11856e4073093d7b9f5339e39c417ea6c0c233d4ed408471526"
baseline = b.read(root / "runs/development.json", v3.Report, baseline_pin)
v3.verify_report(root, manifest, baseline, baseline_pin)
verification.verify_development(root, manifest, pin("langgraph-live-profile"),
                                pin("langgraph-development-authorization"), candidate_pin, pair_pins=pair)
result = paired.compare(root, manifest, *pair)
print({key: value for key, value in result.items() if key != "pairs"})
PY
```
