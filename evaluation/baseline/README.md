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
