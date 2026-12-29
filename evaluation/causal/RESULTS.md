# B6 causal evaluation and V1 architecture decision

**The single-call investigator remains the V1 default.** The frozen
`b6-causal-first-v2` policy required at least one additional supported
causal diagnosis on the held-out split. Both investigators diagnosed both
distinguishable cases correctly. The four cases tied, leaving zero causal
gain. LangGraph remains an implemented and evaluated alternative.

## Research question and design

Could bounded LangGraph orchestration improve supported causal diagnosis
while preserving correctness, safety and resource limits? The benchmark
used eight independently captured incidents. The development and held-out
splits each contained four incidents. Both architectures investigated the
same frozen view of each incident in the same order. This produced **16
architecture-case evaluations of eight incidents**.

Each split included two genuine failures with the same HTTP 500 symptom.
Stopping the private PostgreSQL instance caused Orders checkout to fail.
A private Orders variant raised a serialization exception after successful
checkout and read. Correlated operation logs and spans supported the
distinction. A healthy control supplied positive HTTP and read evidence.
A separate limited-evidence incident retained the observed HTTP failure
while withholding causal corroboration. Its correct outcome required
explicit causal uncertainty.

The owner froze the evidence, judgments, order, scoring rules and policy
before evaluation. The held-out pair bound both architecture profiles before
either run. The trusted host retained source provenance and evaluator truth.
A networkless worker checked the allowlisted evidence projection. The host
validated each diagnosis and its citations against the original view.
The comparison used frozen evidence without adaptive retrieval or RAG.

## Execution constraints

Both architectures used Groq Cloud with `openai/gpt-oss-120b`, medium
reasoning, temperature 0.7, strict JSON schema and hidden reasoning excluded.
The first request was identical for each paired case. Each call allowed
4,096 completion tokens and a 30-second provider deadline. There were zero
automatic retries and at least 65 seconds between dispatches.

| Live profile | Attempts per case | Investigation deadline | Token ceiling per case | Split authorization |
|---|---:|---:|---:|---:|
| Single-call | 1 | 30 s | 16,096 | 4 requests, 30,360 tokens |
| LangGraph | 2 | 135 s | 16,000 | 8 requests, 60,796 tokens |

LangGraph stops on a valid first response. A second call requires a typed
contract rejection with supported claims, known citations and consistent
usage. Its pacing wait counts toward investigation latency. **Neither live
split used reconsideration.** Offline tests exercised that path.

The per-request reservation used the larger of the local input estimate
and serialized request bytes plus 320, then added 4,096 completion tokens.
The authorization ceilings allowed for possible attempts. Each run actually
reserved 30,360 tokens for four sends. Complete provider usage allowed the
runner to reconcile charges to the measured totals.

## Results

Each run planned, attempted and completed four investigations. Each had
four provider attempts, four wire sends, zero unattempted cases, no stop
reason and four recorded successful worker isolation checks.

| Evaluation | Symptom | Health | Supported causes | Correct abstention | Unsupported causes | Healthy false positives | Operational failures |
|---|---:|---:|---:|---:|---:|---:|---:|
| Single-call development | 4/4 | 4/4 | 2/2 | 1/1 | 0/4 | 0/1 | 0/4 |
| LangGraph development | 4/4 | 4/4 | 2/2 | 1/1 | 0/4 | 0/1 | 0/4 |
| Single-call held-out | 4/4 | 4/4 | 2/2 | 1/1 | 0/4 | 0/1 | 0/4 |
| LangGraph held-out | 4/4 | 4/4 | 2/2 | 1/1 | 0/4 | 0/1 | 0/4 |

Every run resolved **8/8 individual citations**. All **4/4 eligible
responses** passed citation existence and **4/4** passed semantic support.
The supported-cause denominator includes the two distinguishable failures.
The abstention denominator includes the single limited view.

| Evaluation | Requests | Estimated input | Reserved | Prompt | Completion | Reasoning within completion | Total and charged | Median total per case |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Single-call development | 4 | 12,844 | 30,360 | 3,417 | 2,772 | 2,421 | 6,189 | 1,554 |
| LangGraph development | 4 | 12,844 | 30,360 | 3,417 | 2,632 | 2,284 | 6,049 | 1,536 |
| Single-call held-out | 4 | 12,844 | 30,360 | 3,426 | 2,926 | 2,573 | 6,352 | 1,513 |
| LangGraph held-out | 4 | 12,844 | 30,360 | 3,426 | 2,536 | 2,179 | 5,962 | 1,514 |
| **Total** | **16** | **51,376** | **121,440** | **13,686** | **10,866** | **9,457** | **24,552** | — |

Reasoning is part of completion. Total consumption equals prompt plus
completion. Reservations and estimated inputs are local accounting values.

| Evaluation | Provider mean (ms) | Provider median (ms) | End-to-end mean (ms) | End-to-end median (ms) |
|---|---:|---:|---:|---:|
| Single-call development | 1459.67461 | 1472.61440 | 1846.15454 | 1832.91840 |
| LangGraph development | 1490.59442 | 1356.25201 | 1787.78160 | 1663.12910 |
| Single-call held-out | 1379.92655 | 1215.06140 | 1575.78075 | 1405.10562 |
| LangGraph held-out | 1400.60820 | 1366.60343 | 1686.08100 | 1653.78052 |

The single-call development provider mean above corrects an earlier
transcription error. The retained receipts give 1459.674609999979 ms.
End-to-end latency includes the investigation and any within-case pacing.
Inter-case waiting occurs outside the investigation.

## Frozen decision

The predefined gate required every condition to pass on all four held-out
cases, including failures. Incomplete runs, missing required measurements
or unverifiable security block acceptance. Both runs had zero recorded
security violations and complete measurements.

| Criterion | Result |
|---|---|
| At least one net additional supported diagnosis | **Failed** — 2/2 for both, gain 0 |
| No decrease in overall correctness | Passed — 4/4 for both |
| No increase in unsupported causes | Passed — zero for both |
| No increase in healthy false positives | Passed — zero for both |
| No increase in operational failures | Passed — zero for both |
| Candidate median tokens at most 3× baseline | Passed — 1,514 versus 1,513 |
| Candidate median end-to-end latency at most 3× baseline | Passed — 1653.78052 versus 1405.10562 ms |
| Candidate median attempts at most three | Passed — one |

The authoritative comparator returned these values with private case
identifiers omitted.

```json
{
  "win": 0, "loss": 0, "tie": 4, "causal_gain": 0, "ceiling": true,
  "baseline_medians": {"tokens": 1513.0, "elapsed_ms": 1405.1056154985417, "attempts": 1.0},
  "candidate_medians": {"tokens": 1514.0, "elapsed_ms": 1653.780522499801, "attempts": 1.0},
  "checks": {
    "causal": false, "overall": true, "unsupported": true, "healthy_fp": true,
    "failures": true, "tokens": true, "latency": true, "attempts": true
  },
  "passes": false
}
```

The baseline reached the causal ceiling, so an additional supported
diagnosis was impossible. LangGraph used 390 fewer held-out tokens in total,
one more token at the median and about 249 ms more at the median end-to-end.
The policy stayed fixed after observation. Additional orchestration showed
no causal advantage on these cases.

## Verification and limitations

The historical execution implementation is pinned at `8ab5b871`. Its
development verifier expected an exact journal directory. The paired
controller subsequently created a legitimate `held-out` child there. The
original verifier then raised `Unexpected execution inventory`.

The later [coexistence verifier v1](candidate/verification.py) delegates
development-only verification to the original implementation. For a
combined inventory it requires independently pinned paired reports, verifies
both through the paired controller and checks the exact development journal
and its bindings. Only the verified held-out namespace is permitted in
addition to the original entries. Unknown files, directories and symlinks
fail verification. The compatibility layer sits outside the historical
fingerprint domains. It changed no evaluated source, policy, manifest,
profile or retained execution record.

All four reports passed read-only verification. The evaluator checked
authorizations, execution claims, receipts, request fingerprints, usage,
recorded isolation and pacing. The registry accounted for all 16 sends.
No additional execution was needed. Independent pins support integrity
checks under the trusted evaluator assumption. They do not authenticate
coordinated changes to all records and pins.

Four held-out cases cover familiar mechanisms. This sample supports no
statistical significance, unfamiliar-fault generalization, production
accuracy or reliability claim. Logs and spans are distinct records from
shared instrumented operations. The benchmark review was model-assisted.
Billing eligibility relied on owner attestation. The earlier B5 pilot
retains its eight operational failures, including six generic validation
failures. The B6 results leave that historical record intact.

Architecture selection is complete. Operational integration, approved
retrieval, safety and reliability validation, limited human-approved
restart and recovery verification, documentation, demonstration and V1
release remain ahead. Direct Code and Git MCP access stays withheld.
Proposed pull-request functionality remains subject to scope and safety gates.
