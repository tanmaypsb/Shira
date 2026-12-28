"""Private B6 enrollment, independent review and immutable benchmark admission. No inference."""

import argparse
from datetime import UTC, datetime
from hashlib import sha256
import json
from pathlib import Path
import re
from typing import Literal
from uuid import uuid4

from pydantic import Field, model_validator

from agent.baseline.contracts import Digest, EvidenceId, Incident, IncidentId, Limits, Record
from agent.budget import estimate
from agent.causal.contracts import Bundle, Reference, new_id, support
from agent.causal.investigator import Answer, Outcome, PROMPT, SETTINGS, View, WorkerInput, prepare, transport_request
from agent.config import Settings
from agent.offline import fingerprint
from evaluation.baseline.runner import ROOT, _directory, _read, _revision, _write_once
from evaluation.baseline.scoring import Expected
from evaluation.capture.contracts import RequestSample
from .evidence import _json, access_record, gateway_start, normalize, reference_trace, trace_scope
from .runtime import Ownership
from .scoring import Truth

Split = Literal["development", "held-out"]
SPLITS = ("development", "held-out")
RUBRIC = "b6-paired-v2"
B5 = "fca6daeb48d0c4a885cb9a7e4e2e537772ac08cd6541fe7d1d0a0c8e290ee7c4"
LIMIT = 1024 * 1024


def digest(data: bytes) -> str:
    return sha256(data).hexdigest()


def encode(record: Record) -> bytes:
    return record.model_dump_json().encode()


def read(path, schema, expected=None):
    raw = _read(path, LIMIT)
    if expected is not None and digest(raw) != expected:
        raise ValueError("Artifact digest mismatch")
    return schema.model_validate_json(raw)


def revision():
    """Bind checked-out code, including uncommitted changes, independently of the Git label."""
    commit, baseline = _revision()
    if baseline != B5:
        raise ValueError("Unexpected baseline implementation")
    paths = [ROOT / "agent/causal/contracts.py", ROOT / "evaluation/capture/compose.yaml"]
    paths.extend((ROOT / "evaluation/capture").glob("*.py"))
    paths.extend(p for p in (ROOT / "evaluation/causal").glob("*.py")
                 if p.name not in ("benchmark.py", "runner.py"))
    hashes = [(str(p.relative_to(ROOT)), digest(p.read_bytes())) for p in sorted(paths)]
    return commit, digest(json.dumps([baseline, hashes]).encode())


class Enrollment(Record):
    operator: IncidentId
    started: datetime
    capture_commit: str = Field(pattern=r"^[0-9a-f]{40}$")
    capture_sha256: Digest


class ComparisonPolicy(Record):
    version: Literal["b6-causal-first-v2"] = "b6-causal-first-v2"
    min_causal_gain: Literal[1] = 1
    min_overall_gain: Literal[0] = 0
    max_increase_unsupported: Literal[0] = 0
    max_increase_healthy_fp: Literal[0] = 0
    max_increase_failures: Literal[0] = 0
    max_security_violations: Literal[0] = 0
    max_token_factor: Literal[3] = 3
    max_latency_factor: Literal[3] = 3
    max_median_attempts: Literal[3] = 3
    missing_or_incomplete: Literal["block"] = "block"


class Configuration(Record):
    version: Literal["b6-single-call-v3"] = "b6-single-call-v3"
    token_accounting: Literal["b6-consistent-usage-v3"] = "b6-consistent-usage-v3"
    outcome_validation: Literal["b6-response-receipt-v3"] = "b6-response-receipt-v3"
    outcome_sha256: Digest = digest(json.dumps(Outcome.model_json_schema(), sort_keys=True).encode())
    provider: Literal["groq"] = "groq"
    endpoint: Literal["https://api.groq.com/openai/v1/chat/completions"] = "https://api.groq.com/openai/v1/chat/completions"
    settings: Settings = SETTINGS
    temperature: Literal[0.7] = 0.7
    include_reasoning: Literal[False] = False
    response_format: Literal["strict-json-schema"] = "strict-json-schema"
    prompt_sha256: Digest = digest(PROMPT.encode())
    schema_sha256: Digest = digest(json.dumps(Answer.model_json_schema(), sort_keys=True).encode())
    disclosure: Literal["b6-worker-allowlist-v2"] = "b6-worker-allowlist-v2"
    worker_sha256: Digest = digest(json.dumps(WorkerInput.model_json_schema(), sort_keys=True).encode())
    limits: Limits = Limits()
    interval_seconds: Literal[65] = 65
    rubric: Literal["b6-paired-v2"] = RUBRIC
    comparison: ComparisonPolicy = ComparisonPolicy()
    stop_policy: Literal["b6-stop-v2"] = "b6-stop-v2"
    security: Literal["isolated-view-and-pinned-wire-v2"] = "isolated-view-and-pinned-wire-v2"


def wire_bytes(request):
    """Expected HTTP body for the pinned SDK. GroqProvider checks its digest before sending."""
    from agent.groq import _options

    typed = transport_request(request)
    body = {"messages": request.payload()["messages"], "model": SETTINGS.model,
            "include_reasoning": False, "max_completion_tokens": SETTINGS.max_completion_tokens,
            "n": 1, "reasoning_effort": SETTINGS.reasoning_effort, **_options(typed),
            "service_tier": "on_demand", "stop": None, "stream": False, "temperature": 0.7}
    data = json.dumps(body, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
    if len(data) > 12 * 1024 or len(data) + 320 > 12_000:
        raise ValueError("Wire budget exceeded")
    return data


class Case(Record):
    case_id: IncidentId
    incident_group: IncidentId
    split: Split
    kind: Literal["database", "serialization", "healthy", "limited"]
    evidence_schema: Literal["b6-evidence-v1", "b6-reference-v1"]
    capture_sha256: Digest
    request_groups: tuple[Digest, Digest]
    ownership_sha256: Digest
    journal_sha256: Digest
    source_truth_sha256: Digest | None
    withheld: tuple[EvidenceId, ...] = Field(max_length=15)
    view_sha256: Digest
    truth_sha256: Digest
    request_sha256: Digest
    estimated_input: int = Field(gt=0, le=12000)

    @model_validator(mode="after")
    def check_kind(self):
        healthy = self.kind == "healthy"
        if (healthy != (self.evidence_schema == "b6-reference-v1")
                or healthy != (self.source_truth_sha256 is None)
                or (self.kind == "limited") != bool(self.withheld)
                or len(set(self.withheld)) != len(self.withheld)):
            raise ValueError("Invalid view policy")
        return self


class Draft(Record):
    version: Literal["b6-benchmark-v3"] = "b6-benchmark-v3"
    enrollment: Enrollment
    configuration: Configuration
    cases: tuple[Case, ...] = Field(min_length=8, max_length=8)
    split_budget: dict[Split, int]
    implementation_sha256: Digest
    canonical_root_sha256: Digest
    wire_sha256: dict[IncidentId, Digest]
    reserved_inputs: dict[IncidentId, int]
    request_limit: Literal[4] = 4
    total_reservation: int = Field(gt=0, le=128768)

    @model_validator(mode="after")
    def check_design(self):
        if (set(self.wire_sha256) != {c.case_id for c in self.cases}
                or set(self.reserved_inputs) != set(self.wire_sha256)
                or any(not c.estimated_input <= self.reserved_inputs[c.case_id] <= 12_000 for c in self.cases)
                or len(set(self.wire_sha256.values())) != 8
                or self.total_reservation != sum(self.reservation(c) for c in self.cases)):
            raise ValueError("Invalid wire or total reservation")
        if self.configuration != Configuration():
            raise ValueError("Configuration drift")
        if len({group for c in self.cases for group in c.request_groups}) != 16:
            raise ValueError("Reused measured request")
        # Healthy references have identical fixed fields. Their separate journals bind the actual requests.
        for field in ("case_id", "incident_group", "journal_sha256",
                      "view_sha256", "truth_sha256", "request_sha256"):
            if len({getattr(c, field) for c in self.cases}) != 8:
                raise ValueError("Reused case or incident")
        for split in SPLITS:
            group = [c for c in self.cases if c.split == split]
            if sorted(c.kind for c in group) != ["database", "healthy", "limited", "serialization"]:
                raise ValueError("Invalid split")
        if tuple(self.cases) != tuple(sorted(self.cases, key=lambda c: (c.split, c.case_id))):
            raise ValueError("Invalid case order")
        if self.split_budget != {s: sum(self.reservation(c) for c in self.cases if c.split == s) for s in SPLITS}:
            raise ValueError("Invalid split budget")
        return self

    def reservation(self, case):
        return self.reserved_inputs[case.case_id] + SETTINGS.max_completion_tokens


class Manifest(Record):
    draft: Draft
    reviewer: IncidentId
    reviewed_sha256: Digest

    @model_validator(mode="after")
    def check_review(self):
        if self.reviewer == self.draft.enrollment.operator or self.reviewed_sha256 != digest(encode(self.draft)):
            raise ValueError("Independent review required")
        return self


def enroll(root: Path):
    _directory(root)
    if any(root.iterdir()):
        raise ValueError("A new empty directory is required")
    commit, code = revision()
    entry = Enrollment(operator=uuid4().hex, started=datetime.now(UTC), capture_commit=commit, capture_sha256=code)
    _write_once(root / "enrollment.json", encode(entry))
    for name in ("capture", "inputs", "judgments", "runs"):
        (root / name).mkdir(mode=0o700)
    return entry


def _payload(private, event):
    ref = event["reference"]
    if not re.fullmatch(r"[0-9a-f]{64}", ref):
        raise ValueError("Invalid receipt")
    path = private / ref
    if path.is_symlink() or not path.is_file() or path.stat().st_size > LIMIT:
        raise ValueError("Unsafe receipt")
    raw = path.read_bytes()
    if digest(raw) != event["sha256"]:
        raise ValueError("Changed receipt")
    return raw


def _measured(private, observed, grant, started):
    scope = Incident.model_validate_json(json.dumps(grant["incident"]))
    probes = [e for e in observed if e.get("reference") == grant["request_reference"]]
    if (len(probes) != 1 or probes[0]["action"] != "get" or probes[0]["service"] != "gateway"
            or probes[0]["sha256"] != grant["request_sha256"]):
        raise ValueError("Missing measured request")
    probe = probes[0]
    sample = RequestSample.model_validate_json(json.dumps(probe["request"]))
    if (scope.start != sample.start or scope.start < started or scope.method != "GET" or scope.route != "/orders"
            or _json(_payload(private, probe))["status"] != sample.status):
        raise ValueError("Mismatched workload")

    def receipt(action):
        matches = [e for e in observed if e["action"] == action and e.get("request") == probe["request"]]
        # A partial MCP response can precede the accepted lookup. The last successful read is decisive.
        if not matches or len(matches) > (4 if action == "mcp_lookup" else 1):
            raise ValueError("Missing or duplicate observation")
        return _payload(private, matches[-1])

    raw = receipt("mcp_lookup")
    body = _json(raw)
    if (body["success"] is not True or body["trace_id"] != sample.trace_id
            or type(body["batch_count"]) is not int or body["batch_count"] != len(body["batches"])):
        raise ValueError("Unexpected MCP result")
    peers = trace_scope(body, sample, scope.end)
    logs = {service: receipt(service + "_logs") for service in ("orders", "gateway")}
    for service, data in logs.items():
        access_record(data, sample, scope.end, peers[service])
    identity = digest(sample.trace_id.encode())
    if sample.status == 200 and scope.service == "gateway" and scope.alert == "review":
        reference_trace(raw.decode(), sample, scope.end)
        return identity, None
    if sample.status != 500:
        raise ValueError("Unexpected response")
    start = gateway_start(body, sample, scope.end)
    return identity, normalize(scope, sample, raw, start, logs["orders"])


def _journal(private, enrollment, incident):
    raw = _read(private / "journal.json", LIMIT)
    events = json.loads(raw)
    if not isinstance(events, list) or not 1 <= len(events) <= 4096:
        raise ValueError("Missing capture journal")
    for event in events:
        if datetime.fromisoformat(event["at"]) < enrollment.started:
            raise ValueError("Capture predates enrollment")
    observed = [e for e in events if e["outcome"] == "observed"]
    grants = [e for e in observed if e["action"] == "trace_registration"]
    if len(grants) != 2 or any(g["incident"]["incident_id"] != incident for g in grants):
        raise ValueError("Unbound measured requests")
    if grants[0]["request_reference"] == grants[1]["request_reference"]:
        raise ValueError("Duplicate measured request")
    groups, measured = zip(*(_measured(private, observed, grant, enrollment.started) for grant in grants))
    return digest(raw), observed, measured, groups


def _source(root, enrollment, incident):
    private = root / "capture" / "private" / incident
    owner_raw = _read(private / "manifest.json", LIMIT)
    owner = Ownership.model_validate_json(owner_raw)
    if owner.manifest.incident_id != incident or not owner.manifest.cleaned:
        raise ValueError("Incomplete capture")
    journal, observed, measured, groups = _journal(private, enrollment, incident)
    meta = dict(ownership_sha256=digest(owner_raw), journal_sha256=journal, request_groups=groups)
    checks = [_payload(private, e) for e in observed if e["action"] == "database_readiness"]
    counts = [_payload(private, e) for e in observed if e["action"] == "dataset_check"]
    expected_checks = [b"reachable\n", b"reachable\n"]
    expected_counts = [b"0|0\n", b"0|0\n"]
    if not owner.reference_only:
        if owner.scenario == "database":
            expected_checks.insert(1, b"unavailable\n")
        else:
            expected_counts = [b"0|0\n"] + [b"1|1\n"] * 3
    if checks != expected_checks or counts != expected_counts:
        raise ValueError("Unexpected database state")
    if owner.reference_only:
        if owner.phase != "reference_verified" or not owner.manifest.creation_started or any(measured):
            raise ValueError("Unverified reference")
        for service in ("orders", "gateway"):
            statuses = [e["request"]["status"] for e in observed if e["action"] == "get" and e["service"] == service]
            if len(statuses) < 6 or any(type(status) is not int or status != 200 for status in statuses):
                raise ValueError("Missing healthy workload")
        raw = _read(private / "reference.json", LIMIT)
        return Reference.model_validate_json(raw), None, dict(meta, capture_sha256=digest(raw), source_truth_sha256=None)
    if owner.phase != "complete":
        raise ValueError("Uncommitted capture")
    raw = _read(root / "capture" / "exports" / (incident + ".json"), LIMIT)
    bundle = Bundle.model_validate_json(raw)
    truth_raw = _read(private / "truth.json", LIMIT)
    truth = Truth.model_validate_json(truth_raw)
    expected = {"database": "database_connection_failure", "serialization": "application_exception"}[owner.scenario]
    if (digest(raw) != owner.manifest.export_sha256 or bundle.incident.incident_id != incident
            or truth.incident_id != incident or truth.evidence_sha256 != bundle.fingerprint()
            or truth.cause != expected or support(bundle)[0] != truth.cause):
        raise ValueError("Unverified cause")
    # Normalization issues new opaque IDs. Compare the original source records, not those IDs.
    def facts(source):
        return [f.model_dump(exclude={"group", "evidence_id"}) for f in source.facts]

    if (measured[0] is not None or measured[1] is None or measured[1].incident != bundle.incident
            or facts(measured[1]) != facts(bundle)):
        raise ValueError("Unbound source")
    return bundle, truth, dict(meta, capture_sha256=digest(raw), source_truth_sha256=digest(truth_raw))


def _case(root, enrollment, split, incident, limited, case_id, reference_id=None):
    evidence, truth, meta = _source(root, enrollment, incident)
    withheld = ()
    cause = None
    if isinstance(evidence, Reference):
        if limited:
            raise ValueError("A limited view must retain an HTTP error")
        kind = "healthy"
        reference_id = reference_id or new_id()
    elif limited:
        kind = "limited"
        withheld = tuple(f.evidence_id for f in evidence.facts if f.result != "response")
        evidence = Bundle(incident=evidence.incident, facts=tuple(f for f in evidence.facts if f.result == "response"))
        if support(evidence)[0] is not None:
            raise ValueError("Causal evidence remains")
    else:
        cause = truth.cause
        kind = "database" if cause == "database_connection_failure" else "serialization"
    view = View(incident_id=incident, evidence=evidence, reference_id=reference_id)
    expected = Expected(case_id=case_id, incident_id=incident, input_sha256=digest(encode(view)),
                        symptom="healthy" if kind == "healthy" else "http_error",
                        http_status=None if kind == "healthy" else 500, cause=cause,
                        causal_basis="independent" if cause else "none")
    request = prepare(view)
    case = Case(case_id=case_id, split=split, incident_group=incident, kind=kind, withheld=withheld,
                evidence_schema=evidence.version, view_sha256=expected.input_sha256,
                truth_sha256=digest(encode(expected)), request_sha256=fingerprint(request),
                estimated_input=estimate(request), **meta)
    return case, view, expected


def _implementation():
    paths = (ROOT / "agent/causal/investigator.py", Path(__file__), Path(__file__).with_name("runner.py"))
    return digest(b"".join(sha256(p.read_bytes()).digest() for p in paths))


def _check_revision(enrollment):
    if revision() != (enrollment.capture_commit, enrollment.capture_sha256):
        raise ValueError("Capture revision changed")


def _plan(root, enrollment, cases, views=None):
    wires = {c.case_id: wire_bytes(prepare(views[c.case_id] if views else load_view(root, c)))
             for c in cases}
    inputs = {c.case_id: max(c.estimated_input, len(wires[c.case_id]) + 320) for c in cases}
    reservations = {k: n + SETTINGS.max_completion_tokens for k, n in inputs.items()}
    return Draft(enrollment=enrollment, configuration=Configuration(), cases=cases,
                 split_budget={s: sum(reservations[c.case_id] for c in cases if c.split == s) for s in SPLITS},
                 implementation_sha256=_implementation(), canonical_root_sha256=digest(str(root).encode()),
                 wire_sha256={k: digest(v) for k, v in wires.items()}, reserved_inputs=inputs,
                 total_reservation=sum(reservations.values()))


def draft(root, development, held_out, limited):
    _directory(root)
    enrollment = read(root / "enrollment.json", Enrollment)
    _check_revision(enrollment)
    if (len(development) != 4 or len(held_out) != 4 or len(limited) != 2
            or len(set(development + held_out)) != 8
            or any(len(set(ids) & set(limited)) != 1 for ids in (development, held_out))):
        raise ValueError("Invalid incident allocation")
    ids = set(development + held_out)
    if ids != {p.name for p in (root / "capture" / "private").iterdir()}:
        raise ValueError("Unaccounted capture or quarantine")
    rows = []
    for split, group in zip(SPLITS, (development, held_out)):
        for incident in group:
            if not isinstance(incident, str) or not re.fullmatch(r"[0-9a-f]{12}4[0-9a-f]{3}[89ab][0-9a-f]{15}", incident):
                raise ValueError("Invalid incident ID")
            rows.append(_case(root, enrollment, split, incident, incident in limited, uuid4().hex))
    cases = tuple(sorted((r[0] for r in rows), key=lambda c: (c.split, c.case_id)))
    plan = _plan(root, enrollment, cases, {c.case_id: v for c, v, _ in rows})
    for case, view, expected in rows:
        _write_once(root / "inputs" / (case.case_id + ".json"), encode(view))
        _write_once(root / "judgments" / (case.case_id + ".json"), encode(expected))
    _write_once(root / "draft-v3.json", encode(plan))
    return plan


def load_view(root, case):
    view = read(root / "inputs" / (case.case_id + ".json"), View, case.view_sha256)
    request = prepare(view)
    if (view.incident_id != case.incident_group or fingerprint(request) != case.request_sha256
            or estimate(request) != case.estimated_input):
        raise ValueError("Unexpected request")
    return view


ORIGINAL = {
    "draft.json": "26bb954ae04cc5f28d0c050b32be592d4b18d40631f288b87fd5c6ea6179c2f2",
    "review-index.json": "02b35fa82881ccb467221fae55209a6634771de2389e46d7d1b11578c2e53178",
    "comparison-proposal.json": "5c7f13153d2076e8c00bd6132d380a39e280db380a93c326b9e541a818a1cdd3",
    "draft-v2.json": "0839f3c1c357ea194b0be793202ebed43903ac9bf2c6c69c78451a2dbedca9f9",
    "review-delta-v2.json": "ef879828526987e9498972cd69b2baeb0978e154eeac56db73c043420b4a18fc",
}


def revise(root):
    """Migrate only the reviewed package. Reuse every input, ID, judgment and assignment."""
    _directory(root)
    if (root / "manifest.json").exists() or any((root / "runs").iterdir()):
        raise ValueError("Already frozen or executed")
    original = {}
    for name, pin in ORIGINAL.items():
        raw = _read(root / name, LIMIT)
        if digest(raw) != pin:
            raise ValueError("Reviewed artifact changed")
        original[name] = json.loads(raw)
    prior = original["draft-v2.json"]
    enrollment = read(root / "enrollment.json", Enrollment)
    _check_revision(enrollment)
    if enrollment.model_dump(mode="json") != prior["enrollment"]:
        raise ValueError("Changed enrollment")
    cases = tuple(Case.model_validate_json(json.dumps(item)) for item in prior["cases"])
    for case in cases:
        view = load_view(root, case)
        judgment = read(root / "judgments" / (case.case_id + ".json"), Expected, case.truth_sha256)
        if _case(root, enrollment, case.split, case.incident_group, case.kind == "limited",
                 case.case_id, view.reference_id) != (case, view, judgment):
            raise ValueError("Capture, evidence or judgment drift")
    plan = _plan(root, enrollment, cases)
    revised = plan.model_dump(mode="json")
    changed = {}
    for key, value in revised.items():
        if key == "configuration":
            for field, setting in value.items():
                previous = prior[key].get(field)
                if setting != previous:
                    changed[f"configuration.{field}"] = {"before": previous, "after": setting}
        elif value != prior.get(key):
            changed[key] = {"before": prior.get(key), "after": value}
    allowed = {"version", "implementation_sha256", "configuration.version", "configuration.token_accounting",
               "configuration.outcome_validation", "configuration.outcome_sha256"}
    if set(changed) != allowed:
        raise ValueError("Unexpected changes to reviewed bindings")
    delta = {"version": "b6-review-delta-v3", "state": "pending_review", "original": ORIGINAL,
             "draft_sha256": digest(encode(plan)), "changed": changed}
    _write_once(root / "draft-v3.json", encode(plan))
    _write_once(root / "review-delta-v3.json", json.dumps(delta, indent=2).encode())
    return plan


def freeze(root, reviewer, approved_sha256):
    _directory(root)
    plan = read(root / "draft-v3.json", Draft, approved_sha256)
    manifest = Manifest(draft=plan, reviewer=reviewer, reviewed_sha256=approved_sha256)
    _check_revision(plan.enrollment)
    if plan.implementation_sha256 != _implementation() or plan.enrollment != read(root / "enrollment.json", Enrollment):
        raise ValueError("Unreviewed revision")
    for case in plan.cases:
        view = load_view(root, case)
        expected = read(root / "judgments" / (case.case_id + ".json"), Expected, case.truth_sha256)
        rebuilt = _case(root, plan.enrollment, case.split, case.incident_group, case.kind == "limited",
                        case.case_id, view.reference_id)
        if rebuilt != (case, view, expected):
            raise ValueError("Unreviewed evidence or judgment")
    if _plan(root, plan.enrollment, plan.cases) != plan:
        raise ValueError("Changed root or wire envelope")
    _write_once(root / "manifest.json", encode(manifest))
    return manifest


def load(root, pinned):
    _directory(root)
    manifest = read(root / "manifest.json", Manifest, pinned)
    _check_revision(manifest.draft.enrollment)
    if (manifest.draft.implementation_sha256 != _implementation()
            or manifest.draft.canonical_root_sha256 != digest(str(root).encode())):
        raise ValueError("Unapproved implementation")
    return manifest


def main():
    parser = argparse.ArgumentParser(description="Private B6 benchmark preparation. No model requests.")
    parser.add_argument("--root", type=Path, required=True)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("enroll")
    sub.add_parser("revise")
    plan = sub.add_parser("draft")
    plan.add_argument("--development", nargs=4, required=True)
    plan.add_argument("--held-out", nargs=4, required=True)
    plan.add_argument("--limited", nargs=2, required=True)
    approval = sub.add_parser("freeze")
    approval.add_argument("--reviewer", required=True)
    approval.add_argument("--approved-sha256", required=True)
    verify = sub.add_parser("verify")
    verify.add_argument("--manifest-sha256", required=True)
    args = parser.parse_args()
    try:
        if args.action == "enroll":
            print(enroll(args.root).operator)
            return
        if args.action == "revise":
            record = revise(args.root)
        elif args.action == "draft":
            record = draft(args.root, args.development, args.held_out, args.limited)
        elif args.action == "freeze":
            record = freeze(args.root, args.reviewer, args.approved_sha256)
        else:
            record = load(args.root, args.manifest_sha256)
            for case in record.draft.cases:
                load_view(args.root, case)
                read(args.root / "judgments" / (case.case_id + ".json"), Expected, case.truth_sha256)
        print(digest(encode(record)))
    except (Exception, KeyboardInterrupt):
        raise SystemExit("B6 benchmark blocked. Check private inputs and review pins.") from None


if __name__ == "__main__":
    main()
