"""B4 engineering fixtures. No real incidents, secrets, network or provider calls."""

import asyncio
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import socket

import pytest

from agent.baseline.contracts import Diagnosis, OperationalFailure
from agent.baseline.investigator import Investigation, Measurements, _demo
from agent.contracts import Usage
from agent.offline import MockProvider
from evaluation.baseline import runner
from evaluation.baseline.fixtures import engineering
from evaluation.baseline.scoring import Case, Expected, Plan, Pricing, Result, score, summarize


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def denied(*args, **kwargs):
        pytest.fail("Network attempted")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr(socket.socket, "connect", denied)
    monkeypatch.setattr(socket.socket, "connect_ex", denied)
    monkeypatch.setattr(socket, "getaddrinfo", denied)


@pytest.fixture
def dataset(tmp_path):
    tmp_path.chmod(0o700)
    plan, provider = engineering(tmp_path)
    return tmp_path, plan, provider


def subset(plan, *indices):
    return Plan.parse({**plan.model_dump(), "cases": tuple(plan.cases[i] for i in indices)})


def expected(**fields):
    incident, source, _ = _demo()
    return Expected.parse({"incident_id": incident.incident_id, "case_id": incident.incident_id,
                           "input_sha256": source.sha256, "symptom": "http_error", "http_status": 500, **fields})


def diagnosis(**fields):
    raw = json.loads(_demo()[2].text)
    return Diagnosis.parse({**raw, **fields})


def test_hand_calculated_engineering_report(dataset):
    root, plan, provider = dataset
    result = asyncio.run(runner.evaluate(root, plan, provider))
    totals = result.summary
    assert (totals.planned, totals.eligible, totals.ineligible, totals.attempted) == (12, 9, 3, 9)
    assert (totals.completed, totals.operational_failures, totals.timeouts) == (5, 4, 1)
    assert [r.eligibility for r in result.results[-3:]] == ["quarantined", "missing", "invalid_capture"]
    assert [r.case for r in result.results] == list(plan.cases)
    assert [r.execution.rejection for r in result.results[4:6]] == ["unsupported_cause", "invalid_citation"]
    assert [r.execution.failure.category for r in result.results[6:8]] == ["provider", "provider"]
    assert result.results[8].execution.diagnosis.outcome == "inconclusive"
    assert result.results[8].execution.measurements.outcomes == ("unavailable",)*6
    assert result.results[3].execution.diagnosis.observable == "http_error"
    assert not result.results[3].score.symptom and result.results[3].score.evidence_support
    for metric, value in {"symptom": (3, 8), "health_class": (4, 8), "abstention": (3, 8),
                          "causal": (0, 0), "synthetic_causal": (0, 0), "citations": (5, 6),
                          "unsupported_cause": (1, 9), "evidence_support": (4, 6), "completion": (5, 9),
                          "failure_rate": (4, 9)}.items():
        rate = getattr(totals, metric)
        assert (rate.numerator, rate.denominator) == value
    assert totals.evidence_attempts == 14 and totals.evidence_successes == 8 and totals.provider_attempts == 9
    assert totals.estimated_input > 0 and totals.reported_input is totals.reported_output is None
    assert totals.reported_total is totals.estimated_cost_usd is totals.detection_ms is None
    assert totals.elapsed.samples == totals.collection.samples == totals.provider.samples == 9
    path = root / "reports" / (plan.run_id + ".json")
    assert path.stat().st_mode & 0o077 == 0
    assert runner.Report.model_validate_json(path.read_bytes(), strict=True) == result
    text = runner.render(result)
    assert "engineering only" in text and "causal unavailable (n=0)" in text
    assert all(row.case.case_id in text for row in result.results if row.eligibility != "eligible"
               or row.execution.failure)
    assert "synthetic" in text and "%" not in text


def test_separate_cause_denominators_and_correct_abstention():
    cause = "application_exception"
    supported = diagnosis(causal_status="supported", root_cause=cause, missing=[], uncertainty=None,
                          cause_refs=["ev_0000000000000003", "ev_0000000000000007"])
    for basis in ("independent", "synthetic_test_only"):
        truth = expected(cause=cause, causal_basis=basis)
        match = score(truth, supported)
        assert match.causal == (True if basis == "independent" else None)
        assert match.synthetic_causal == (True if basis == "synthetic_test_only" else None)
        assert score(truth, diagnosis()).abstention is None
        assert score(truth, None).causal == (False if basis == "independent" else None)
        wrong = score(truth, supported.model_copy(update={"root_cause": "downstream_timeout"}))
        assert (wrong.causal, wrong.synthetic_causal) == ((False, None) if basis == "independent" else (None, False))
    no_cause = score(expected(), diagnosis())
    assert no_cause.symptom and no_cause.abstention and no_cause.causal is None
    assert not score(expected(), None).abstention
    assert not score(expected(), diagnosis(http_status=503)).symptom
    assert score(expected(), diagnosis(http_status=503)).health_class
    assert not score(expected(), diagnosis(http_status=503)).abstention
    assert score(expected(symptom="inconclusive", http_status=None), None).abstention is False


@pytest.mark.parametrize("fields", [
    {"cause": "application_exception"}, {"causal_basis": "independent"}, {"http_status": 200},
    {"symptom": "healthy"}, {"symptom": "latency", "http_status": None, "cause": "application_exception",
                             "causal_basis": "synthetic_test_only"},
    {"expected_answer": "untrusted"}, {"version": 2},
])
def test_invalid_truth_contract(fields):
    with pytest.raises(ValueError):
        expected(**fields)


def test_truth_only_read_after_execution_and_no_investigator_leak(dataset, monkeypatch):
    root, plan, provider = dataset
    events = []
    real = runner.investigate
    read = runner._read
    def track(path, limit):
        if path.parent.name == "judgments":
            events.append("truth")
        return read(path, limit)
    async def checked(incident, source, provider):
        events.append("start")
        assert not isinstance(source, Path)
        assert plan.cases[0].case_id.encode() not in source.data
        assert plan.cases[0].truth_sha256.encode() not in source.data
        assert b"symptom" not in source.data and b"root_cause" not in source.data
        value = await real(incident, source, provider)
        events.append("end")
        return value
    monkeypatch.setattr(runner, "investigate", checked)
    monkeypatch.setattr(runner, "_read", track)
    result = asyncio.run(runner.evaluate(root, subset(plan, 0, 1), provider))
    assert events == ["start", "end", "truth", "start", "end", "truth"]
    assert result.summary.completed == 2


def test_invalid_truth_after_execution_is_reported(dataset):
    root, plan, provider = dataset
    case = plan.cases[0]
    (root / "judgments" / (case.case_id + ".json")).write_text("{}")
    report = asyncio.run(runner.evaluate(root, subset(plan, 0, 1), provider))
    first = report.results[0]
    assert first.execution.diagnosis.outcome == "healthy" and first.score is None
    assert first.eligibility == "invalid_truth" and first.error == "invalid_truth"
    assert report.summary.attempted == 2 and report.summary.eligible == 1
    assert report.summary.completed == 1 and report.summary.operational_failures == 1


def test_failed_execution_retained_in_denominators(dataset, monkeypatch):
    root, plan, provider = dataset
    seen = []
    async def fail(incident, source, provider):
        seen.append(incident.incident_id)
        if len(seen) == 1:
            raise TimeoutError
        raise RuntimeError("private details")
    monkeypatch.setattr(runner, "investigate", fail)
    report = asyncio.run(runner.evaluate(root, subset(plan, 0, 1), provider))
    assert seen == [c.incident_id for c in plan.cases[:2]]
    assert [r.error for r in report.results] == ["timeout", "execution_failed"]
    assert report.summary.symptom.display() == "0/2" and report.summary.failure_rate.display() == "2/2"
    assert report.summary.timeouts == 1 and report.summary.estimated_input is None
    assert report.summary.provider_attempts is report.summary.evidence_attempts is None
    assert report.summary.elapsed.samples == 0 and "private details" not in report.model_dump_json()


def test_unverified_diagnosis_rejected(dataset, monkeypatch):
    root, plan, provider = dataset
    original = runner.investigate
    async def bad(*args):
        result = await original(*args)
        return result.model_copy(update={"request_sha256": "f"*64})
    monkeypatch.setattr(runner, "investigate", bad)
    report = asyncio.run(runner.evaluate(root, subset(plan, 0), provider))
    assert report.results[0].error == "invalid_result" and report.summary.symptom.display() == "0/1"


def test_duplicate_plan_and_scope_denied(dataset):
    root, plan, provider = dataset
    with pytest.raises(ValueError):
        subset(plan, 0, 0)
    with pytest.raises(ValueError):
        Plan.parse({**plan.model_dump(), "kind": "capture"})
    with pytest.raises(ValueError):
        asyncio.run(runner.evaluate(runner.ROOT, plan, provider))
    with pytest.raises(ValueError):
        asyncio.run(runner.evaluate(root, plan, object()))
    case = plan.cases[0]
    file = root / "exports" / (case.incident_id+".json")
    file.unlink()
    file.symlink_to(root / "judgments" / (case.case_id+".json"))
    report = asyncio.run(runner.evaluate(root, subset(plan, 0), provider))
    assert report.results[0].eligibility == "invalid_capture" and report.summary.attempted == 0


def test_no_overwrite_and_atomic_failure(dataset, monkeypatch):
    root, plan, provider = dataset
    short = subset(plan, 9)
    def fail(*args):
        raise OSError("publication interrupted")
    with monkeypatch.context() as m:
        m.setattr(runner.os, "link", fail)
        with pytest.raises(OSError):
            asyncio.run(runner.evaluate(root, short, provider))
    assert not list((root / "reports").iterdir())
    report = asyncio.run(runner.evaluate(root, short, provider))
    path = root / "reports" / (plan.run_id+".json")
    with pytest.raises(FileExistsError):
        asyncio.run(runner.evaluate(root, short, provider))
    assert path.read_bytes() == report.model_dump_json().encode()


def test_repeatability_and_case_order(tmp_path):
    reports = []
    for name in ("one", "two"):
        root = tmp_path / name
        root.mkdir(mode=0o700)
        plan, provider = engineering(root)
        reports.append(asyncio.run(runner.evaluate(root, subset(plan, 0, 1, 2, 3), provider)))
    a, b = reports
    assert a.plan == b.plan and a.implementation_sha256 == b.implementation_sha256
    assert [r.score for r in a.results] == [r.score for r in b.results]
    assert [r.execution.request_sha256 for r in a.results] == [r.execution.request_sha256 for r in b.results]
    assert a.summary.symptom.display() == b.summary.symptom.display() == "3/4"
    with pytest.raises(ValueError):
        runner.Report.parse(a.model_copy(update={"results": a.results[::-1]}))


def test_unknown_usage_never_priced():
    truth = expected()
    case = Case(case_id=truth.case_id, incident_id=truth.incident_id, input_sha256=truth.input_sha256,
                truth_sha256=sha256(truth.model_dump_json().encode()).hexdigest())
    def row(usage):
        metrics = Measurements(elapsed_ms=100, collection_ms=20, provider_ms=50, attempted_calls=1,
                               successful_calls=1, outcomes=("observed",), provider_attempts=1,
                               estimated_input=300, usage=usage, timed_out=False)
        result = Investigation(incident_id=truth.incident_id, diagnosis=None, failure=OperationalFailure(category="provider"),
                               rejection=None, request_sha256="a"*64, measurements=metrics, citations={})
        return Result(case=case, eligibility="eligible", execution=result, score=score(truth, None))
    pricing = Pricing(model="openai/gpt-oss-120b", verified_source_sha256="b"*64,
                      input_usd_per_million=Decimal("1.00"), output_usd_per_million=Decimal("2.00"))
    known = row(Usage(prompt=100, completion=20, total=120, reasoning=10))
    totals = summarize((known,), pricing=pricing)
    assert totals.estimated_cost_usd == Decimal("0.00014") and totals.reported_total == 120
    assert summarize((known,)).estimated_cost_usd is None
    assert summarize((row(Usage(prompt=0, completion=0, total=0)),), pricing=pricing).estimated_cost_usd == 0
    missing = summarize((known, row(Usage(prompt=5))), pricing=pricing)
    assert missing.reported_input == 105 and missing.reported_output is None
    assert missing.reported_total is missing.estimated_cost_usd is None
    assert summarize((row(Usage(prompt=10, completion=4, total=12, malformed=True)),), pricing=pricing).estimated_cost_usd is None
    assert summarize((row(Usage(prompt=10, completion=4, total=12)),), pricing=pricing).estimated_cost_usd is None


def test_failed_and_ineligible_never_receive_credit(dataset):
    root, plan, provider = dataset
    result = asyncio.run(runner.evaluate(root, subset(plan, 9, 10, 11), provider))
    assert [row.eligibility for row in result.results] == ["quarantined", "missing", "invalid_capture"]
    assert all(row.score is None and row.execution is None for row in result.results)
    assert result.summary.provider_attempts == 0 and result.summary.completion.denominator == 0
    assert result.summary.symptom.display() == "unavailable (n=0)"
    assert result.summary.reported_input is None


def test_truth_cannot_be_swapped_even_if_digest_is_replaced(dataset):
    root, plan, provider = dataset
    a, b = plan.cases[:2]
    target = root / "judgments" / (a.case_id + ".json")
    target.write_bytes((root / "judgments" / (b.case_id + ".json")).read_bytes())
    swapped = a.model_copy(update={"truth_sha256": sha256(target.read_bytes()).hexdigest()})
    plan = Plan.parse({**plan.model_dump(), "cases": (swapped,)})
    result = asyncio.run(runner.evaluate(root, plan, provider))
    assert result.results[0].eligibility == "invalid_truth" and result.results[0].score is None


def test_failed_publication_never_replaces_a_racing_report(dataset, monkeypatch):
    root, plan, provider = dataset
    original = runner.os.link
    def race(pending, destination):
        Path(destination).write_text("existing")
        original(pending, destination)
    monkeypatch.setattr(runner.os, "link", race)
    with pytest.raises(FileExistsError):
        asyncio.run(runner.evaluate(root, subset(plan, 9), provider))
    path, = (root / "reports").iterdir()
    assert path.read_text() == "existing"
