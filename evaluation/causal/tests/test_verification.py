"""Post-execution coexistence checks with synthetic roots and mocked HTTP only."""

import asyncio
from datetime import timedelta
from uuid import uuid4

import pytest

from agent.tests.test_groq import wire  # noqa: F401
from evaluation.causal import benchmark as b, runner as v3
from evaluation.causal.candidate import live, paired, runner, verification
from evaluation.causal.tests.test_benchmark import answers, cases, frozen  # noqa: F401
from evaluation.causal.tests.test_candidate_live import invalid, response
from evaluation.causal.tests.test_causal import offline  # noqa: F401
from evaluation.causal.tests.test_paired import install, run_base, run_candidate, setup  # noqa: F401


@pytest.fixture
def development(setup):
    s = setup
    root, pin = s.common[:2]
    profile = b.digest(b.encode(runner.profile(s.manifest.draft, live=True)))
    _, selected, _, _, pairs = live._preflight(root, pin, profile)
    total = sum(item.reservation for pair in pairs for item in pair)
    auth = live.Authorization(version="b6-langgraph-authorization-v1", authorization_id=uuid4().hex,
                              manifest_sha256=pin, profile_sha256=profile, split="development",
                              free_plan_verified=True, zero_cost_verified=True, checked_at=s.clock.utc(),
                              expires_at=s.clock.utc() + timedelta(minutes=30), available_requests=8,
                              available_tokens=total, authorized_requests=8, authorized_tokens=total)
    path = root / "dev-auth.json"
    b._write_once(path, b.encode(auth))
    data = answers(root, s.manifest)
    for case in selected:
        answer = data[case.kind][2]
        if case.kind == "database":
            s.responses.append(invalid(answer))
        s.responses.append(response(answer))
    s.report = asyncio.run(live.live(root, pin, profile, path, b.digest(b.encode(auth))))
    s.args = (root, pin, profile, b.digest(b.encode(auth)), b.digest(b.encode(s.report)))
    s.directory = root / "runs/candidate"
    s.child = s.directory / "held-out"
    s.dev_cases = selected
    return s


@pytest.fixture
def coexist(development):
    s = development
    install(s)
    run_base(s)
    run_candidate(s)
    s.pins = verification.PairPins(*s.common[2:], *s.baseline_pins, *s.candidate_pins)
    return s


def snapshot(root):
    return {p: (p.stat().st_mode, p.stat().st_mtime_ns, b.digest(p.read_bytes()) if p.is_file() else None)
            for p in root.rglob("*")}


def test_development_only_preserves_original_contract(development):
    s = development
    before = snapshot(s.root)
    assert verification.verify_development(*s.args) == live.verify_report(*s.args) == s.report
    assert snapshot(s.root) == before
    assert len(s.calls) == 5


def test_coexistence_requires_verified_pair_once(coexist, monkeypatch):
    s = coexist
    with pytest.raises(ValueError, match="Unexpected execution inventory"):
        live.verify_report(*s.args)
    with pytest.raises(ValueError, match="requires independent pins"):
        verification.verify_development(*s.args)
    before = snapshot(s.root)
    checked = []
    original = paired.compare

    def compare(*args):
        checked.append(args)
        assert len(checked) == 1
        return original(*args)

    monkeypatch.setattr(paired, "compare", compare)
    assert verification.verify_development(*s.args, pair_pins=s.pins) == s.report
    assert checked == [s.common + s.baseline_pins + s.candidate_pins]
    assert snapshot(s.root) == before and len(s.calls) == 13


@pytest.mark.parametrize("issue", ["file", "directory", "malformed", "unauthorized", "symlink", "dangling"])
def test_unapproved_inventory(development, issue):
    s = development
    if issue == "file":
        b._write_once(s.directory / "unexpected.json", b"{}")
    elif issue == "directory":
        (s.directory / "unexpected").mkdir(mode=0o700)
    elif issue == "malformed":
        b._write_once(s.child, b"{}")
    elif issue == "unauthorized":
        s.child.mkdir(mode=0o700)
    else:
        s.child.symlink_to(s.root / ("registry" if issue == "symlink" else "absent"))
    with pytest.raises(ValueError):
        verification.verify_development(*s.args)


@pytest.mark.parametrize("issue", ["sibling", "child_extra", "child_symlink", "receipt_symlink", "held_receipt",
                                   "dev_receipt", "dev_claim", "dev_registry", "held_registry", "pair_copy",
                                   "bad_mode", "wrong_profile", "wrong_pair", "wrong_manifest", "wrong_report"])
def test_strict_coexistence(coexist, issue):
    s = coexist
    args = list(s.args)
    pins = s.pins
    case = s.dev_cases[0]
    held = s.data[s.order[0]][0]
    if issue == "sibling":
        (s.directory / "unexpected").mkdir(mode=0o700)
    elif issue == "child_extra":
        b._write_once(s.child / "extra.json", b"{}")
    elif issue == "child_symlink":
        target = s.root / "moved"
        s.child.rename(target)
        s.child.symlink_to(target)
    elif issue == "receipt_symlink":
        path = live._receipt_path(s.directory, case, 0)
        target = s.root / "copy.json"
        path.rename(target)
        path.symlink_to(target)
    elif issue == "held_receipt":
        live._receipt_path(s.child, held, 0).write_bytes(b"{}")
    elif issue == "dev_receipt":
        live._receipt_path(s.directory, case, 0).write_bytes(b"{}")
    elif issue == "dev_claim":
        live._claim_path(s.directory, case, 0).write_bytes(b"{}")
    elif issue in ("dev_registry", "held_registry"):
        group = case.incident_group if issue == "dev_registry" else held.incident_group
        (v3.REGISTRY / ("candidate-" + group + ".started")).write_bytes(b"{}")
    elif issue == "pair_copy":
        paired._pair_path(s.common[1]).write_bytes(b"{}")
    elif issue == "bad_mode":
        s.child.chmod(0o755)
    elif issue == "wrong_profile":
        pins = pins._replace(candidate_profile="0" * 64)
    elif issue == "wrong_pair":
        pins = pins._replace(pair="0" * 64)
    elif issue == "wrong_manifest":
        args[1] = "0" * 64
    else:
        pins = pins._replace(candidate_report="0" * 64)
    before = snapshot(s.root)
    with pytest.raises(ValueError):
        verification.verify_development(*args, pair_pins=pins)
    assert snapshot(s.root) == before and len(s.calls) == 13
