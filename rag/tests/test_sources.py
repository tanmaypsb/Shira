"""Synthetic Git fixtures exercise policy and exact provenance."""

from pathlib import Path
import subprocess

import pytest

from rag.policy import CODE_PATHS, CorpusPolicy, ReviewedDocument, ReviewedSource
from rag.sources import GitCorpus


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def put(repo, path, text):
    target = repo / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")


def commit(repo, message):
    git(repo, "-c", "user.name=Shira Test", "-c", "user.email=fixture@example.invalid",
        "commit", "-qm", message)
    return git(repo, "rev-parse", "HEAD")


@pytest.fixture
def repo(tmp_path: Path):
    git(tmp_path, "init", "-q")
    return tmp_path


def test_snapshot_and_history_read_only_allowlisted_objects(repo):
    path = CODE_PATHS[0]
    put(repo, path, "# Synthetic Python example\nvalue = 1\n")
    put(repo, ".env", "PRIVATE_VALUE=excluded\n")
    put(repo, "apps/orders/app/main.py", "simulated_fault = 1\n")
    git(repo, "add", "--", path, ".env", "apps/orders/app/main.py")
    first = commit(repo, "Synthetic initial application")
    put(repo, path, "# Synthetic Python example\nvalue = 2\n")
    git(repo, "add", "--", path)
    second = commit(repo, "Synthetic reviewed change")
    put(repo, path, "uncommitted = 99\n")
    approved = ReviewedSource(path, git(repo, "rev-parse", f"{second}:{path}"))
    policy = CorpusPolicy(second, (second,), sources=(approved,))
    sources = list(GitCorpus(repo, policy).sources())
    subdir = GitCorpus(repo / "apps/gateway/app", policy)
    assert subdir.root == repo.resolve()
    assert list(subdir.sources()) == sources
    assert not subdir.exclusions
    assert [source.kind for source in sources] == ["code", "git_commit", "git_diff"]
    assert sources[0].text.endswith("value = 2\n")
    assert sources[-1].details["parent_revision"] == first
    assert sources[-1].diff_lines == ((1, 1), (2, None), (None, 2))
    assert sources[-1].text.endswith("-value = 1\n+value = 2\n")
    assert all(source.path in {None, path} for source in sources)


def test_unapproved_docs_are_empty_and_approved_docs_are_blob_specific(repo):
    runbook = "docs/runbooks/sample.md"
    report = "docs/incidents/sample.md"
    put(repo, runbook, "# Synthetic runbook example\nCheck a status.\n")
    put(repo, report, "# Synthetic incident example\nStatus returned.\n")
    git(repo, "add", "--", runbook, report)
    initial = commit(repo, "Synthetic documentation")
    approved = (
        ReviewedDocument(runbook, git(repo, "rev-parse", f"{initial}:{runbook}"), "gateway"),
        ReviewedDocument(report, git(repo, "rev-parse", f"{initial}:{report}"), "orders", "synthetic-1"),
    )
    assert not list(GitCorpus(repo, CorpusPolicy(initial, ())).sources())
    sources = list(GitCorpus(repo, CorpusPolicy(initial, (), approved)).sources())
    assert [source.kind for source in sources] == ["runbook", "incident"]
    assert sources[-1].details["incident_id"] == "synthetic-1"
    put(repo, runbook, "# Unreviewed edit\n")
    git(repo, "add", "--", runbook)
    changed = commit(repo, "Synthetic documentation edit")
    assert [s.kind for s in GitCorpus(repo, CorpusPolicy(changed, (), approved)).sources()] == ["incident"]


@pytest.mark.parametrize("path", ["evaluation/benchmark.jsonl", "docs/runbooks/../x.md",
                                 "docs/incidents/.hidden.md", "docs/runbooks/fixtures/sample.md"])
def test_document_approval_rejects_outside_paths(path):
    with pytest.raises(ValueError):
        ReviewedDocument(path, "a" * 40)


@pytest.mark.parametrize("text", [
    'password = "fake-password-for-test"',
    "token: github_pat_syntheticexamplelongenough",
    "dsn: postgres://demo:fake-value@example.invalid/db",
    "correct_fix: synthetic evaluation",
    "Synthetic test fixture",
    "scenario synthetic-held-out-8",
])
def test_sensitive_and_evaluation_content_fails_closed(text):
    policy = CorpusPolicy(held_out_terms=("SYNTHETIC-HELD-OUT-8",))
    assert not policy.permits_text(text)
    assert policy.permits_text("POSTGRES_PASSWORD: ${POSTGRES_PASSWORD}")


def test_symlink_and_historical_secret_are_excluded(repo):
    path = CODE_PATHS[0]
    put(repo, path, "password = 'synthetic_old_secret'\n")
    git(repo, "add", "--", path)
    commit(repo, "Synthetic initial revision")
    (repo / path).unlink()
    (repo / path).symlink_to("/synthetic/destination")
    git(repo, "add", "--", path)
    revision = commit(repo, "Synthetic reviewed revision")
    approved = ReviewedSource(path, git(repo, "rev-parse", f"{revision}:{path}"))
    corpus = GitCorpus(repo, CorpusPolicy(revision, (revision,), sources=(approved,)))
    assert [s.kind for s in corpus.sources()] == ["git_commit"]
    assert {item.reason for item in corpus.exclusions} == {"non_regular_file"}
    (repo / path).unlink()
    put(repo, path, "value = 1\n")
    git(repo, "add", "--", path)
    clean = commit(repo, "Synthetic safe revision")
    approved = ReviewedSource(path, git(repo, "rev-parse", f"{clean}:{path}"))
    corpus = GitCorpus(repo, CorpusPolicy(clean, (revision,), sources=(approved,)))
    assert [s.kind for s in corpus.sources()] == ["code", "git_commit"]
    assert {item.reason for item in corpus.exclusions} == {"non_regular_file", "credential_marker"}


@pytest.mark.parametrize("text", [
    "token: fake-local-demo-value",
    "password:\n  synthetic-continuation",
    "api_key: |\n  synthetic-block",
    "dsn: postgres://${DB_USER}:fake-db-password@example.invalid/db",
    "dsn: postgres://demo:${DB_PASSWORD:-synthetic-fallback}@example.invalid/db",
    "Authorization: Bearer synthetic-example-token",
])
def test_secret_variants_are_rejected_without_returning_values(text):
    assert CorpusPolicy().exclusion_reason(text) == "credential_marker"


def test_placeholders_remain_eligible():
    assert CorpusPolicy().permits_text("postgres://${DB_USER}:${DB_PASSWORD}@example.invalid/db")


def test_invalid_repository_paths_fail_explicitly(tmp_path):
    with pytest.raises(ValueError, match="Git worktree"):
        GitCorpus(tmp_path)
    with pytest.raises(ValueError, match="existing directory"):
        GitCorpus(tmp_path / "missing")
    file = tmp_path / "file"
    file.touch()
    with pytest.raises(ValueError, match="existing directory"):
        GitCorpus(file)


def test_changed_blob_requires_new_approval(repo):
    path = CODE_PATHS[0]
    put(repo, path, "value = 1\n")
    git(repo, "add", "--", path)
    first = commit(repo, "Synthetic first snapshot")
    old = ReviewedSource(path, git(repo, "rev-parse", f"{first}:{path}"))
    put(repo, path, "value = 2\n")
    git(repo, "add", "--", path)
    next_revision = commit(repo, "Synthetic changed snapshot")
    corpus = GitCorpus(repo, CorpusPolicy(next_revision, (), sources=(old,)))
    assert not list(corpus.sources())
    assert [(item.path, item.reason) for item in corpus.exclusions] == [(path, "unapproved_blob")]
    with_history = GitCorpus(repo, CorpusPolicy(next_revision, (next_revision,), sources=(old,)))
    assert [source.kind for source in with_history.sources()] == ["git_commit"]
    new = ReviewedSource(path, git(repo, "rev-parse", f"{next_revision}:{path}"))
    corpus = GitCorpus(repo, CorpusPolicy(next_revision, (), sources=(new,)))
    assert [source.text for source in corpus.sources()] == ["value = 2\n"]
    assert not corpus.exclusions


def test_rejected_content_reports_only_safe_metadata(repo):
    path = CODE_PATHS[0]
    put(repo, path, "token: synthetic-sensitive-value\n")
    git(repo, "add", "--", path)
    revision = commit(repo, "Synthetic test fixture")
    approved = ReviewedSource(path, git(repo, "rev-parse", f"{revision}:{path}"))
    corpus = GitCorpus(repo, CorpusPolicy(revision, (revision,), sources=(approved,)))
    assert not list(corpus.sources())
    assert [item.reason for item in corpus.exclusions] == ["credential_marker", "evaluation_marker"]
    assert "synthetic-sensitive-value" not in repr(corpus.exclusions)
    assert "Synthetic test fixture" not in repr(corpus.exclusions)


@pytest.mark.parametrize("ranges", [((0, 1),), ((2, 1),), ((1, 3), (3, 4))])
def test_invalid_ranges_are_rejected(ranges):
    with pytest.raises(ValueError, match="inclusive"):
        ReviewedSource(CODE_PATHS[0], "a" * 40, ranges=ranges)


def test_orders_requires_selection_and_excludes_controls(repo):
    path = "apps/orders/app/main.py"
    put(repo, path, "value = 1\nfault_controller = None\nvalue = 2\n")
    git(repo, "add", "--", path)
    revision = commit(repo, "Synthetic mixed source")
    blob = git(repo, "rev-parse", f"{revision}:{path}")
    with pytest.raises(ValueError, match="specific reviewed"):
        ReviewedSource(path, blob)
    with pytest.raises(ValueError, match="outside"):
        ReviewedSource("apps/orders/app/fault_control.py", blob, ranges=((1, 1),))
    for ranges, reason in [(((1, 2),), "fault_control_marker"), (((1, 4),), "range_out_of_bounds")]:
        source = ReviewedSource(path, blob, ranges=ranges)
        corpus = GitCorpus(repo, CorpusPolicy(revision, (), sources=(source,)))
        assert not list(corpus.sources())
        assert corpus.exclusions[0].reason == reason
    approved = ReviewedSource(path, blob, ranges=((1, 1), (3, 3)))
    corpus = GitCorpus(repo, CorpusPolicy(revision, (revision,), sources=(approved,)))
    sources = list(corpus.sources())
    assert [s.text for s in sources if s.kind == "code"] == ["value = 1\n", "value = 2\n"]
    assert [s.line_offset for s in sources if s.kind == "code"] == [0, 2]
    assert all(s.kind != "git_diff" for s in sources)


def test_symbol_approval_is_exact_and_requires_unambiguous_definitions(repo):
    path = CODE_PATHS[0]
    put(repo, path, "class Service:\n    @staticmethod\n    def first():\n        return 1\n"
                   "    def second():\n        return 2\n")
    git(repo, "add", "--", path)
    revision = commit(repo, "Synthetic class")
    blob = git(repo, "rev-parse", f"{revision}:{path}")
    approved = ReviewedSource(path, blob, symbols=("Service.first",))
    corpus = GitCorpus(repo, CorpusPolicy(revision, (), sources=(approved,)))
    source, = corpus.sources()
    assert source.line_offset == 1
    assert source.symbol_prefix == "Service"
    assert source.text == "    @staticmethod\n    def first():\n        return 1\n"
    for symbols in [("Service.missing",), ("Service", "Service.first")]:
        approved = ReviewedSource(path, blob, symbols=symbols)
        corpus = GitCorpus(repo, CorpusPolicy(revision, (), sources=(approved,)))
        assert not list(corpus.sources())
        assert corpus.exclusions[0].reason == "invalid_symbol_selection"


def test_cli_rejects_invalid_repository_before_ingestion(tmp_path, monkeypatch, capsys):
    import sys
    import rag.__main__ as cli

    monkeypatch.setattr(sys, "argv", ["rag", "--repo", str(tmp_path), "--show-policy"])
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 2
    assert "Git worktree" in capsys.readouterr().err


def test_git_ignore_preserves_examples_and_evaluation_datasets(repo):
    ignore = Path(__file__).resolve().parents[2] / ".gitignore"
    (repo / ".gitignore").write_bytes(ignore.read_bytes())
    ignored = (
        "data/ground_truth.jsonl", "fault-injector/data/local.jsonl", "rag/.venv/bin/python",
        "rag/.venv-python/runtime",
        "rag/.tokenizers/model.json", "rag/.cache/huggingface/model", "model-cache/file",
        "example.safetensors", ".env.local", ".env.production", "private.env", "local.key",
        "AGENTS.md:Zone.Identifier", "evaluation/generated.jsonl", "value.json",
    )
    preserved = (
        ".env.example", "evaluation/benchmark.jsonl", "evaluation/detection_events.jsonl",
        "evaluation/metric_trial_observations.jsonl", "evaluation/window_observations.jsonl",
    )
    assert set(git(repo, "check-ignore", "--no-index", "--", *ignored, *preserved).splitlines()) == set(ignored)
