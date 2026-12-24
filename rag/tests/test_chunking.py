"""Synthetic tokenizer and documents for chunking tests."""

from hashlib import sha256

import pytest

import rag.budget as budgets
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import BertPreTokenizer
from tokenizers.processors import TemplateProcessing

from rag.budget import TokenBudget, TokenLimits
from rag.chunking import chunk_source
from rag.sources import Source, source_lines


@pytest.fixture
def tokenizer(monkeypatch):
    model = WordLevel({"[UNK]": 0, "[CLS]": 1, "[SEP]": 2}, unk_token="[UNK]")
    tokenizer = Tokenizer(model)
    tokenizer.pre_tokenizer = BertPreTokenizer()
    tokenizer.post_processor = TemplateProcessing(
        single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B:1 [SEP]:1",
        special_tokens=[("[CLS]", 1), ("[SEP]", 2)],
    )
    # Only the synthetic fixture is trusted inside this test's monkeypatch scope.
    monkeypatch.setattr(budgets, "TOKENIZER_CONFIG_SHA256", sha256(tokenizer.to_str().encode()).hexdigest())
    return tokenizer


def test_paired_budget_counts_special_tokens_and_reserved_query(tokenizer):
    budget = TokenBudget(tokenizer, tokenizer, TokenLimits(chunk=32, pair=12, query=4))
    assert budget.fits("a b c d e")
    assert not budget.fits("a b c d e f")
    assert budget.fits_pair("a b c d", "a b c d e")
    assert not budget.fits_pair("a b c d", "a b c d e f")
    assert not budget.fits_pair("a b c d e", "x")


def test_embedding_budget_counts_e5_prefix(tokenizer):
    budget = TokenBudget(tokenizer, tokenizer, TokenLimits(embedding=7))
    assert budget.fits("a b c")
    assert not budget.fits("a b c d")


def test_reject_truncation_and_impossible_limits(tokenizer):
    with pytest.raises(ValueError):
        TokenLimits(pair=513)
    with pytest.raises(ValueError):
        TokenBudget(tokenizer, tokenizer, TokenLimits(pair=7, query=4))
    tokenizer.enable_truncation(10)
    with pytest.raises(ValueError, match="untruncated"):
        TokenBudget(tokenizer, tokenizer)


def test_decorators_symbols_and_exact_crlf_source(tokenizer):
    text = "class Café:\r\n    @staticmethod\r\n    async def serve():\r\n        return 'é'\r\n"
    source = Source(text, "code", "a" * 40, "apps/gateway/app/main.py", "gateway")
    documents = list(chunk_source(source, TokenBudget(tokenizer, tokenizer)))
    assert [doc.metadata["symbol"] for doc in documents] == ["Café", "Café.serve"]
    method = documents[1]
    assert method.metadata["service"] == "gateway"
    assert method.metadata["revision"] == "a" * 40
    assert method.metadata["line_start"] == 2
    assert method.metadata["line_end"] == 4
    assert method.page_content == "".join(source_lines(text)[1:4])
    assert method.id == list(chunk_source(source, TokenBudget(tokenizer, tokenizer)))[1].id


def test_large_function_keeps_symbol_and_partial_line_columns(tokenizer):
    text = "def f():\n    return " + "+".join(["1"] * 35) + "\n"
    budget = TokenBudget(tokenizer, tokenizer, TokenLimits(chunk=16))
    documents = list(chunk_source(Source(text, "code", "a" * 40), budget))
    assert len(documents) > 3
    assert "".join(doc.page_content for doc in documents) == text
    for doc in documents:
        assert budget.fits(doc.page_content)
        assert doc.metadata["symbol"] == "f"
    assert any(doc.metadata["column_start"] > 1 for doc in documents)
    assert len({doc.id for doc in documents}) == len(documents)


def test_invalid_python_is_rejected(tokenizer):
    with pytest.raises(ValueError, match="malformed Python"):
        list(chunk_source(Source("def f(", "code", "a" * 40), TokenBudget(tokenizer, tokenizer)))


def test_markdown_headings_paragraphs_and_fences(tokenizer):
    text = "# Overview\nRead this.\n\n```python\n# code comment\n\nprint('synthetic')\n```\n"
    source = Source(text, "runbook", "a" * 40)
    docs = list(chunk_source(source, TokenBudget(tokenizer, tokenizer)))
    assert len(docs) == 2
    assert [doc.metadata["heading"] for doc in docs] == ["Overview", "Overview"]
    assert docs[1].metadata["line_start"] == 4
    assert docs[1].metadata["line_end"] == 8


def test_config_boundaries(tokenizer):
    source = Source("server:\n  port: 8080\nclient:\n  timeout: 2", "config", "a" * 40)
    docs = list(chunk_source(source, TokenBudget(tokenizer, tokenizer)))
    assert [doc.metadata["heading"] for doc in docs] == ["server:", "client:"]
    assert docs[-1].metadata["line_end"] == 4


def test_git_diff_chunks_keep_both_sides_and_unique_ids(tokenizer):
    source = Source(
        " context\n-old value\n+new value\n",
        "git_diff", "a" * 40, "apps/gateway/app/main.py", "gateway",
        {"parent_revision": "b" * 40}, ((5, 5), (6, None), (None, 6)),
    )
    budget = TokenBudget(tokenizer, tokenizer, TokenLimits(chunk=7))
    docs = list(chunk_source(source, budget))
    assert "".join(doc.page_content for doc in docs) == source.text
    removed = next(doc for doc in docs if doc.page_content.startswith("-"))
    added = next(doc for doc in docs if doc.page_content.startswith("+"))
    assert removed.metadata["old_revision"] == "b" * 40
    assert added.metadata["new_revision"] == "a" * 40
    assert removed.metadata["old_path"] == source.path
    assert removed.metadata["old_line_start"] == 6
    assert removed.metadata["old_line_end"] == 6
    assert all("column_start" not in doc.metadata and "column_end" not in doc.metadata for doc in docs)
    assert removed.metadata["new_line_start"] is None
    assert added.metadata["old_path"] is None
    assert added.metadata["new_path"] == source.path
    assert added.metadata["new_line_end"] == 6
    assert len({doc.id for doc in docs}) == len(docs)


def test_cli_counts_empty_knowledge_sources(tokenizer, tmp_path, monkeypatch, capsys):
    import json
    import sys

    import rag.__main__ as cli

    tokenizer_file = tmp_path / "synthetic_tokenizer.json"
    tokenizer.save(str(tokenizer_file))
    monkeypatch.setattr(budgets, "TOKENIZER_FILE_SHA256", sha256(tokenizer_file.read_bytes()).hexdigest())
    import subprocess
    from rag.policy import CODE_PATHS, CorpusPolicy, ReviewedSource

    def git(*args):
        return subprocess.check_output(["git", "-C", str(tmp_path), *args], text=True).strip()

    git("init", "-q")
    path = CODE_PATHS[0]
    file = tmp_path / path
    file.parent.mkdir(parents=True)
    file.write_text("# Synthetic code example\nvalue = 1\n")
    git("add", "--", path)
    git("-c", "user.name=Shira Test", "-c", "user.email=fixture@example.invalid",
        "commit", "-qm", "Synthetic reviewed change")
    revision = git("rev-parse", "HEAD")
    approved = ReviewedSource(path, git("rev-parse", f"{revision}:{path}"))
    monkeypatch.setattr(cli, "CorpusPolicy", lambda: CorpusPolicy(revision, (revision,), sources=(approved,)))
    monkeypatch.setattr(sys, "argv", [
        "rag", "--e5-tokenizer", tokenizer_file.name, "--minilm-tokenizer", tokenizer_file.name,
    ])
    monkeypatch.chdir(tmp_path)
    cli.main()
    data = json.loads(capsys.readouterr().out)
    monkeypatch.chdir(file.parent)
    cli.main()
    assert json.loads(capsys.readouterr().out) == data
    assert not data["exclusions"]
    assert data["chunks"]["runbook"] == data["chunks"]["incident"] == 0
    assert data["chunks"]["code"] > 0
    assert data["chunks"]["git_diff"] > 0


def test_tokenizer_identity_and_special_tokens(tokenizer, tmp_path):
    path = tmp_path / "synthetic.json"
    tokenizer.save(str(path))
    with pytest.raises(ValueError, match="approved model revision"):
        TokenBudget.from_files(path, path)
    unrelated = Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    with pytest.raises(ValueError, match="special tokens"):
        TokenBudget(unrelated, unrelated)
    tokenizer.normalizer = None
    tokenizer.pre_tokenizer = None
    with pytest.raises(ValueError, match="Unapproved tokenizer"):
        TokenBudget(tokenizer, tokenizer)


def test_impossible_chunk_cap_fails_at_construction(tokenizer):
    with pytest.raises(ValueError, match="prefix"):
        TokenBudget(tokenizer, tokenizer, TokenLimits(chunk=4))
    with pytest.raises(ValueError, match="integers"):
        TokenLimits(chunk=8.5)


def test_selected_method_retains_original_coordinates(tokenizer):
    text = "    @staticmethod\n    def first():\n        return 1\n"
    source = Source(text, "code", "a" * 40, line_offset=41, symbol_prefix="Service")
    doc, = chunk_source(source, TokenBudget(tokenizer, tokenizer))
    assert doc.metadata["symbol"] == "Service.first"
    assert (doc.metadata["line_start"], doc.metadata["line_end"]) == (42, 44)
    assert doc.page_content == text


def test_long_line_has_bounded_probes_and_exact_citations(tokenizer):
    from rag.chunking import MAX_PROBE_CHARS

    text = "é+" * 8192
    budget = TokenBudget(tokenizer, tokenizer, TokenLimits(chunk=128))
    probes = []

    class CountingBudget:
        def fits(self, passage):
            probes.append(len(passage))
            return budget.fits(passage)

    docs = list(chunk_source(Source(text, "config", "a" * 40), CountingBudget()))
    assert max(probes) <= MAX_PROBE_CHARS
    assert "".join(doc.page_content for doc in docs) == text
    for doc in docs:
        assert budget.fits(doc.page_content)
        assert doc.metadata["line_start"] == doc.metadata["line_end"] == 1
        assert text[doc.metadata["column_start"] - 1:doc.metadata["column_end"]] == doc.page_content


def test_nested_symbols_and_stable_ids(tokenizer):
    source = Source("def outer():\n    def inner():\n        return 1\n    return inner()\n", "code", "a" * 40)
    budget = TokenBudget(tokenizer, tokenizer)
    docs = list(chunk_source(source, budget))
    assert [doc.metadata["symbol"] for doc in docs] == ["outer", "outer.inner", "outer"]
    assert docs == list(chunk_source(source, budget))
    assert len({doc.id for doc in docs}) == len(docs)
