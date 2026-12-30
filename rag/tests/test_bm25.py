"""Synthetic lexical fixtures. Live corpus checks run in test_dense_integration."""

import asyncio
from hashlib import sha256
import json
from math import isfinite, nextafter
from sys import float_info
import sys
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import UUID

from langchain_core.documents import Document
from langchain_core.tracers.langchain import LangChainTracer
from langsmith import tracing_context
from langsmith.utils import tracing_is_enabled
import pytest
from qdrant_client import QdrantClient

from rag import __main__ as cli, bm25, embeddings, index
from rag.bm25 import BM25Index
from rag.corpus import FILTER_FIELDS, IndexErrorState
from rag.lexical import tokenize
from rag.retriever import BM25Retriever
from rag.tests.test_sources import repo  # noqa: F401


def document(number, text, **metadata):
    return Document(
        id=str(UUID(int=number)), page_content=text,
        metadata={"content_sha256": sha256(text.encode()).hexdigest(), **metadata},
    )


@pytest.fixture
def build(monkeypatch):
    def make(*documents, snapshot="synthetic", **options):
        monkeypatch.setattr(bm25, "approved_documents", lambda corpus, budget: list(documents))
        corpus = SimpleNamespace(policy=SimpleNamespace(snapshot=snapshot))
        return BM25Index(corpus, None, **options)

    return make


@pytest.mark.parametrize(("text", "expected"), [
    ("Why is it slow?", ["why", "is", "it", "slow"]),
    ("list_orders", ["list_orders", "list", "orders"]),
    ("HTTPStatusCode", ["httpstatuscode", "http", "status", "code"]),
    ("HTTP_422", ["http_422", "http", "422"]),
    ("Error409", ["error409", "409"]),
    ("GET /orders/{order_id}", ["get", "/orders/{order_id}", "orders", "{order_id}", "order_id", "order", "id"]),
    ("apps/orders/app/main.py", ["apps/orders/app/main.py", "apps", "orders", "app", "main.py", "main", "py"]),
    ("PAYMENTS_URL", ["payments_url", "payments", "url"]),
    ("service.name", ["service.name", "service", "name"]),
    ("httpx.AsyncClient", ["httpx.asyncclient", "httpx", "asyncclient", "async", "client"]),
    ("docker-compose.yml", ["docker-compose.yml", "docker", "compose", "yml"]),
    ("GET get get", ["get", "get", "get"]),
    ("stock_stock", ["stock_stock", "stock"]),
])
def test_technical_tokens(text, expected):
    assert tokenize(text) == tokenize(text) == expected


def test_expansion_bounded_per_lexeme():
    key = "_".join(f"part{i}" for i in range(200))
    tokens = tokenize(key + " GET")
    assert len(tokens) == 17 and tokens[0] == key and tokens[-1] == "get"


def test_technical_matches_and_citations(build):
    source = document(
        1, 'def reserve_stock(): GET /stock/{sku} HTTPError409',
        service="inventory", path="apps/inventory/app/main.py", symbol="reserve_stock",
        line_start=80, line_end=96, revision="synthetic", source_type="code",
    )
    sparse = build(source, document(2, "unrelated"), document(3, "other"))
    for query in ("reserve_stock", "reserve", "GET /stock/{sku}", "409", "main.py", "inventory"):
        results = sparse.search(query)
        assert [doc.id for doc in results] == [source.id]
        assert results[0].page_content == source.page_content
        assert results[0].metadata == {**source.metadata, "score": results[0].metadata["score"]}
    assert "score" not in source.metadata
    assert sparse.search("reserve reserve") == sparse.search("reserve")


def test_corpus_identity_and_ties_are_order_independent(build):
    first, second = document(1, "alpha"), document(2, "alpha")
    one = build(first, second)
    two = build(second, first)
    assert one.corpus_identity == two.corpus_identity
    assert one.search("alpha") == two.search("alpha")
    assert one.search("alpha", top_k=1)[0].id == first.id
    assert one.corpus_identity != build(first, document(2, "beta")).corpus_identity
    assert one.corpus_identity != build(first, second, snapshot="other").corpus_identity
    assert one.corpus_identity != build(first, document(2, "alpha", line_start=3)).corpus_identity


def test_reject_duplicate_invalid_and_tampered_documents(build):
    original = document(1, "alpha")
    with pytest.raises(ValueError, match="Duplicate"):
        build(original, document(1, "other"))
    with pytest.raises(ValueError, match="UUID"):
        build(original.model_copy(update={"id": "invalid"}))
    with pytest.raises(ValueError, match="fingerprint"):
        build(original.model_copy(update={"page_content": "changed"}))
    with pytest.raises(ValueError, match="tokens"):
        build(document(2, "!!!"))


@pytest.mark.parametrize("exclusions", [[], ["synthetic exclusion"]])
def test_empty_or_excluded_corpus_fails_closed(exclusions):
    corpus = SimpleNamespace(sources=lambda: iter([]), exclusions=exclusions)
    with pytest.raises(IndexErrorState, match="Incomplete"):
        BM25Index(corpus, None)


def test_filter_before_top_k_and_global_statistics(build):
    target = document(1, "stock", service="inventory", source_type="code")
    sparse = build(
        target, document(2, "stock stock stock", service="gateway", source_type="code"),
        document(3, "other"), document(4, "other"), document(5, "other"),
    )
    all_matches = sparse.search("stock")
    assert [doc.id for doc in all_matches] == [str(UUID(int=2)), target.id]
    assert sparse.search("stock", top_k=1, filters={"service": "inventory", "source_type": "code"}) == all_matches[1:]
    assert sparse.search("stock", filters={"service": "inventory", "source_type": "config"}) == []
    assert sparse.search("stock", filters={"service": "Inventory"}) == []


@pytest.mark.parametrize("field", sorted(FILTER_FIELDS))
def test_all_dense_filter_fields(build, field):
    doc = document(1, "match", **{field: "synthetic"})
    sparse = build(doc, document(2, "match"))
    assert [item.id for item in sparse.search("match", filters={field: "synthetic"})] == [doc.id]


def test_default_limit_and_no_unmatched_fill(build):
    sparse = build(*(document(i, "stock") for i in range(25)), document(25, "other"))
    retriever = BM25Retriever(index=sparse)
    assert len(retriever.invoke("stock")) == 20
    assert len(sparse.search("stock", top_k=100)) == 25
    for query in ("", " \n ", "???", "absent"):
        assert retriever.invoke(query) == []


def test_valid_zero_and_negative_matches(build):
    zero = build(document(1, "alpha"), document(2, "beta")).search("alpha")
    assert len(zero) == 1 and zero[0].metadata["score"] == 0
    negative = build(document(1, "alpha"), document(2, "alpha"), document(3, "alpha beta")).search("alpha")
    assert len(negative) == 3 and all(doc.metadata["score"] < 0 for doc in negative)


@pytest.mark.parametrize("options", [
    {"k1": 0}, {"k1": -1}, {"k1": float("nan")}, {"k1": float("inf")}, {"k1": True},
    {"k1": 1e308}, {"k1": 10**400}, {"k1": nextafter(float_info.epsilon, 0)}, {"k1": 2**53},
    {"b": -0.1}, {"b": 1.1}, {"b": float("nan")}, {"b": "0.5"},
])
def test_invalid_parameters(build, options):
    with pytest.raises(ValueError, match="BM25"):
        build(document(1, "alpha"), **options)


@pytest.mark.parametrize("k1", [float_info.epsilon, 2**53 - 1])
def test_supported_k1_boundaries(build, k1):
    sparse = build(document(1, "alpha alpha"), document(2, "beta"), document(3, "gamma"), k1=k1)
    result = sparse.search("alpha")
    assert len(result) == 1 and isfinite(result[0].metadata["score"])
    assert result[0].metadata["score"] > 0


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -float("inf")])
def test_non_finite_scores_abort_before_top_k(build, monkeypatch, invalid):
    sparse = build(document(1, "alpha"), document(2, "alpha"), document(3, "beta"))
    # Even a score outside the eligible set must invalidate the whole result.
    monkeypatch.setattr(sparse._model, "get_scores", lambda terms: [1.0, 0.5, invalid])
    with pytest.raises(ValueError, match="non-finite score"):
        sparse.search("alpha", top_k=1)


def test_configurable_scores(build):
    docs = [document(1, "alpha alpha beta"), document(2, "beta"), document(3, "beta")]
    default = build(*docs).search("alpha")[0].metadata["score"]
    assert build(*docs, k1=2, b=0).search("alpha")[0].metadata["score"] != default
    assert build(*docs, b=1).search("alpha")[0].metadata["score"] != default


@pytest.mark.parametrize("options", [
    {"top_k": 0}, {"top_k": -1}, {"top_k": True}, {"top_k": 1.5},
    {"filters": {"unknown": "x"}}, {"filters": {"service": " "}}, {"filters": {"service": 5}},
])
def test_invalid_search_configuration(build, options):
    sparse = build(document(1, "alpha"))
    with pytest.raises(ValueError):
        sparse.search("alpha", **options)
    with pytest.raises(ValueError):
        BM25Retriever(index=sparse, **options)


def test_langchain_local_tracing(build, monkeypatch):
    sparse = build(document(1, "alpha"))
    retriever = BM25Retriever(index=sparse)
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "true")
    tracer = Mock(side_effect=AssertionError("Unexpected external tracer"))
    monkeypatch.setattr(LangChainTracer, "__init__", tracer)
    original = sparse.search

    def checked(*args, **kwargs):
        assert tracing_is_enabled() is False
        return original(*args, **kwargs)

    monkeypatch.setattr(sparse, "search", checked)
    with tracing_context(enabled=True):
        assert retriever.invoke("alpha") == asyncio.run(retriever.ainvoke("alpha"))
        assert tracing_is_enabled() is True
    tracer.assert_not_called()


def test_cli_sparse_only_and_comparison(build, monkeypatch, capsys, repo):
    source = document(1, "alpha", service="inventory")
    sparse = build(source, snapshot=cli.CorpusPolicy().snapshot)
    monkeypatch.setattr(cli.TokenBudget, "from_files", lambda *args: None)
    monkeypatch.setattr(embeddings.E5Embeddings, "__init__", Mock(side_effect=AssertionError("Unexpected E5")))
    monkeypatch.setattr(QdrantClient, "__init__", Mock(side_effect=AssertionError("Unexpected Qdrant client")))
    monkeypatch.setattr(index, "local_client", Mock(side_effect=AssertionError("Unexpected database access")))
    # Keep the synthetic legacy search independent of the checkout's active generation.
    args = ["rag", "search", "alpha", "--repo", str(repo), "--filter", "service=inventory", "--top-k", "1"]
    monkeypatch.setattr(sys, "argv", [*args, "--method", "bm25", "--k1", "2", "--b", "0",
                                     "--model-dir", "missing-model", "--port", "0"])
    cli.main()
    result = json.loads(capsys.readouterr().out, parse_constant=pytest.fail)
    assert result["score_type"] == "bm25" and result["results"][0]["id"] == source.id

    dense = Mock(return_value={"results": []})
    monkeypatch.setattr(cli, "_dense", dense)
    monkeypatch.setattr(sys, "argv", [*args, "--method", "compare"])
    cli.main()
    comparison = json.loads(capsys.readouterr().out)
    assert comparison["dense"] == {"score_type": "cosine", "results": []}
    assert comparison["bm25"]["results"][0]["id"] == source.id
    assert dense.call_args.args[0].query == "alpha"
    assert dense.call_args.args[3] == {"top_k": 1, "filters": {"service": "inventory"}}
    assert dense.call_args.kwargs["expected_identity"] == sparse.corpus_identity
    monkeypatch.setattr(sys, "argv", args)
    cli.main()
    assert json.loads(capsys.readouterr().out) == {"results": []}


@pytest.mark.parametrize("k1", ["1e308", "1.5"])
def test_cli_rejects_unsafe_parameter_or_score_without_output(build, monkeypatch, capsys, k1, repo):
    build(document(1, "alpha"))
    monkeypatch.setattr(cli.TokenBudget, "from_files", lambda *args: None)
    monkeypatch.setattr(bm25.BM25Okapi, "get_scores", lambda self, terms: [float("nan")])
    monkeypatch.setattr(sys, "argv", ["rag", "search", "alpha", "--repo", str(repo), "--method", "bm25", "--k1", k1])
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert ("BM25 k1" if k1 == "1e308" else "non-finite score") in captured.err


def test_compare_rejects_mismatched_identity(monkeypatch):
    client = Mock()
    monkeypatch.setattr(index, "local_client", lambda port: client)
    monkeypatch.setattr(index, "DenseIndex", lambda *args: SimpleNamespace(corpus_identity=("a", "b")))
    with pytest.raises(IndexErrorState, match="identities differ"):
        cli._dense(SimpleNamespace(port=6333), None, None, expected_identity=("a", "c"))
    client.close.assert_called_once()
