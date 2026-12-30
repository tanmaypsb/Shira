"""Synthetic retrieval branches and mocked MiniLM inference for Stage 4."""

import asyncio
import json
from pathlib import Path
import sys
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import UUID

from langchain_core.documents import Document
from langchain_core.tracers.langchain import LangChainTracer
from langsmith import tracing_context
from langsmith.utils import tracing_is_enabled
from pydantic import ValidationError
import pytest
import torch

from rag import __main__ as cli, bm25, embeddings, index, reranker
from rag.bm25 import BM25Index
from rag.corpus import IndexErrorState
from rag.embeddings import E5Embeddings
from rag.hybrid import HybridRetriever, fuse
from rag.index import DenseIndex
from rag.reranker import MiniLMReranker
from rag.tests.test_dense import budget
from rag.tests.test_sources import repo  # noqa: F401


def doc(n, score=0.5):
    return Document(
        id=str(UUID(int=n)), page_content=f"synthetic {n}",
        metadata={"score": score, "path": "synthetic.py", "revision": "fixture",
                  "line_start": n, "line_end": n, "service": "inventory"},
    )


@pytest.fixture
def branches(budget):
    dense = Mock(spec=DenseIndex, corpus_identity=("snapshot", "hash"))
    sparse = Mock(spec=BM25Index, corpus_identity=dense.corpus_identity)
    dense.search.return_value = [doc(2), doc(1), doc(3)]
    sparse.search.return_value = [doc(1, 100), doc(4, 0), doc(2, -1)]
    return {"dense_index": dense, "sparse_index": sparse, "embeddings": Mock(spec=E5Embeddings, budget=budget)}


def test_rrf_uses_one_based_ranks_only():
    dense = [doc(2, 0.9), doc(1, 0.8)]
    sparse = [doc(1, 50), doc(3, -1)]
    results = fuse(dense, sparse)
    assert [d.id for d in results] == [doc(i).id for i in (1, 2, 3)]
    assert [d.metadata["score"] for d in results] == [1/62 + 1/61, 1/61, 1/62]
    assert results[0].metadata == {
        **dense[1].metadata, "score": 1/62 + 1/61, "rrf_score": 1/62 + 1/61, "rrf_rank": 1,
        "dense_rank": 2, "dense_score": 0.8, "bm25_rank": 1, "bm25_score": 50,
    }
    assert results[1].metadata["bm25_rank"] is None and results[1].metadata["bm25_score"] is None
    assert results[2].metadata["dense_rank"] is None and results[2].metadata["dense_score"] is None
    assert results[0].page_content == dense[1].page_content
    assert dense[1] == doc(1, 0.8) and sparse[0] == doc(1, 50)
    assert fuse(dense, sparse, k=1)[0].metadata["score"] == 1/3 + 1/2


def test_ties_resolve_by_uuid():
    results = fuse([doc(2), doc(1)], [doc(1), doc(2)])
    assert [d.id for d in results] == [doc(1).id, doc(2).id]
    assert results[0].metadata["score"] == results[1].metadata["score"]
    assert fuse([doc(2)], [doc(1)])[0].id == doc(1).id


def test_extreme_rrf_preserves_exact_order_before_rounding():
    a, b, c = doc(3), doc(1), doc(2)
    results = fuse([a, b, c], [c, b, a], k=2**53 - 1)
    # (1, 3) and (3, 1) both outrank (2, 2) despite identical float scores.
    assert [item.id for item in results] == [c.id, a.id, b.id]
    assert len({item.metadata["score"] for item in results}) == 1
    json.dumps([item.model_dump() for item in results], allow_nan=False)


@pytest.mark.parametrize("dense,sparse", [([], []), ([doc(1)], []), ([], [doc(1)])])
def test_empty_branches(dense, sparse):
    results = fuse(dense, sparse)
    assert len(results) == len(dense) + len(sparse)
    if results:
        assert results[0].metadata["score"] == 1/61


@pytest.mark.parametrize("bad", [None, float("nan"), float("inf"), -float("inf"), True,
                                 10**400, -(10**400), "1.0", 1j])
def test_reject_invalid_branch_scores(bad):
    with pytest.raises(ValueError, match="finite"):
        fuse([doc(1, bad)], [])
    with pytest.raises(ValueError, match="finite"):
        fuse([], [doc(1, bad)])


def test_duplicate_and_conflicting_candidates():
    with pytest.raises(ValueError, match="duplicate"):
        fuse([doc(1), doc(1)], [])
    with pytest.raises(ValueError, match="Missing"):
        fuse([], [Document(page_content="missing ID", metadata={"score": 0.5})])
    for field in ("text", "revision", "path", "line_end"):
        other = doc(1)
        if field == "text":
            other.page_content = "conflicting text"
        else:
            other.metadata[field] = "changed"
        with pytest.raises(IndexErrorState, match="Conflicting"):
            fuse([doc(1)], [other])


@pytest.mark.parametrize("options", [
    {"rrf_k": 0}, {"rrf_k": True}, {"rrf_k": 2**53}, {"rrf_k": 1.5}, {"candidate_k": -1},
    {"candidate_k": False}, {"top_k": 0}, {"rerank_k": 0}, {"filters": {"unsupported": "x"}},
])
def test_invalid_config(branches, options):
    with pytest.raises(ValueError):
        HybridRetriever(**branches, **options)
    retriever = HybridRetriever(**branches)
    with pytest.raises(ValidationError, match="frozen"):
        for field, value in options.items():
            setattr(retriever, field, value)
    copied = retriever.model_copy(update=options)
    with pytest.raises(ValueError):
        copied.invoke("query")
    with pytest.raises(ValueError):
        copied.compare("query")
    branches["dense_index"].search.assert_not_called()


@pytest.mark.parametrize("options", [{"candidate_k": 2, "top_k": 5}, {"rerank_k": 4, "top_k": 5}])
def test_invalid_limit_relationships(branches, budget, options):
    model = MiniLMReranker(budget)
    with pytest.raises(ValueError):
        HybridRetriever(**branches, reranker=model, **options)
    retriever = HybridRetriever(**branches, reranker=model)
    with pytest.raises(ValueError):
        retriever.model_copy(update=options).compare("query")


def test_changed_reranker_settings_rejected_before_search(branches, budget):
    model = MiniLMReranker(budget)
    retriever = HybridRetriever(**branches, reranker=model)
    model.batch_size = -1
    with pytest.raises(ValueError, match="batch size"):
        retriever.invoke("query")
    with pytest.raises(ValueError, match="batch size"):
        model.score("query", [])
    branches["dense_index"].search.assert_not_called()


@pytest.mark.parametrize("identity", [("other", "hash"), ("snapshot", "different")])
def test_mismatched_identity_rejected_before_search(branches, identity):
    retriever = HybridRetriever(**branches)
    branches["sparse_index"].corpus_identity = identity
    with pytest.raises(IndexErrorState, match="identities"):
        HybridRetriever(**branches)
    with pytest.raises(IndexErrorState, match="identities"):
        retriever.invoke("query")
    with pytest.raises(IndexErrorState, match="identities"):
        retriever.compare("query")
    branches["dense_index"].search.assert_not_called()
    branches["sparse_index"].search.assert_not_called()


def test_no_external_candidate_reuse(branches):
    retriever = HybridRetriever(**branches)
    previous = retriever.compare("first")
    assert previous.query == "first" and previous.corpus_identity == ("snapshot", "hash")
    assert not hasattr(retriever, "select")
    with pytest.raises(TypeError):
        retriever.compare("second", previous.fused)
    previous.fused.insert(0, doc(99))
    assert all(item.id != doc(99).id for item in retriever.invoke("second"))
    branches["dense_index"].search.assert_called_with(
        "second", embeddings=branches["embeddings"], top_k=20, filters={},
    )


def test_snapshot_change_between_branches_aborts_selection(branches, budget, monkeypatch):
    model = MiniLMReranker(budget)
    score = Mock()
    monkeypatch.setattr(model, "score", score)
    retriever = HybridRetriever(**branches, reranker=model)

    def change_snapshot(*args, **kwargs):
        for key in ("dense_index", "sparse_index"):
            branches[key].corpus_identity = ("new", "new-hash")
        return [doc(1)]

    branches["sparse_index"].search.side_effect = change_snapshot
    with pytest.raises(IndexErrorState, match="changed during retrieval"):
        retriever.compare("query")
    score.assert_not_called()


def test_shared_filters_limits_and_disabled_reranking(branches, monkeypatch):
    loader = Mock(side_effect=AssertionError("Unexpected model initialization"))
    monkeypatch.setattr(reranker, "_load_model", loader)
    original_open = Path.open

    def guard_assets(path, *args, **kwargs):
        if path.name in reranker.MODEL_FILES:
            raise AssertionError("Unexpected MiniLM asset access")
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guard_assets)
    filters = {"service": "inventory", "source_type": "code"}
    retriever = HybridRetriever(**branches, filters=filters, top_k=2)
    assert [d.id for d in retriever.invoke("query")] == [doc(1).id, doc(2).id]
    branches["dense_index"].search.assert_called_once_with(
        "query", embeddings=branches["embeddings"], top_k=20, filters=filters,
    )
    branches["sparse_index"].search.assert_called_once_with("query", top_k=20, filters=filters)
    loader.assert_not_called()


def test_default_cutoff_precedes_final_selection(branches, budget, monkeypatch):
    branches["dense_index"].search.return_value = [doc(i) for i in range(1, 21)]
    branches["sparse_index"].search.return_value = [doc(i) for i in range(12, 32)]
    model = MiniLMReranker(budget)
    score = Mock(return_value=list(range(30)))
    monkeypatch.setattr(model, "score", score)
    result = HybridRetriever(**branches, reranker=model).compare("query")
    assert len(result.fused) == 31
    score.assert_called_once_with("query", [item.page_content for item in result.fused[:30]])
    assert [item.id for item in result.results] == [item.id for item in result.fused[25:30][::-1]]


def test_reranking_uses_fused_prefix_preserves_citations_and_breaks_ties(branches, budget, monkeypatch):
    model = MiniLMReranker(budget)
    score = Mock(return_value=[-2.0, 1.0, 1.0])
    monkeypatch.setattr(model, "score", score)
    retriever = HybridRetriever(**branches, reranker=model, top_k=2, rerank_k=3)
    results = retriever.invoke("query")
    score.assert_called_once_with("query", ["synthetic 1", "synthetic 2", "synthetic 4"])
    assert [d.id for d in results] == [doc(2).id, doc(4).id]
    assert results[0].page_content == doc(2).page_content
    assert results[0].metadata["line_start"] == 2 and results[0].metadata["rrf_rank"] == 2
    assert results[0].metadata["rrf_score"] == 1/61 + 1/63
    assert results[0].metadata["score"] == results[0].metadata["rerank_score"] == 1.0
    with pytest.raises(ValueError, match="limit"):
        HybridRetriever(**branches, reranker=model, top_k=4, rerank_k=3)


@pytest.mark.parametrize("scores", [[1.0], [1.0, 2.0, 3.0, float("nan")], [1., 2., 3., float("inf")],
                                   [1., 2., 3., 10**400]])
def test_bad_reranker_results_fail_closed(branches, budget, monkeypatch, scores):
    model = MiniLMReranker(budget)
    monkeypatch.setattr(model, "score", Mock(return_value=scores))
    with pytest.raises(ValueError):
        HybridRetriever(**branches, reranker=model).invoke("query")


def test_no_model_for_empty_results(branches, budget, monkeypatch):
    branches["dense_index"].search.return_value = []
    branches["sparse_index"].search.return_value = []
    loader = Mock(side_effect=AssertionError("Unexpected model initialization"))
    monkeypatch.setattr(reranker, "_load_model", loader)
    assert HybridRetriever(**branches, reranker=MiniLMReranker(budget)).invoke("query") == []
    loader.assert_not_called()


def test_lazy_model_validation_and_missing_files(budget, tmp_path):
    model = MiniLMReranker(budget, tmp_path)
    assert model.score("query", []) == []
    with pytest.raises(ValueError, match="budget"):
        model.score("word " * 9, ["passage"])
    with pytest.raises(ValueError, match="budget"):
        model.score("query", ["word " * 512])
    with pytest.raises(ValueError, match="Missing"):
        model.score("query", ["passage"])
    (tmp_path / "config.json").write_text("{}")
    with pytest.raises(ValueError, match="pinned revision"):
        model.score("query", ["passage"])
    for size in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="batch size"):
            MiniLMReranker(budget, batch_size=size)


def test_inference_mode_pair_padding_and_batches(budget, monkeypatch):
    calls = []

    def predict(**inputs):
        assert torch.is_inference_mode_enabled()
        calls.append(inputs)
        return SimpleNamespace(logits=inputs["attention_mask"].sum(dim=1, keepdim=True).float())

    monkeypatch.setattr(reranker, "_load_model", lambda path: predict)
    model = MiniLMReranker(budget, batch_size=2)
    assert model.score("query", ["one", "two words", "three"]) == [5.0, 6.0, 5.0]
    assert [len(batch["input_ids"]) for batch in calls] == [2, 1]
    assert calls[0]["attention_mask"].tolist()[0] == [1, 1, 1, 1, 1, 0]
    assert calls[0]["token_type_ids"].tolist()[1] == [0, 0, 0, 1, 1, 1]


def test_exact_pair_boundary_including_special_tokens(budget, monkeypatch):
    predict = Mock(return_value=SimpleNamespace(logits=torch.tensor([[1.0]])))
    monkeypatch.setattr(reranker, "_load_model", lambda path: predict)
    model = MiniLMReranker(budget)
    assert model.score("query", ["word " * 508]) == [1.0]
    assert predict.call_args.kwargs["input_ids"].shape == (1, 512)
    with pytest.raises(ValueError, match="budget"):
        model.score("query", ["word " * 509])
    predict.assert_called_once()


def test_concurrent_async_cold_start_reuses_model(branches, budget, monkeypatch, tmp_path):
    enter = Barrier(2, timeout=10)
    load = reranker._load_model
    predict = Mock(return_value=SimpleNamespace(logits=torch.ones(4, 1)))
    initialize = Mock(return_value=predict)
    monkeypatch.setattr(reranker, "_initialize_model", initialize)

    def simultaneous(directory):
        enter.wait()
        return load(directory)

    monkeypatch.setattr(reranker, "_load_model", simultaneous)
    alias = tmp_path / "alias"
    alias.symlink_to(tmp_path, target_is_directory=True)
    first = HybridRetriever(**branches, reranker=MiniLMReranker(budget, tmp_path))
    second = HybridRetriever(**branches, reranker=MiniLMReranker(budget, alias))

    async def search():
        return await asyncio.gather(first.ainvoke("first"), second.ainvoke("second"))

    a, b = asyncio.run(search())
    assert a == b and len(a) == 4
    initialize.assert_called_once_with(tmp_path.resolve())
    assert predict.call_count == 2


def test_unrelated_directories_load_concurrently(monkeypatch, tmp_path):
    barrier = Barrier(2, timeout=10)

    def initialize(directory):
        barrier.wait()
        return directory

    monkeypatch.setattr(reranker, "_initialize_model", initialize)

    async def load():
        return await asyncio.gather(
            asyncio.to_thread(reranker._load_model, tmp_path / "a"),
            asyncio.to_thread(reranker._load_model, tmp_path / "b"),
        )

    assert asyncio.run(load()) == [tmp_path / "a", tmp_path / "b"]


def test_failed_initialization_can_retry(monkeypatch, tmp_path):
    model = Mock()
    initialize = Mock(side_effect=[RuntimeError("failure"), model])
    monkeypatch.setattr(reranker, "_initialize_model", initialize)
    with pytest.raises(RuntimeError, match="failure"):
        reranker._load_model(tmp_path)
    assert reranker._load_model(tmp_path) is reranker._load_model(tmp_path) is model
    assert initialize.call_count == 2


def test_inference_failure_does_not_fallback(branches, budget, monkeypatch):
    broken = Mock(side_effect=RuntimeError("synthetic inference failure"))
    monkeypatch.setattr(reranker, "_load_model", lambda path: broken)
    with pytest.raises(RuntimeError, match="inference failed"):
        HybridRetriever(**branches, reranker=MiniLMReranker(budget)).invoke("query")


@pytest.mark.parametrize("logits", [torch.tensor([[float("nan")]]), torch.tensor([[float("inf")]]),
                                    torch.tensor([[1.0, 2.0]])])
def test_invalid_model_output(budget, monkeypatch, logits):
    monkeypatch.setattr(reranker, "_load_model", lambda path: Mock(return_value=SimpleNamespace(logits=logits)))
    with pytest.raises(ValueError, match="MiniLM"):
        MiniLMReranker(budget).score("query", ["passage"])


def test_sync_async_and_tracing(branches, budget, monkeypatch):
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "true")
    tracer = Mock(side_effect=AssertionError("Unexpected tracing"))
    monkeypatch.setattr(LangChainTracer, "__init__", tracer)
    model = MiniLMReranker(budget)

    def score(query, texts):
        assert tracing_is_enabled() is False
        return [1.0] * len(texts)

    monkeypatch.setattr(model, "score", score)
    retriever = HybridRetriever(**branches, reranker=model)
    with tracing_context(enabled=True):
        assert retriever.invoke("query") == asyncio.run(retriever.ainvoke("query"))
        assert tracing_is_enabled() is True
    tracer.assert_not_called()


def test_tracing_restored_after_failure(branches, budget, monkeypatch):
    model = MiniLMReranker(budget)
    retriever = HybridRetriever(**branches, reranker=model)

    def fail(query, passages):
        assert tracing_is_enabled() is False
        raise RuntimeError("synthetic failure")

    monkeypatch.setattr(model, "score", fail)
    with tracing_context(enabled=True):
        for call in (retriever.invoke, retriever.compare, lambda q: asyncio.run(retriever.ainvoke(q))):
            with pytest.raises(RuntimeError, match="synthetic failure"):
                call("query")
            assert tracing_is_enabled() is True


def test_cli_hybrid_and_comparison(branches, monkeypatch, capsys, repo):
    client = Mock()
    monkeypatch.setattr(index, "local_client", lambda port: client)
    monkeypatch.setattr(index, "DenseIndex", lambda *args: branches["dense_index"])
    monkeypatch.setattr(bm25, "BM25Index", lambda *args, **kwargs: branches["sparse_index"])
    monkeypatch.setattr(embeddings, "E5Embeddings", lambda *args, **kwargs: branches["embeddings"])
    monkeypatch.setattr(cli.TokenBudget, "from_files", lambda *args: branches["embeddings"].budget)
    score = Mock(return_value=[0.0, 2.0, 1.0])
    monkeypatch.setattr(MiniLMReranker, "score", score)
    args = ["rag", "search", "query", "--repo", str(repo), "--top-k", "2", "--method"]
    monkeypatch.setattr(sys, "argv", [*args, "hybrid"])
    cli.main()
    result = json.loads(capsys.readouterr().out, parse_constant=pytest.fail)
    assert result["score_type"] == "rrf" and len(result["results"]) == 2
    score.assert_not_called()
    monkeypatch.setattr(sys, "argv", [*args, "compare-all", "--rerank-k", "3"])
    cli.main()
    comparison = json.loads(capsys.readouterr().out, parse_constant=pytest.fail)
    assert comparison["hybrid"] == result
    assert comparison["rerank"]["results"][0]["id"] == doc(2).id
    assert comparison["fused_candidates"] == 4 and comparison["reranked_candidates"] == 3
    assert branches["dense_index"].search.call_count == branches["sparse_index"].search.call_count == 2
    score.assert_called_once()
    assert client.close.call_count == 2
    monkeypatch.setattr(sys, "argv", [*args, "rerank", "--rerank-k", "3"])
    cli.main()
    assert json.loads(capsys.readouterr().out, parse_constant=pytest.fail) == comparison["rerank"]
    assert client.close.call_count == 3


@pytest.mark.parametrize("options", [
    ["--method", "dense", "--rrf-k", "5"], ["--method", "hybrid", "--rerank-k", "3"],
    ["--method", "bm25", "--candidate-k", "3"],
])
def test_cli_rejects_inapplicable_options(options, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["rag", "search", "query", *options])
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 2 and capsys.readouterr().out == ""
