"""Opt-in Stage 4 checks using the pinned CPU models and read-only Qdrant."""

import os
from math import isfinite
from pathlib import Path

import pytest

from rag.bm25 import BM25Index
from rag.budget import TokenBudget
from rag.embeddings import E5Embeddings, MODEL_DIR
from rag.hybrid import HybridRetriever
from rag.index import DenseIndex, local_client
from rag.reranker import MODEL_DIR as RERANKER_DIR, MiniLMReranker, _cached_model
from rag.sources import GitCorpus

pytestmark = pytest.mark.skipif(
    os.getenv("SHIRA_RAG_INTEGRATION") != "1",
    reason="Requires the pinned E5 and MiniLM assets and the running rag Compose profile",
)


def test_real_hybrid_and_minilm():
    root = Path(__file__).resolve().parents[2]
    budget = TokenBudget.from_files(root / "rag/.tokenizers/e5.json", root / "rag/.tokenizers/minilm.json")
    corpus = GitCorpus(root)
    client = local_client()
    try:
        dense = DenseIndex(client, corpus, budget)
        sparse = BM25Index(corpus, budget)
        assert dense.corpus_identity == sparse.corpus_identity
        assert len(sparse) == len(dense.payloads) == 125
        reranker = MiniLMReranker(budget, root / RERANKER_DIR, batch_size=2)
        retriever = HybridRetriever(
            dense_index=dense, sparse_index=sparse, embeddings=E5Embeddings(budget, root / MODEL_DIR),
            filters={"service": "orders", "source_type": "code"}, reranker=reranker,
            candidate_k=5, rerank_k=6, top_k=3,
        )
        query = "Why does GET /orders return 422 when the page size is too large?"
        _cached_model.cache_clear()
        plain = retriever.model_copy(update={"reranker": None}).compare(query)
        assert _cached_model.cache_info().misses == 0
        comparison = retriever.compare(query)
        first, second, fused = comparison.dense, comparison.sparse, comparison.fused
        assert plain.fused == fused and plain.results == fused[:3]
        assert len(first) == len(second) == 5
        assert {doc.id for doc in fused} == {doc.id for doc in first + second}
        assert all(doc.metadata["service"] == "orders" and doc.metadata["source_type"] == "code"
                   for doc in fused)
        results = comparison.results
        assert len(results) == 3
        scores = reranker.score(query, [doc.page_content for doc in fused[:6]])
        assert _cached_model.cache_info().misses == _cached_model.cache_info().hits == 1
        expected = sorted(zip(fused[:6], scores, strict=True), key=lambda pair: (-pair[1], pair[0].id))
        assert [doc.id for doc in results] == [doc.id for doc, _ in expected[:3]]
        for doc, (original, score) in zip(results, expected[:3], strict=True):
            assert isfinite(score) and doc.metadata["score"] == pytest.approx(score)
            assert doc.metadata["rrf_score"] == original.metadata["rrf_score"]
            assert doc.page_content == dense.payloads[doc.id]["text"]
            assert all(doc.metadata[key] == value for key, value in dense.payloads[doc.id]["metadata"].items())
    finally:
        client.close()
