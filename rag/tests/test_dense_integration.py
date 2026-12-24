"""Opt-in CPU and loopback Qdrant checks with the real approved corpus."""

import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from qdrant_client import models

from rag.bm25 import BM25Index
from rag.budget import TokenBudget
from rag.chunking import chunk_source
from rag.embeddings import E5Embeddings, MODEL, MODEL_DIR, REVISION
from rag.index import COLLECTION, DenseIndex, local_client
from rag.retriever import BM25Retriever, DenseRetriever
from rag.sources import GitCorpus

pytestmark = pytest.mark.skipif(
    os.getenv("SHIRA_RAG_INTEGRATION") != "1",
    reason="Requires the pinned E5 files and the running rag Compose profile",
)


def test_real_e5_and_qdrant():
    root = Path(__file__).resolve().parents[2]
    budget = TokenBudget.from_files(root / "rag/.tokenizers/e5.json", root / "rag/.tokenizers/minilm.json")
    embeddings = E5Embeddings(budget, root / MODEL_DIR)
    query = "Why does the orders endpoint reject a large page size?"
    vector = embeddings.embed_query(query)
    assert len(vector) == 768 and np.isclose(np.linalg.norm(vector), 1)
    client = local_client()
    try:
        corpus = GitCorpus(root)
        originals = {doc.id: doc for source in corpus.sources() for doc in chunk_source(source, budget)}
        assert not corpus.exclusions
        index = DenseIndex(client, corpus, budget)
        status = index.status()
        assert status["complete"] and not status["invalid_points"] and status["missing_points"] == 0
        assert embeddings.identity == (MODEL, REVISION)
        assert (status["identity"]["model"], status["identity"]["model_revision"]) == embeddings.identity
        assert status["points"] == status["expected_points"] == 125
        sparse = BM25Index(corpus, budget)
        assert len(sparse) == len(originals) == 125
        assert sparse.corpus_identity == index.corpus_identity
        assert sparse.corpus_identity[1] == status["identity"]["corpus_sha256"]
        lexical = BM25Retriever(index=sparse).invoke("GET /orders 422")
        assert lexical[0].metadata["symbol"] == "list_orders"
        assert lexical[0].metadata["service"] == "orders"
        for doc in lexical:
            original = originals[doc.id]
            assert doc.page_content == original.page_content
            assert doc.metadata == {**original.metadata, "score": doc.metadata["score"]}
        assert not sparse.search("reserve_stock", filters={"source_type": "incident"})
        assert status["hnsw"]["m"] == 16 and status["hnsw"]["ef_construct"] == 100
        with (
            patch.object(client, "create_collection", side_effect=AssertionError("Unexpected creation")),
            patch.object(client, "upsert", side_effect=AssertionError("Unexpected insert")),
            patch.object(client, "update_vectors", side_effect=AssertionError("Unexpected repair")),
            patch.object(embeddings, "embed_documents", side_effect=AssertionError("Unexpected inference")),
        ):
            repeat = index.build(embeddings)
        assert repeat["added"] == repeat["repaired"] == 0 and repeat["reused"] == 125
        stored, next_page = client.scroll(
            COLLECTION, limit=128, with_vectors=True, with_payload=True,
        )
        assert next_page is None and len(stored) == 125
        assert {point.id for point in stored} == set(index.payloads)
        for point in stored:
            original = originals[point.id]
            assert point.payload == {
                "chunk_id": original.id, "metadata": original.metadata, "text": original.page_content,
            }
            assert len(point.vector) == 768 and np.isfinite(point.vector).all()
            assert np.isclose(np.linalg.norm(point.vector), 1, atol=1e-5, rtol=0)
        docs = DenseRetriever(index=index, embeddings=embeddings).invoke(query)
        assert len(docs) == 20
        assert all(a.metadata["score"] >= b.metadata["score"] for a, b in zip(docs, docs[1:]))
        exact = client.query_points(
            COLLECTION, query=vector, limit=20, search_params=models.SearchParams(exact=True),
        )
        if status["indexed_vectors_count"] == 0:
            assert [doc.id for doc in docs] == [point.id for point in exact.points]
        filtered = DenseRetriever(
            index=index, embeddings=embeddings, filters={"service": "orders", "source_type": "code"},
            top_k=3,
        ).invoke(query)
        assert len(filtered) == 3
        assert all(doc.metadata["service"] == "orders" and doc.metadata["source_type"] == "code"
                   for doc in filtered)
        assert all(doc.page_content == index.payloads[doc.id]["text"] for doc in filtered)
    finally:
        client.close()
