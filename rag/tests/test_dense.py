"""Synthetic model, corpus and Qdrant doubles for dense retrieval tests."""

import asyncio
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langsmith import tracing_context
from langsmith.utils import tracing_is_enabled
from qdrant_client import models
from qdrant_client.http.exceptions import ResponseHandlingException
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import BertPreTokenizer
from tokenizers.processors import TemplateProcessing

from rag import budget as budgets, embeddings as e5
from rag.budget import TokenBudget, TokenLimits
from rag.index import COLLECTION, DenseIndex, IndexErrorState
from rag.policy import CorpusPolicy
from rag.retriever import DenseRetriever
from rag.sources import Source


@pytest.fixture
def budget(monkeypatch):
    tokenizer = Tokenizer(WordLevel({"[UNK]": 0, "[CLS]": 1, "[SEP]": 2}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = BertPreTokenizer()
    tokenizer.post_processor = TemplateProcessing(
        single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B:1 [SEP]:1",
        special_tokens=[("[CLS]", 1), ("[SEP]", 2)],
    )
    monkeypatch.setattr(budgets, "TOKENIZER_CONFIG_SHA256", sha256(tokenizer.to_str().encode()).hexdigest())
    return TokenBudget(tokenizer, tokenizer, TokenLimits(chunk=24, query=8))


@pytest.fixture
def encoder(budget):
    model = Mock(max_seq_length=512)
    model.get_embedding_dimension.return_value = 768
    model.encode.side_effect = lambda texts, **kwargs: np.eye(len(texts), 768, dtype=np.float32)
    return e5.E5Embeddings.for_testing(budget, model, batch_size=3)


def test_e5_prefixes_shape_and_normalization(encoder):
    vectors = encoder.embed_documents(["synthetic first", "synthetic second"])
    assert np.shape(vectors) == (2, 768)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1)
    assert encoder._model.encode.call_args.args[0] == ["passage: synthetic first", "passage: synthetic second"]
    assert encoder._model.encode.call_args.kwargs["batch_size"] == 3
    assert encoder._model.encode.call_args.kwargs["normalize_embeddings"] is True
    assert len(encoder.embed_query("synthetic query")) == 768
    assert encoder._model.encode.call_args.args[0] == ["query: synthetic query"]


@pytest.mark.parametrize("query", ["", " \n ", "word " * 9])
def test_bad_query_fails_before_inference(encoder, query):
    with pytest.raises(ValueError):
        encoder.embed_query(query)
    encoder._model.encode.assert_not_called()


def test_passage_budget_and_empty_batch(encoder):
    assert encoder.embed_documents([]) == []
    with pytest.raises(ValueError, match="budget"):
        encoder.embed_documents(["synthetic", "word " * 30])
    encoder._model.encode.assert_not_called()


@pytest.mark.parametrize("result", [
    np.ones((1, 12)), np.zeros((1, 768)), np.full((1, 768), np.nan), np.ones((1, 768)),
])
def test_bad_model_output_is_rejected(encoder, result):
    encoder._model.encode.side_effect = None
    encoder._model.encode.return_value = result
    with pytest.raises(ValueError):
        encoder.embed_query("synthetic")


def test_missing_or_modified_model(budget, tmp_path):
    with pytest.raises(ValueError, match="Missing"):
        e5.E5Embeddings(budget, tmp_path)
    (tmp_path / "config.json").write_text("{}")
    with pytest.raises(ValueError, match="pinned revision"):
        e5.E5Embeddings(budget, tmp_path)


def test_cuda_unavailable_is_explicit(budget, monkeypatch):
    import torch

    monkeypatch.setattr(e5, "_verify_model", lambda directory: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError, match="unavailable"):
        e5.E5Embeddings(budget, device="cuda:0")


@pytest.fixture
def corpus():
    policy = CorpusPolicy()
    sources = [
        Source("def health():\n    return True\n", "code", policy.snapshot,
               "apps/gateway/app/main.py", "gateway"),
        Source("log: synthetic\n", "config", policy.snapshot, "synthetic.yml"),
    ]
    return SimpleNamespace(sources=lambda: iter(sources), policy=policy, exclusions=[])


@pytest.fixture
def database():
    client = Mock()
    points = {}
    client.collection_exists.return_value = False

    def create(name, **opts):
        assert name == "shira_dense_test"
        client.collection_exists.return_value = True
        client.get_collection.return_value = SimpleNamespace(
            config=SimpleNamespace(
                metadata=opts["metadata"], params=SimpleNamespace(vectors=opts["vectors_config"]),
                hnsw_config=opts["hnsw_config"],
            ),
            indexed_vectors_count=0,
        )

    def upsert(name, **opts):
        assert name == "shira_dense_test" and opts["wait"]
        assert opts["update_mode"] == models.UpdateMode.INSERT_ONLY
        for point in opts["points"]:
            assert point.id not in points
            points[point.id] = point

    client.create_collection.side_effect = create
    client.upsert.side_effect = upsert
    client.scroll.side_effect = lambda *a, **kw: (list(points.values()), None)

    def update_vectors(name, **opts):
        assert name == "shira_dense_test" and opts["wait"]
        point, = opts["points"]
        expected = points[point.id].payload
        conditions = {c.key: c.match.value for c in opts["update_filter"].must}
        assert conditions == {
            "chunk_id": point.id, "metadata.content_sha256": expected["metadata"]["content_sha256"],
        }
        points[point.id].vector = point.vector

    client.update_vectors.side_effect = update_vectors
    client.points = points
    return client


def test_index_identity_provenance_and_repeat_build(database, corpus, budget, encoder):
    index = DenseIndex.for_testing(database, corpus, budget)
    assert index.status()["exists"] is False
    first = index.build(encoder)
    assert first["added"] == 2 and first["complete"]
    assert first["collection"] != COLLECTION
    assert first["identity"]["model"] == e5.TEST_IDENTITY[0]
    assert first["hnsw"]["m"] == 16 and first["indexed_vectors_count"] == 0
    assert first["dimensions"] == 768 and first["distance"] == "Cosine"
    assert index.payloads == DenseIndex.for_testing(database, corpus, budget).payloads
    for key, point in database.points.items():
        assert point.id == point.payload["chunk_id"] == key
        assert point.payload["metadata"]["revision"] == corpus.policy.snapshot
        assert point.payload["metadata"]["line_start"] == 1
        assert point.payload["text"] == index.payloads[key]["text"]
        assert len(point.vector) == 768 and np.isclose(np.linalg.norm(point.vector), 1)
    second = index.build(encoder)
    assert second["added"] == 0 and second["reused"] == 2
    assert encoder._model.encode.call_count == database.upsert.call_count == 1


def test_incomplete_build_resumes_only_missing_points(database, corpus, budget, encoder):
    index = DenseIndex.for_testing(database, corpus, budget)
    index.build(encoder)
    database.points.pop(next(iter(database.points)))
    assert not index.status()["complete"]
    assert index.build(encoder)["added"] == 1
    assert len(encoder._model.encode.call_args.args[0]) == 1


@pytest.mark.parametrize("mismatch", [
    "owner", "model", "revision", "corpus", "vectors", "hnsw", "payload", "extra", "empty_payload",
])
def test_unrelated_or_inconsistent_collection_is_never_overwritten(database, corpus, budget, encoder, mismatch):
    index = DenseIndex.for_testing(database, corpus, budget)
    index.build(encoder)
    config = database.get_collection.return_value.config
    if mismatch == "owner":
        config.metadata = {"owner": "unrelated"}
    elif mismatch in {"model", "revision", "corpus"}:
        key = {"model": "model", "revision": "model_revision", "corpus": "corpus_sha256"}[mismatch]
        config.metadata = {**config.metadata, key: "unexpected"}
    elif mismatch == "vectors":
        config.params.vectors.size = 42
    elif mismatch == "hnsw":
        config.hnsw_config.m = 0
    elif mismatch == "payload":
        next(iter(database.points.values())).payload = {"text": "synthetic wrong text"}
    else:
        database.points["foreign"] = SimpleNamespace(id="foreign", payload=None if mismatch == "empty_payload" else {})
    with pytest.raises(IndexErrorState):
        index.build(encoder, repair_invalid=True)
    assert database.upsert.call_count == 1
    database.update_vectors.assert_not_called()
    database.delete_collection.assert_not_called()
    database.recreate_collection.assert_not_called()


def test_reject_exclusions_and_duplicates(database, corpus, budget):
    corpus.exclusions.append("synthetic exclusion")
    with pytest.raises(IndexErrorState, match="Incomplete"):
        DenseIndex.for_testing(database, corpus, budget)
    corpus.exclusions.clear()
    source = next(corpus.sources())
    corpus.sources = lambda: iter([source, source])
    with pytest.raises(ValueError, match="Duplicate"):
        DenseIndex.for_testing(database, corpus, budget)


def test_retriever_scores_and_filters(database, corpus, budget, encoder):
    index = DenseIndex.for_testing(database, corpus, budget)
    index.build(encoder)
    point = next(iter(database.points.values()))
    hit = SimpleNamespace(id=point.id, payload=point.payload, score=0.91, vector=point.vector)
    database.query_points.return_value = SimpleNamespace(points=[hit])
    retriever = DenseRetriever(index=index, embeddings=encoder)
    assert retriever.top_k == 20
    doc, = retriever.invoke("synthetic gateway")
    assert doc.id == point.id and doc.page_content == point.payload["text"]
    assert doc.metadata == {**point.payload["metadata"], "score": 0.91}
    assert database.query_points.call_args.kwargs["limit"] == 20
    filtered = DenseRetriever(index=index, embeddings=encoder, top_k=1, filters={"service": "gateway"})
    filtered.invoke("synthetic gateway")
    assert database.query_points.call_args.kwargs["limit"] == 1
    condition, = database.query_points.call_args.kwargs["query_filter"].must
    assert condition.key == "metadata.service" and condition.match.value == "gateway"
    hit.payload = {"text": "synthetic unexpected source"}
    with pytest.raises(IndexErrorState, match="approved"):
        retriever.invoke("synthetic gateway")


def test_retrieval_rejects_invalid_limits_and_filters(database, corpus, budget, encoder):
    index = DenseIndex.for_testing(database, corpus, budget)
    with pytest.raises(ValueError):
        DenseRetriever(index=index, embeddings=encoder, top_k=0)
    with pytest.raises(ValueError, match="filter"):
        index.search("synthetic query", embeddings=encoder, top_k=2, filters={"unsafe": "synthetic"})
    with pytest.raises(IndexErrorState, match="Missing"):
        index.search("synthetic query", embeddings=encoder, top_k=2, filters={})
    database.query_points.assert_not_called()


def test_cli_reports_unavailable_qdrant(monkeypatch, capsys, budget):
    import sys
    from rag import __main__ as cli, index

    client = Mock()
    client.collection_exists.side_effect = ResponseHandlingException(ConnectionRefusedError())
    monkeypatch.setattr(index, "local_client", lambda port: client)
    monkeypatch.setattr(index, "approved_documents", lambda corpus, budget: [
        Document(id="12345678-1234-5678-1234-567812345678", page_content="synthetic",
                 metadata={"content_sha256": sha256(b"synthetic").hexdigest()}),
    ])
    monkeypatch.setattr(TokenBudget, "from_files", lambda *args: budget)
    monkeypatch.setattr(sys, "argv", ["rag", "status", "--repo", str(Path(__file__).resolve().parents[2])])
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 2
    assert "Local Qdrant request failed" in capsys.readouterr().err
    client.close.assert_called_once()


@pytest.mark.parametrize("invalid", [
    None, [1.0] * 767, [float("nan")] * 768, [float("inf")] * 768,
    [0.0] * 768, [2.0] + [0.0] * 767, ["1"] + ["0"] * 767,
], ids=["missing", "short", "nan", "infinite", "zero", "non-unit", "non-numeric"])
def test_invalid_vector_blocks_status_retry_and_search(database, corpus, budget, encoder, invalid):
    index = DenseIndex.for_testing(database, corpus, budget)
    index.build(encoder)
    point = next(iter(database.points.values()))
    point.vector = invalid
    status = index.status()
    assert status["points"] == status["expected_points"] == 2
    assert status["invalid_points"] == [point.id] and not status["complete"]
    with pytest.raises(IndexErrorState, match="repair-invalid"):
        index.build(encoder)
    with pytest.raises(IndexErrorState, match="invalid"):
        index.search("synthetic", embeddings=encoder, top_k=1, filters={})
    database.query_points.assert_not_called()
    database.update_vectors.assert_not_called()
    assert database.upsert.call_count == 1


def test_norm_tolerance_is_absolute():
    e5.validate_vector([1.0 + 0.5e-5] + [0.0] * 767)
    with pytest.raises(ValueError, match="normalized"):
        e5.validate_vector([1.0 + 1.5e-5] + [0.0] * 767)


def test_repair_only_invalid_vectors_and_preserves_payloads(database, corpus, budget, encoder):
    index = DenseIndex.for_testing(database, corpus, budget)
    index.build(encoder)
    invalid, valid = database.points.values()
    original_payload = invalid.payload.copy()
    original_vector = valid.vector.copy()
    invalid.vector = None
    result = index.build(encoder, repair_invalid=True)
    assert result["complete"] and result["repaired"] == result["reused"] == 1
    assert result["added"] == 0 and invalid.payload == original_payload
    assert valid.vector == original_vector
    assert database.upsert.call_count == database.update_vectors.call_count == 1
    assert index.build(encoder, repair_invalid=True)["repaired"] == 0
    assert database.update_vectors.call_count == 1


def test_repair_rechecks_noop_write_and_reports_incomplete(database, corpus, budget, encoder):
    index = DenseIndex.for_testing(database, corpus, budget)
    index.build(encoder)
    next(iter(database.points.values())).vector = None
    database.update_vectors.side_effect = None
    with pytest.raises(IndexErrorState, match="incomplete"):
        index.build(encoder, repair_invalid=True)
    assert not index.status()["complete"]


def test_changed_embedding_limits_are_rejected(database, corpus, budget, encoder):
    index = DenseIndex.for_testing(database, corpus, budget)
    encoder.budget = TokenBudget(budget.e5, budget.minilm, TokenLimits(query=16))
    with pytest.raises(ValueError, match="tokenizer limits"):
        index.build(encoder)
    database.create_collection.assert_not_called()


def test_conflict_during_repair_aborts_before_writes(database, corpus, budget, encoder):
    index = DenseIndex.for_testing(database, corpus, budget)
    index.build(encoder)
    point = next(iter(database.points.values()))
    point.vector = None

    def conflict(texts, **kwargs):
        point.payload = {"text": "synthetic conflict"}
        return np.eye(len(texts), 768)

    encoder._model.encode.side_effect = conflict
    with pytest.raises(IndexErrorState, match="payload"):
        index.build(encoder, repair_invalid=True)
    database.update_vectors.assert_not_called()
    assert database.upsert.call_count == 1


def test_equal_count_with_foreign_id_rejected_even_on_cached_search(database, corpus, budget, encoder):
    index = DenseIndex.for_testing(database, corpus, budget)
    index.build(encoder)
    point = database.points.pop(next(iter(database.points)))
    database.points["other"] = SimpleNamespace(id="other", payload=point.payload, vector=point.vector)
    with pytest.raises(IndexErrorState, match="Unexpected"):
        index.search("synthetic", embeddings=encoder, top_k=1, filters={})
    with pytest.raises(IndexErrorState, match="Unexpected"):
        index.status()
    database.query_points.assert_not_called()


def test_interrupted_write_and_retry(database, corpus, budget, encoder):
    index = DenseIndex.for_testing(database, corpus, budget)
    upsert = database.upsert.side_effect

    def interrupted(name, **options):
        upsert(name, **{**options, "points": options["points"][:1]})
        raise TimeoutError("synthetic interruption")

    database.upsert.side_effect = interrupted
    with pytest.raises(TimeoutError):
        index.build(encoder)
    status = index.status()
    assert not status["complete"] and status["missing_points"] == 1
    with pytest.raises(IndexErrorState, match="Incomplete"):
        index.search("synthetic", embeddings=encoder, top_k=1, filters={})
    database.upsert.side_effect = upsert
    result = index.build(encoder)
    assert result["complete"] and result["added"] == result["reused"] == 1


def test_interrupted_inference_does_not_mark_complete(database, corpus, budget, encoder):
    index = DenseIndex.for_testing(database, corpus, budget)
    encoder._model.encode.side_effect = RuntimeError("synthetic interruption")
    with pytest.raises(RuntimeError, match="interruption"):
        index.build(encoder)
    assert not index.status()["complete"]
    database.upsert.assert_not_called()


def test_model_identity_is_required_on_both_paths(database, corpus, budget, encoder):
    index = DenseIndex(database, corpus, budget)
    for other in (Mock(spec=Embeddings), encoder):
        with pytest.raises(ValueError, match="approved embedding"):
            index.build(other)
        with pytest.raises(ValueError, match="approved embedding"):
            index.search("synthetic", embeddings=other, top_k=1, filters={})
        with pytest.raises(ValueError):
            DenseRetriever(index=index, embeddings=other)
    database.create_collection.assert_not_called()
    database.query_points.assert_not_called()


def test_synthetic_index_rejects_real_client(corpus, budget):
    from qdrant_client import QdrantClient

    with pytest.raises(ValueError, match="database double"):
        DenseIndex.for_testing(Mock(spec=QdrantClient), corpus, budget)


def test_search_rechecks_payloads_and_only_periodically_scans_vectors(database, corpus, budget, encoder, monkeypatch):
    from rag import index as dense

    time = [10.0]
    monkeypatch.setattr(dense, "monotonic", lambda: time[0])
    index = DenseIndex.for_testing(database, corpus, budget)
    index.build(encoder)
    index = DenseIndex.for_testing(database, corpus, budget)
    database.scroll.reset_mock()
    database.query_points.return_value = SimpleNamespace(points=[])
    retriever = DenseRetriever(index=index, embeddings=encoder)
    retriever.invoke("synthetic")
    time[0] += 1
    retriever.invoke("synthetic")
    assert [call.kwargs["with_vectors"] for call in database.scroll.call_args_list] == [True, False]
    assert database.query_points.call_args.kwargs["with_vectors"]
    next(iter(database.points.values())).vector = None
    time[0] += dense.VECTOR_CHECK_SECONDS
    with pytest.raises(IndexErrorState, match="invalid"):
        retriever.invoke("synthetic")
    assert database.scroll.call_args.kwargs["with_vectors"]
    assert database.query_points.call_count == 2


def test_cached_search_rejects_invalid_returned_vector(database, corpus, budget, encoder):
    index = DenseIndex.for_testing(database, corpus, budget)
    index.build(encoder)
    point = next(iter(database.points.values()))
    point.vector = None
    database.query_points.return_value = SimpleNamespace(points=[point])
    retriever = DenseRetriever(index=index, embeddings=encoder)
    with pytest.raises(IndexErrorState, match="invalid dense vector"):
        retriever.invoke("synthetic")
    with pytest.raises(IndexErrorState, match="invalid"):
        retriever.invoke("synthetic")
    assert database.query_points.call_count == 1


def test_tracing_disabled_for_sync_and_async_invocations(database, corpus, budget, encoder, monkeypatch):
    from langchain_core.tracers.langchain import LangChainTracer

    index = DenseIndex.for_testing(database, corpus, budget)
    index.build(encoder)
    retriever = DenseRetriever(index=index, embeddings=encoder)
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "true")
    tracer = Mock(side_effect=AssertionError("Unexpected external tracer"))
    monkeypatch.setattr(LangChainTracer, "__init__", tracer)

    def search(*args, **kwargs):
        assert tracing_is_enabled() is False
        return SimpleNamespace(points=[])

    database.query_points.side_effect = search
    with tracing_context(enabled=True):
        assert retriever.invoke("synthetic") == []
        assert asyncio.run(retriever.ainvoke("synthetic")) == []
        assert tracing_is_enabled() is True
    tracer.assert_not_called()


def test_repair_flag_requires_build(monkeypatch, capsys):
    import sys
    from rag import __main__ as cli

    monkeypatch.setattr(sys, "argv", ["rag", "status", "--repair-invalid"])
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 2
    assert "requires the build command" in capsys.readouterr().err
