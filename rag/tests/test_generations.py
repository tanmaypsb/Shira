"""Synthetic Git snapshots and isolated generation collections."""

from dataclasses import replace
import json
import os
from pathlib import Path
import sys
from unittest.mock import Mock, patch

from langsmith import tracing_context
from langsmith.utils import tracing_is_enabled
import numpy as np
import pytest
from qdrant_client import QdrantClient, models

from rag import __main__ as cli, generations, index
from rag.budget import TokenBudget
from rag.corpus import IndexErrorState
from rag.embeddings import E5Embeddings, MODEL_DIR
from rag.generations import GenerationStore
from rag.hybrid import HybridRetriever
from rag.index import DenseIndex, local_client
from rag.policy import CorpusPolicy, ReviewedDocument
from rag.reranker import MODEL_DIR as RERANKER_DIR, MiniLMReranker
from rag.sources import GitCorpus
from rag.tests.test_dense import budget, encoder
from rag.tests.test_sources import commit, git, put, repo


def snapshot(root, files):
    """Approve only the requested synthetic runbooks in a disposable repository."""
    paths = [f"docs/runbooks/{name}.txt" for name in files]
    for path, text in zip(paths, files.values(), strict=True):
        put(root, path, text)
    git(root, "add", "--", *paths)
    revision = commit(root, "Synthetic runbook revision")
    documents = tuple(ReviewedDocument(path, git(root, "rev-parse", f"{revision}:{path}")) for path in paths)
    return GitCorpus(root, CorpusPolicy(revision, (), documents, sources=()))


@pytest.fixture
def store(repo, budget):
    client = QdrantClient(":memory:")
    # A double allows the synthetic encoder only in the isolated local backend.
    database = Mock(wraps=client)
    corpus = snapshot(repo, {"a": "alpha", "b": "beta", "c": "gamma"})
    yield GenerationStore(database, corpus, budget, _test_only=True)
    client.close()


def test_no_change_and_rollback(store, encoder):
    first = store.update(encoder)
    assert first["added"] == first["embedded"] == 3
    before = (store.root / "active.json").read_bytes()
    with patch.object(encoder, "embed_documents", side_effect=AssertionError("Unexpected inference")):
        repeat = store.update(encoder)
    assert repeat["unchanged"] == repeat["reused"] == 3
    assert not repeat["published"] and repeat["embedded"] == 0
    assert (store.root / "active.json").read_bytes() == before
    assert store.client.create_collection.call_count == 1
    second = store.update(encoder, rebuild=True)
    assert second["embedded"] == 3 and second["generation"] != first["generation"]
    assert store.rollback(first["generation"])["active"] == first["generation"]
    assert store.status()["complete"]
    with pytest.raises(IndexErrorState, match="published"):
        store.cleanup(second["generation"])
    with pytest.raises(IndexErrorState, match="immutable"):
        store.pin().dense.build(encoder)


def test_adoption_copies_verified_legacy_without_inference(store, encoder):
    legacy = DenseIndex.for_testing(store.client, store.corpus, store.budget)
    legacy.build(encoder)
    original = legacy.verified_vectors()
    with patch.object(encoder, "embed_documents", side_effect=AssertionError("Unexpected inference")):
        report = store.update(encoder, adopt=True)
    assert report["reused"] == report["unchanged"] == 3 and report["embedded"] == 0
    assert store.pin().dense.verified_vectors() == original == legacy.verified_vectors()
    with pytest.raises(ValueError, match="empty"):
        store.update(encoder, adopt=True)


def test_legacy_fingerprint_rejects_valid_but_different_vectors(store, encoder, monkeypatch):
    legacy = DenseIndex.for_testing(store.client, store.corpus, store.budget)
    legacy.build(encoder)
    vectors = legacy.verified_vectors()
    points = [(key, legacy.payloads[key], vectors[key]) for key in sorted(vectors)]
    monkeypatch.setattr(generations, "LEGACY_FINGERPRINT", generations._digest(points))
    assert generations._audited_legacy_vectors(legacy) == vectors
    changed = dict(vectors)
    changed[points[0][0]] = [0.0] * 767 + [1.0]
    monkeypatch.setattr(legacy, "verified_vectors", lambda: changed)
    with pytest.raises(IndexErrorState, match="audited fingerprint"):
        generations._audited_legacy_vectors(legacy)


def test_damaged_pointer_cannot_make_a_reader_pin_eligible_for_cleanup(store, encoder):
    first = store.update(encoder)["generation"]
    reader = store.pin()
    store.update(encoder, rebuild=True)
    path = store.root / "active.json"
    pointer = json.loads(path.read_bytes())
    del pointer["published"][first]
    generations._write(path, pointer)
    with pytest.raises(IndexErrorState, match="checksum"):
        store.cleanup(first)
    assert reader.dense.verified_vectors()
    store.client.delete_collection.assert_not_called()


def test_symlinked_records_and_lock_fail_closed(store, encoder):
    first = store.update(encoder)["generation"]
    path = store._path(first)
    other = store.root / "other.json"
    path.rename(other)
    path.symlink_to(other)
    with pytest.raises(IndexErrorState, match="Cannot read"):
        store.pin()
    lock = store.root / "writer.lock"
    lock.unlink()
    lock.symlink_to(other)
    with pytest.raises(IndexErrorState, match="lock path"):
        store.update(encoder)


def test_pin_reuses_verification_and_rechecks_digest_after_expiry(store, encoder, monkeypatch):
    store.update(encoder)
    monkeypatch.setattr(index, "monotonic", lambda: 100)
    store.client.scroll.reset_mock()
    pin = store.pin()
    retriever = HybridRetriever(dense_index=pin.dense, sparse_index=pin.sparse, embeddings=encoder)
    assert retriever.invoke("beta")
    assert [call.kwargs["with_vectors"] for call in store.client.scroll.call_args_list] == [True, False]
    original = store.client._mock_wraps.scroll

    def changed(*args, **kwargs):
        records, offset = original(*args, **kwargs)
        records[0].vector = [0.0] * 767 + [1.0]
        return records, offset

    monkeypatch.setattr(index, "monotonic", lambda: 100 + index.VECTOR_CHECK_SECONDS)
    store.client.scroll.side_effect = changed
    with pytest.raises(IndexErrorState, match="fingerprint"):
        retriever.invoke("beta")


def test_generation_change_during_retrieval_is_rejected(store, encoder):
    store.update(encoder)
    old = store.pin()
    store.update(encoder, rebuild=True)
    new = store.pin()
    retriever = HybridRetriever(dense_index=old.dense, sparse_index=old.sparse, embeddings=encoder)
    search = old.dense.search

    def switch_both(*args, **kwargs):
        results = search(*args, **kwargs)
        old.dense.generation = old.sparse.generation = new.dense.generation
        return results

    with patch.object(old.dense, "search", side_effect=switch_both):
        with pytest.raises(IndexErrorState, match="changed during retrieval"):
            retriever.invoke("beta")


def test_missing_pointer_fails_closed_for_reads_writes_and_cleanup(store, encoder):
    generation = store.update(encoder)["generation"]
    (store.root / "active.json").unlink()
    for operation in (store.pin, lambda: store.update(encoder), lambda: store.cleanup(generation)):
        with pytest.raises(IndexErrorState, match="Missing active pointer"):
            operation()
    store.client.delete_collection.assert_not_called()


def test_hybrid_request_remains_pinned_during_publication(store, encoder):
    store.update(encoder)
    pinned = store.pin()
    retriever = HybridRetriever(dense_index=pinned.dense, sparse_index=pinned.sparse, embeddings=encoder)
    store.corpus = snapshot(store.corpus.root, {"d": "delta"})
    search = pinned.dense.search

    def publish_between_branches(*args, **kwargs):
        results = search(*args, **kwargs)
        store.update(encoder)
        return results

    with patch.object(pinned.dense, "search", side_effect=publish_between_branches):
        results = retriever.compare("beta")
    assert store.pin().sparse.search("delta")
    assert results.sparse[0].page_content == "beta"
    assert {doc.id for doc in results.fused} == pinned.dense.payloads.keys()
    assert all(doc.page_content != "delta" for doc in results.results)


def test_incremental_changes_and_reader_pin(store, encoder):
    old_id = store.update(encoder)["generation"]
    pin = store.pin()
    old_vectors = pin.dense.verified_vectors()
    store.corpus = snapshot(store.corpus.root, {"a": "changed", "renamed": "beta", "d": "delta"})
    with patch.object(encoder, "embed_documents", wraps=encoder.embed_documents) as infer:
        report = store.update(encoder)
    assert {key: report[key] for key in ("added", "modified", "metadata_only", "deleted", "moved",
                                         "reused", "embedded")} == {
        "added": 1, "modified": 1, "metadata_only": 1, "deleted": 1, "moved": 1, "reused": 1, "embedded": 2,
    }
    infer.assert_called_once_with(["changed", "delta"])
    new = store.pin()
    assert new.dense.generation == new.sparse.generation == report["generation"]
    assert new.dense.corpus_identity == new.sparse.corpus_identity
    assert not new.sparse.search("gamma")
    assert pin.sparse.search("gamma") and pin.dense.generation == old_id
    old_key = pin.sparse.search("beta")[0].id
    result = new.sparse.search("beta")[0]
    assert result.id != old_key and result.metadata["path"].endswith("renamed.txt")
    assert new.dense.verified_vectors()[result.id] == old_vectors[old_key]
    assert store.rollback(old_id)["count"] == 3 and store.pin().sparse.search("gamma")


def test_metadata_change_and_duplicate_inputs(store, encoder):
    store.update(encoder)
    documents = store.corpus.policy.documents
    changed = replace(documents[0], service="gateway")
    store.corpus = GitCorpus(store.corpus.root, replace(store.corpus.policy, documents=(changed, *documents[1:])))
    report = store.update(encoder)
    assert report["metadata_only"] == 1 and report["reused"] == 3 and report["embedded"] == 0
    assert store.pin().sparse.search("alpha")[0].metadata["service"] == "gateway"
    store.corpus = snapshot(store.corpus.root, {"a": "same", "b": "same"})
    report = store.update(encoder)
    assert report["embedded"] == 1 and report["reused"] == 1


def test_contract_change_invalidates_reuse(store, encoder, monkeypatch):
    store.update(encoder)
    original = generations._contract
    monkeypatch.setattr(generations, "_contract", lambda dense, budget: {
        **original(dense, budget), "model": ["synthetic", "new-revision"],
    })
    result = store.update(encoder)
    assert result["reused"] == 0 and result["embedded"] == 3


def test_unapproved_blob_and_duplicate_chunk_fail_before_write(store, encoder, monkeypatch):
    store.update(encoder)
    previous = store.status()["active"]
    changed = snapshot(store.corpus.root, {"a": "unapproved"})
    store.corpus = GitCorpus(changed.root, replace(changed.policy, documents=store.corpus.policy.documents[:1]))
    with pytest.raises(IndexErrorState, match="Incomplete"):
        store.update(encoder)
    store.corpus = changed
    original = index.approved_documents
    monkeypatch.setattr(index, "approved_documents", lambda corpus, budget: original(corpus, budget) * 2)
    with pytest.raises(ValueError, match="Duplicate"):
        store.update(encoder)
    assert store.client.create_collection.call_count == 1
    assert json.loads((store.root / "active.json").read_bytes())["active"] == previous


@pytest.mark.parametrize("damage", ["zero", "valid_but_wrong", "missing"])
def test_invalid_cached_vectors_fail_closed(store, encoder, damage):
    store.update(encoder)
    original = store.client._mock_wraps.scroll

    def broken(*args, **kwargs):
        points, offset = original(*args, **kwargs)
        if damage == "missing":
            points.pop()
        else:
            points[0].vector = [0.0] * 768 if damage == "zero" else [0.0] * 767 + [1.0]
        return points, offset

    store.client.scroll.side_effect = broken
    with pytest.raises(IndexErrorState):
        store.update(encoder)
    with pytest.raises(IndexErrorState):
        store.pin()
    assert store.client.create_collection.call_count == 1
    store.client.scroll.side_effect = None
    assert store.status()["complete"]


@pytest.mark.parametrize("failure", ["inference", "write", "validation", "publication"])
def test_failed_update_preserves_active_generation(store, encoder, monkeypatch, failure):
    previous = store.update(encoder)["generation"]
    store.corpus = snapshot(store.corpus.root, {"a": "new content", "b": "beta"})
    with monkeypatch.context() as changes:
        if failure == "inference":
            changes.setattr(encoder, "embed_documents", Mock(side_effect=RuntimeError("inference")))
        elif failure == "write":
            def interrupted(collection, *, points, **kwargs):
                store.client._mock_wraps.upsert(collection, points=points[:1], **kwargs)
                raise RuntimeError("write")

            changes.setattr(store.client.upsert, "side_effect", interrupted)
        elif failure == "validation":
            changes.setattr(generations.np, "allclose", lambda *args, **kwargs: False)
        else:
            replace_file = os.replace

            def fail_pointer(src, dst):
                if Path(dst).name == "active.json":
                    raise OSError("publication")
                replace_file(src, dst)

            changes.setattr(os, "replace", fail_pointer)
        with pytest.raises((RuntimeError, OSError)):
            store.update(encoder)
    status = store.status()
    assert status["active"] == previous and store.pin().sparse.search("alpha")
    assert len(status["abandoned"]) == (0 if failure == "inference" else 1)
    for abandoned in status["abandoned"]:
        store.cleanup(abandoned)
    assert store.status()["abandoned"] == []
    assert store.update(encoder)["published"]


def test_writer_and_ownership_guards(store, encoder, monkeypatch):
    with store._writer():
        with pytest.raises(IndexErrorState, match="writer"):
            store.update(encoder)
    store.update(encoder)
    foreign = "a" * 32
    store.client.create_collection(
        "shira_gen_" + foreign, vectors_config=models.VectorParams(size=768, distance=models.Distance.COSINE),
    )
    monkeypatch.setattr(generations, "uuid4", lambda: Mock(hex=foreign))
    with pytest.raises(IndexErrorState, match="exists"):
        store.update(encoder, rebuild=True)
    assert store.client.collection_exists("shira_gen_" + foreign)
    record = store._indexes(store.corpus, foreign).manifest
    generations._write(store._path(foreign), record)
    with pytest.raises(IndexErrorState, match="ownership"):
        store.cleanup(foreign)
    store.client.delete_collection.assert_not_called()
    with pytest.raises(ValueError):
        store.cleanup("../active")


def test_mismatched_generation_and_tampered_manifest(store, encoder):
    first = store.update(encoder)["generation"]
    old = store.pin()
    store.update(encoder, rebuild=True)
    new = store.pin()
    with pytest.raises(IndexErrorState, match="identities"):
        HybridRetriever(dense_index=old.dense, sparse_index=new.sparse, embeddings=encoder)
    path = store._path(first)
    manifest = json.loads(path.read_bytes())
    manifest["count"] += 1
    generations._write(path, manifest)
    with pytest.raises(IndexErrorState, match="manifest"):
        store.rollback(first)
    assert store.status()["active"] == new.dense.generation


def test_cli_generation_status_and_sparse_pin(store, encoder, monkeypatch, capsys):
    store.client.close = Mock()
    monkeypatch.setattr(cli, "CorpusPolicy", lambda: store.corpus.policy)
    monkeypatch.setattr(TokenBudget, "from_files", lambda *args: store.budget)
    monkeypatch.setattr(index, "local_client", lambda port: store.client)
    monkeypatch.setattr(generations.GenerationStore, "__init__",
                        lambda self, *args: self.__dict__.update(store.__dict__))
    monkeypatch.setattr("rag.embeddings.E5Embeddings", lambda *args, **kwargs: encoder)
    args = ["rag", "--repo", str(store.corpus.root)]
    monkeypatch.setattr(sys, "argv", [*args, "update"])
    cli.main()
    report = json.loads(capsys.readouterr().out)
    assert report["embedded"] == 3
    monkeypatch.setattr(sys, "argv", [*args, "generation-status"])
    cli.main()
    assert json.loads(capsys.readouterr().out)["active"] == report["generation"]

    def forbidden(*args, **kwargs):
        raise AssertionError("Sparse generation search attempted model or database access")

    monkeypatch.setattr(index, "local_client", forbidden)
    monkeypatch.setattr("rag.embeddings.E5Embeddings", forbidden)
    monkeypatch.setattr(sys, "argv", [*args, "search", "alpha", "--method", "bm25"])
    cli.main()
    assert json.loads(capsys.readouterr().out)["results"][0]["page_content"] == "alpha"


@pytest.mark.skipif(os.getenv("SHIRA_RAG_INTEGRATION") != "1", reason="Requires local CPU models and Qdrant")
def test_live_read_only_adoption_preflight():
    root = Path(__file__).resolve().parents[2]
    budget = TokenBudget.from_files(root / "rag/.tokenizers/e5.json", root / "rag/.tokenizers/minilm.json")
    client = local_client()
    try:
        legacy = DenseIndex(client, GitCorpus(root), budget)
        vectors = generations._audited_legacy_vectors(legacy)
        assert len(vectors) == 125 and vectors.keys() == legacy.payloads.keys()
    finally:
        client.close()


@pytest.mark.skipif(os.getenv("SHIRA_RAG_INTEGRATION") != "1", reason="Requires local CPU models and Qdrant")
def test_live_incremental_rebuild_and_failure(repo):
    root = Path(__file__).resolve().parents[2]
    budget = TokenBudget.from_files(root / "rag/.tokenizers/e5.json", root / "rag/.tokenizers/minilm.json")
    encoder = E5Embeddings(budget, root / MODEL_DIR)
    client = local_client()
    store = GenerationStore(client, snapshot(repo, {"a": "alpha", "b": "beta", "c": "gamma"}), budget)
    owned = []
    try:
        first = store.update(encoder)
        owned.append(store.pin())
        with patch.object(encoder, "embed_documents", side_effect=AssertionError("Unexpected inference")):
            repeat = store.update(encoder)
        assert not repeat["published"] and repeat["embedded"] == 0
        next_corpus = snapshot(repo, {"a": "changed", "renamed": "beta", "d": "delta"})
        store.corpus = next_corpus
        update = store.update(encoder)
        assert update["reused"] == 1 and update["embedded"] == 2
        incremental = store.pin()
        owned.append(incremental)
        store.corpus = snapshot(repo, {"a": "failure"})
        with patch.object(encoder, "embed_documents", side_effect=RuntimeError("simulated inference failure")):
            with pytest.raises(RuntimeError, match="simulated"):
                store.update(encoder)
        assert store.pin().dense.generation == update["generation"]
        with patch.object(client, "upsert", side_effect=RuntimeError("simulated write failure")):
            with pytest.raises(RuntimeError, match="simulated"):
                store.update(encoder)
        [abandoned] = store.status()["abandoned"]
        assert store.pin().sparse.search("beta")
        store.cleanup(abandoned)
        store.corpus = next_corpus
        rebuild = store.update(encoder, rebuild=True)
        full = store.pin()
        owned.append(full)
        assert rebuild["embedded"] == 3 and full.dense.payloads == incremental.dense.payloads
        reference = full.dense.verified_vectors()
        for key, vector in incremental.dense.verified_vectors().items():
            assert np.allclose(vector, reference[key], atol=1e-6, rtol=0)
        with tracing_context(enabled=True):
            results = [
                HybridRetriever(dense_index=p.dense, sparse_index=p.sparse, embeddings=encoder,
                                reranker=MiniLMReranker(budget, root / RERANKER_DIR)).invoke("beta")
                for p in (incremental, full)
            ]
            assert tracing_is_enabled()
        assert results[0] == results[1]
        assert any(doc.page_content == "beta" for doc in results[0])
        assert store.rollback(first["generation"])["count"] == 3
        print("Live synthetic generation statistics", first, repeat, update, rebuild)
    finally:
        # All test readers have finished. Only remove verified, fixture-owned collections.
        for pinned in owned:
            if pinned.dense._info() is not None:
                client.delete_collection(pinned.dense._collection)
        client.close()
