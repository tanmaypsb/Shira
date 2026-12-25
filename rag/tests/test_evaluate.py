"""Frozen benchmark checks and synthetic metric and isolation fixtures."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from langchain_core.documents import Document
import pytest

from rag import ann, evaluate
from rag.corpus import approved_documents, approved_payloads
from rag.policy import CorpusPolicy, ReviewedDocument
from rag.sources import GitCorpus


@pytest.fixture(scope="module")
def payloads():
    root = Path(__file__).resolve().parents[2]
    return approved_payloads(approved_documents(GitCorpus(root), evaluate.budget_at(root)))


def test_frozen_dataset_and_source_boundaries(payloads):
    rows = evaluate.dataset(payloads)
    assert len(rows) == 60 and sum(len(row["relevant"]) for row in rows) == 170
    assert sum(row["split"] == "held-out" for row in rows) == 40
    assert sum(row["answerable"] for row in rows) == 55
    assert not any("evaluation" in (p["metadata"]["path"] or "") for p in payloads.values())
    assert not any(row["query"] == p["text"] for row in rows for p in payloads.values())
    assert all(row["split"] == "development" for row in rows
               if row["id"] in {"lexical-01", "lexical-02", "lexical-03", "semantic-01", "semantic-02",
                                "semantic-03", "api-01", "api-02", "config-01"})
    with pytest.raises(ValueError):
        ReviewedDocument("rag/evaluation/v1.jsonl", "a" * 40)
    assert all("evaluation" not in source.path for source in CorpusPolicy().sources)
    assert not CorpusPolicy().documents


@pytest.mark.parametrize("damage", ["missing", "citation", "duplicate", "split", "empty", "status", "schema"])
def test_invalid_judgments(payloads, damage):
    rows = evaluate.dataset(payloads)
    row = rows[0]
    if damage == "missing":
        row["relevant"]["bad"] = "unknown"
    elif damage == "citation":
        row["relevant"][next(iter(row["relevant"]))] = "wrong lines"
    elif damage == "duplicate":
        rows[-1]["query"] = row["query"].upper()
    elif damage == "split":
        row["split"] = "held-out"
    elif damage == "empty":
        row["relevant"] = {}
    elif damage == "status":
        row["answerable"] = False
    else:
        del row["rationale"]
    with pytest.raises(ValueError):
        evaluate.validate(rows, payloads)


def test_duplicate_json_keys_rejected():
    with pytest.raises(ValueError, match="Duplicate"):
        evaluate._unique_fields([("id", 1), ("id", 2)])


def test_dataset_and_corpus_fingerprints_reject_valid_looking_drift(payloads, monkeypatch, tmp_path):
    path = tmp_path / "v1.jsonl"
    path.write_bytes(evaluate.DATASET.read_bytes().replace(b"Both route definitions", b"Both definitions"))
    monkeypatch.setattr(evaluate, "DATASET", path)
    with pytest.raises(ValueError, match="Benchmark changed"):
        evaluate.dataset(payloads)
    changed = deepcopy(payloads)
    changed[next(iter(changed))]["text"] += "\n"
    with pytest.raises(ValueError, match="Incompatible evaluation corpus"):
        evaluate.dataset(changed)


def test_metric_deduplication_and_short_lists():
    result = evaluate.metrics(["x", "x", "b", "b", "a"], {"a", "b", "c"})
    assert result == pytest.approx({"candidate": 2/3, "P@1": 0, "P@3": 2/3, "P@5": 2/5,
                                    "R@1": 0, "R@3": 2/3, "R@5": 2/3, "MRR@5": 0.5,
                                    "H@1": 0, "H@3": 1, "H@5": 1})
    assert all(v == 0 for v in evaluate.metrics([], {"a"}).values())
    with pytest.raises(ValueError):
        evaluate.metrics(["a"], set())


def test_cutoffs_and_separate_unanswerables():
    ids = [str(i) for i in range(40)]
    ranks = {"BM25": ids[:20], "dense": ids[:20], "RRF": ids, "MiniLM": ids[25:30]}
    row = dict(id="one", category="multi", split="held-out", answerable=True, relevant={"25", "35"})
    first = evaluate.record(row, ranks)
    assert first["metrics"]["RRF"]["candidate"] == 1
    assert first["metrics"]["MiniLM"]["candidate"] == 0.5
    assert first["metrics"]["BM25"]["candidate"] == 0
    assert first["metrics"]["MiniLM"]["P@5"] == 0.2
    assert first["metrics"]["RRF"]["R@5"] == 0
    other = evaluate.record(dict(row, id="two", split="development"), ranks)
    missing = evaluate.record(dict(row, id="three", answerable=False, category="unanswerable", relevant={}), ranks)
    assert "metrics" not in missing and len(missing["final"]["dense"]) == 5
    table = evaluate.aggregate([first, other, missing])
    assert table["held-out/all"]["n"] == table["development/all"]["n"] == 1
    assert "held-out/unanswerable" not in table
    assert table["held-out/multi"]["RRF"]["candidate"] == 1


def test_configuration_parity_and_repeatability(payloads):
    key = next(iter(payloads))
    source = payloads[key]
    doc = Document(id=key, page_content=source["text"], metadata=source["metadata"])
    branch = [doc]
    output = SimpleNamespace(sparse=branch, dense=branch, fused=branch, results=branch)
    outputs = {"BM25": branch, "dense": branch, "RRF": output, "MiniLM": output}
    assert evaluate.rankings(outputs, payloads) == evaluate.rankings(deepcopy(outputs), payloads)
    outputs["MiniLM"] = SimpleNamespace(sparse=branch, dense=branch, fused=branch, results=[])
    with pytest.raises(ValueError, match="incomplete"):
        evaluate.rankings(outputs, payloads)
    outputs["MiniLM"] = SimpleNamespace(sparse=branch, dense=branch, fused=[], results=[])
    with pytest.raises(ValueError, match="Fusion"):
        evaluate.rankings(outputs, payloads)
    outputs["dense"] = []
    with pytest.raises(ValueError, match="branches"):
        evaluate.rankings(outputs, payloads)


def test_production_retrieval_configuration():
    dense = Mock(spec=evaluate.DenseIndex, corpus_identity=("rev", "hash"))
    sparse = Mock(spec=evaluate.BM25Index, corpus_identity=dense.corpus_identity)
    dense.generation = sparse.generation = None
    budget = Mock()
    encoder = Mock(spec=evaluate.embeddings.E5Embeddings, budget=budget)
    ranker = Mock(spec=evaluate.reranker.MiniLMReranker, budget=budget)
    methods = evaluate.retrievers(dense, sparse, encoder, ranker)
    assert methods["BM25"].__self__.top_k == methods["dense"].__self__.top_k == 20
    for name in ("RRF", "MiniLM"):
        hybrid = methods[name].__self__
        assert (hybrid.candidate_k, hybrid.rrf_k, hybrid.rerank_k, hybrid.top_k) == (20, 60, 30, 5)
        assert hybrid.filters == {}
    assert methods["RRF"].__self__.reranker is None
    assert methods["MiniLM"].__self__.reranker is not None
    sparse.corpus_identity = ("rev", "wrong")
    with pytest.raises(ValueError, match="Inconsistent"):
        evaluate.retrievers(dense, sparse, None, None)


def test_timing_and_serialization(tmp_path):
    assert evaluate.timing([1, 2, 3, 4]) == pytest.approx({"n": 4, "mean": 2.5, "p50": 2.5, "p95": 3.85})
    for invalid in ([], [float("nan")], [-1]):
        with pytest.raises(ValueError):
            evaluate.timing(invalid)
    report = {"metrics": {}, "records": [], "cold_ms": {}, "latency_ms": {"dense": evaluate.timing([1.0])}}
    assert "dense 1 1.000" in evaluate.summary(report)
    assert evaluate.save(tmp_path, "test", report).parent == tmp_path / "data/rag-evaluation"
    with pytest.raises(ValueError):
        evaluate.save(tmp_path, "test", {"value": float("inf")})


def test_ann_recall_with_known_overlap():
    exact = list(range(20))
    approx = [1, 2, 3, 4, 5, 0, *range(6, 19), 30]
    assert ann.recall([exact], [approx]) == {"1": 0, "5": 0.8, "10": 1, "20": 0.95}
    with pytest.raises(ValueError):
        ann.recall([exact], [[0] * 20])
    with pytest.raises(ValueError):
        ann.recall([exact], [])


def test_disposable_cleanup_on_failure(monkeypatch):
    docker = Mock(side_effect=["owned", "127.0.0.1:6333", "owned"])
    monkeypatch.setattr(ann, "docker", docker)
    with pytest.raises(RuntimeError, match="separate"):
        with ann.disposable():
            pytest.fail("Production port must be refused")
    command = docker.call_args_list[0].args
    assert "--tmpfs" in command and "--volume" not in command and "127.0.0.1::6333" in command
    assert docker.call_args_list[-1].args == ("rm", "-f", "-v", "owned")


def test_traversal_counters_require_owned_collection():
    stats = {"unfiltered_hnsw": {"count": 7}, "unfiltered_exact": {"count": 4}}
    shard = {"local": {"segments": [{"vector_index_searches": [stats]}]}}
    http = Mock()
    http.get.return_value.json.return_value = {
        "result": {"collections": {"collections": [{"id": ann.COLLECTION, "shards": [shard]}]}}
    }
    assert ann.counters(http) == {"unfiltered_hnsw": 7, "unfiltered_exact": 4, "unfiltered_plain": 0}
