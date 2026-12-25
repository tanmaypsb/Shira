"""Read-only evaluation against the frozen Shira corpus. Run with python -m rag.evaluate."""

import argparse
from collections import Counter
from contextlib import ExitStack
from dataclasses import asdict
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
from statistics import fmean, median
import subprocess
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

from . import embeddings, hybrid, reranker
from .bm25 import BM25Index
from .budget import TokenBudget
from .corpus import approved_documents, approved_payloads, corpus_fingerprint
from .generations import LEGACY_FINGERPRINT, _audited_legacy_vectors
from .index import DenseIndex, local_client
from .policy import CorpusPolicy
from .retriever import BM25Retriever, DenseRetriever
from .sources import GitCorpus

DATASET = Path(__file__).with_name("evaluation") / "v1.jsonl"
DATASET_HASH = "68fdea2f50d0a5f1f12783668872b1ae4e4b1f32deb218cb6f106016ecdc6c1c"
CORPUS_HASH = "5743f26c568a9684d846233168a42a3d5a254d93e4244ed1814a0228a7b82c7c"
CATEGORIES = {"lexical": (4, 6), "semantic": (3, 7), "api": (3, 7), "config": (3, 7),
              "history": (3, 7), "multi": (2, 3), "unanswerable": (2, 3)}
SPLITS = ("development", "held-out")
METHODS = ("BM25", "dense", "RRF", "MiniLM")
CUTOFFS = (1, 3, 5)
FIELDS = {"id", "query", "category", "split", "answerable", "relevant", "rationale"}


def citation(meta):
    path = meta["path"] or "message"
    if meta["source_type"] == "git_diff":
        sides = []
        for side in ("old", "new"):
            start = meta[f"{side}_line_start"] or "-"
            end = meta[f"{side}_line_end"] or "-"
            sides.append(f"{meta[f'{side}_revision']}:{start}-{end}")
        return f"{path}@{' -> '.join(sides)}"
    return f"{path}@{meta['revision']}:{meta['line_start']}-{meta['line_end']}"


def _unique_fields(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON key in benchmark")
    return result


def validate(rows, payloads):
    if len(payloads) != 125 or corpus_fingerprint(payloads) != CORPUS_HASH:
        raise ValueError("Incompatible evaluation corpus")
    counts = Counter()
    ids, queries = set(), set()
    for row in rows:
        if not isinstance(row, dict) or set(row) != FIELDS or any(
            not isinstance(row[key], str) or not row[key].strip()
            for key in ("id", "query", "category", "split", "rationale")
        ):
            raise ValueError("Invalid query schema")
        category, split = row["category"], row["split"]
        if category not in CATEGORIES or split not in SPLITS:
            raise ValueError("Invalid category or split")
        query = " ".join(row["query"].casefold().split())
        if query in queries or row["id"] in ids:
            raise ValueError("Duplicate query or ID")
        queries.add(query)
        ids.add(row["id"])
        counts[category, split] += 1
        relevant = row["relevant"]
        if (not isinstance(relevant, dict) or row["answerable"] is not bool(relevant)
                or row["answerable"] != (category != "unanswerable")
                or (category == "multi" and len(relevant) < 2)):
            raise ValueError("Invalid relevance judgments")
        for key, source in relevant.items():
            if key not in payloads or source != citation(payloads[key]["metadata"]):
                raise ValueError(f"Missing UUID or mismatched citation in {row['id']}")
    if any(counts[category, split] != n for category, sizes in CATEGORIES.items()
           for split, n in zip(SPLITS, sizes, strict=True)):
        raise ValueError("Incorrect category distribution")


def dataset(payloads):
    raw = DATASET.read_bytes()
    rows = [json.loads(line, object_pairs_hook=_unique_fields) for line in raw.splitlines()]
    validate(rows, payloads)
    if sha256(raw).hexdigest() != DATASET_HASH:
        raise ValueError("Benchmark changed. Review and version judgments before evaluating.")
    return rows


def metrics(ranking, relevant):
    """Use first occurrence only. A short list still has K precision slots."""
    if not relevant:
        raise ValueError("Unanswerable queries have no ranking metrics")
    unique = list(dict.fromkeys(ranking))
    result = {"candidate": len(set(unique) & relevant) / len(relevant)}
    for k in CUTOFFS:
        hits = len(set(unique[:k]) & relevant)
        result.update({f"P@{k}": hits / k, f"R@{k}": hits / len(relevant), f"H@{k}": float(hits > 0)})
    result["MRR@5"] = next((1 / i for i, key in enumerate(unique[:5], 1) if key in relevant), 0.0)
    return result


def aggregate(records):
    tables = {}
    for split in SPLITS:
        eligible = [r for r in records if r["split"] == split and r["answerable"]]
        for category in ("all", *CATEGORIES):
            group = [r for r in eligible if category == "all" or r["category"] == category]
            if not group:
                continue
            table = tables[f"{split}/{category}"] = {"n": len(group)}
            for method in METHODS:
                scores = [r["metrics"][method] for r in group]
                table[method] = {key: fmean(s[key] for s in scores) for key in scores[0]}
    return tables


def timing(samples):
    if not samples or not all(np.isfinite(v) and v >= 0 for v in samples):
        raise ValueError("Expected nonempty, finite, nonnegative durations")
    return {"n": len(samples), "mean": fmean(samples), "p50": median(samples),
            "p95": float(np.percentile(samples, 95))}


def measured(fn, *args, **kwargs):
    start = perf_counter_ns()
    value = fn(*args, **kwargs)
    return value, (perf_counter_ns() - start) / 1e6


def environment():
    cpu = next(line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
               if line.startswith("model name"))
    return {"git": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "platform": platform.platform(), "cpu": cpu, "logical_cpus": os.cpu_count(),
            "python": platform.python_version(), "threads": {k: os.getenv(k) for k in
                ("OMP_NUM_THREADS", "MKL_NUM_THREADS")},
            "packages": {name: version(name) for name in
                ("torch", "transformers", "sentence-transformers", "qdrant-client", "langchain-core",
                 "numpy", "rank-bm25", "tokenizers")}}


def budget_at(root):
    return TokenBudget.from_files(root / "rag/.tokenizers/e5.json", root / "rag/.tokenizers/minilm.json")


def configuration(budget):
    return {"corpus": CORPUS_HASH, "collection_fingerprint": LEGACY_FINGERPRINT,
            "snapshot": CorpusPolicy().snapshot, "documents": 125,
            "dataset": "v1", "dataset_sha256": DATASET_HASH, "judgments": "model-assisted, pending human review",
            "models": [[embeddings.MODEL, embeddings.REVISION], [reranker.MODEL, reranker.REVISION]],
            "device": "cpu", "batch_size": 8, "limits": asdict(budget.limits), "filters": {},
            "bm25": {"k1": 1.5, "b": 0.75}, "rrf_k": 60, "branch_k": 20, "rerank_k": 30, "top_k": 5}


def retrievers(dense, sparse, encoder, ranker):
    if dense.corpus_identity != sparse.corpus_identity or dense.generation != sparse.generation:
        raise ValueError("Inconsistent evaluation indexes")
    options = dict(dense_index=dense, sparse_index=sparse, embeddings=encoder,
                   candidate_k=20, rrf_k=60, rerank_k=30, top_k=5)
    return {"BM25": BM25Retriever(index=sparse, top_k=20).invoke,
            "dense": DenseRetriever(index=dense, embeddings=encoder, top_k=20).invoke,
            "RRF": hybrid.HybridRetriever(**options).compare,
            "MiniLM": hybrid.HybridRetriever(**options, reranker=ranker).compare}


def rankings(outputs, payloads):
    plain, reranked = outputs["RRF"], outputs["MiniLM"]
    for name, branch in (("BM25", "sparse"), ("dense", "dense")):
        if outputs[name] != getattr(plain, branch) or outputs[name] != getattr(reranked, branch):
            raise ValueError("Retrieval branches disagree")
    if plain.fused != reranked.fused or plain.results != plain.fused[:5]:
        raise ValueError("Fusion rankings disagree")
    if {doc.id for doc in plain.fused} != {doc.id for doc in plain.sparse + plain.dense}:
        raise ValueError("Fusion did not preserve the candidate union")
    lists = {"BM25": outputs["BM25"], "dense": outputs["dense"], "RRF": plain.fused,
             "MiniLM": reranked.results}
    for method, docs in lists.items():
        for doc in docs:
            original = payloads[doc.id]
            if (doc.page_content != original["text"] or
                    any(doc.metadata.get(k) != v for k, v in original["metadata"].items())):
                raise ValueError("Retrieved evidence differs from the frozen corpus")
        ids = [doc.id for doc in docs]
        if len(ids) != len(set(ids)) or len(ids) > {"BM25": 20, "dense": 20, "RRF": 40, "MiniLM": 5}[method]:
            raise ValueError("Unexpected candidate set")
    result = {name: [doc.id for doc in docs] for name, docs in lists.items()}
    if not set(result["MiniLM"]) <= set(result["RRF"][:30]):
        raise ValueError("Reranker selected a document outside the candidate pool")
    if len(result["MiniLM"]) != min(5, len(result["RRF"])):
        raise ValueError("Reranker returned an incomplete final ranking")
    return result


def record(row, ranks):
    result = {key: row[key] for key in ("id", "split", "category", "answerable")}
    result.update(final={name: ids[:5] for name, ids in ranks.items()},
                  candidates={**ranks, "MiniLM": ranks["RRF"][:30]})
    if row["answerable"]:
        relevant = set(row["relevant"])
        result["metrics"] = {name: metrics(ids, relevant) for name, ids in ranks.items()}
        result["metrics"]["MiniLM"]["candidate"] = metrics(ranks["RRF"][:30], relevant)["candidate"]
    return result


def _profile(stack, obj, name, label, durations):
    original = getattr(obj, name)

    def timed(*args, **kwargs):
        result, elapsed = measured(original, *args, **kwargs)
        durations[label] = elapsed
        return result

    stack.enter_context(patch.object(obj, name, timed))


def run_queries(rows, methods, dense, sparse, encoder, ranker, repeats):
    # Warm up on development queries only. Rotate method order across queries and passes.
    for text in ("reserve_stock", "What happens when a shopper asks for more units than are available?"):
        for method in methods.values():
            method(text)
    records, samples = {}, []
    for repeat in range(repeats):
        for i, row in enumerate(rows):
            offset = (repeat + i) % len(METHODS)
            outputs, times = {}, {}
            for name in METHODS[offset:] + METHODS[:offset]:
                with ExitStack() as stack:
                    if name == "MiniLM":
                        _profile(stack, encoder, "embed_query", "embedding", times)
                        _profile(stack, dense, "search", "dense_branch", times)
                        _profile(stack, sparse, "search", "sparse_branch", times)
                        _profile(stack, hybrid, "fuse", "fusion", times)
                        _profile(stack, ranker, "score", "reranking", times)
                    outputs[name], times[name] = measured(methods[name], row["query"])
            result = record(row, rankings(outputs, dense.payloads))
            if records.setdefault(row["id"], result) != result:
                raise ValueError(f"Non-repeatable ranking for {row['id']}")
            samples.append({"id": row["id"], "split": row["split"], "repeat": repeat, "ms": times})
    return list(records.values()), samples


def evaluate(root, split, repeats):
    cold = {}
    budget, cold["tokenizers"] = measured(budget_at, root)
    corpus = GitCorpus(root)
    client = local_client()
    try:
        dense, cold["dense_setup"] = measured(DenseIndex, client, corpus, budget)
        rows = dataset(dense.payloads)
        selected = [r for r in rows if split == "all" or split == r["split"]]
        _, cold["integrity"] = measured(_audited_legacy_vectors, dense)
        sparse, cold["BM25_setup"] = measured(BM25Index, corpus, budget)
        lexical, cold["BM25_preloaded"] = measured(BM25Index._from_dense, dense)
        if lexical.corpus_identity != sparse.corpus_identity:
            raise ValueError("BM25 construction differs across inputs")
        encoder, cold["E5_load"] = measured(embeddings.E5Embeddings, budget, root / embeddings.MODEL_DIR)
        ranker = reranker.MiniLMReranker(budget, root / reranker.MODEL_DIR)
        _, cold["MiniLM_load"] = measured(reranker._load_model, ranker.directory)
        methods = retrievers(dense, sparse, encoder, ranker)
        records, samples = run_queries(selected, methods, dense, sparse, encoder, ranker, repeats)
        _audited_legacy_vectors(dense)
        return {"environment": environment(), "server": client.info().version,
                "config": configuration(budget), "split": split,
                "repeats": repeats, "cold_ms": cold, "records": records, "samples": samples,
                "metrics": aggregate(records),
                "latency_ms": {key: timing([s["ms"][key] for s in samples]) for key in samples[0]["ms"]}}
    finally:
        client.close()


def summary(report):
    lines = []
    for name, table in report["metrics"].items():
        keys = list(table["BM25"])
        lines.append(f"{name} (n={table['n']})")
        lines.append("method " + " ".join(keys))
        for method in METHODS:
            lines.append(method + " " + " ".join(f"{table[method][key]:.4f}" for key in keys))
    lines.append("Unanswerable queries, number of returned results")
    for row in report["records"]:
        if not row["answerable"]:
            lines.append(row["id"] + " " + " ".join(f"{m}={len(row['final'][m])}" for m in METHODS))
    lines.append("Warm latency in ms, n mean P50 P95")
    for name, values in report["latency_ms"].items():
        lines.append(f"{name} {values['n']} {values['mean']:.3f} {values['p50']:.3f} {values['p95']:.3f}")
    lines.append("Cold setup ms " + json.dumps(report["cold_ms"]))
    return "\n".join(lines)


def save(root, name, report):
    directory = root / "data/rag-evaluation"
    if directory.parent.is_symlink() or directory.is_symlink():
        raise ValueError("Expected a local artifact directory")
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.json"
    if path.is_symlink():
        raise ValueError("Refusing symlinked artifact")
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("validate", "run", "ann", "pin"))
    parser.add_argument("--split", choices=(*SPLITS, "all"), default="all")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("Expected positive repetitions")
    root = GitCorpus(Path.cwd()).root
    if args.command == "validate":
        payloads = approved_payloads(approved_documents(GitCorpus(root), budget_at(root)))
        rows = dataset(payloads)
        print("Validated", len(rows), "queries,", sum(len(r["relevant"]) for r in rows), "judgments", DATASET_HASH)
        return
    if args.command == "run":
        report = evaluate(root, args.split, args.repeats)
        print(summary(report))
        print(save(root, args.split, report))
        return
    from .ann import experiment
    report = experiment(root, args.command)
    print(json.dumps({k: v for k, v in report.items() if k != "samples"}, indent=2, allow_nan=False))
    print(save(root, args.command, report))


if __name__ == "__main__":
    main()
