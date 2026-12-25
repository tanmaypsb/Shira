"""Disposable Qdrant experiments. Never attach a production port or volume."""

from contextlib import contextmanager
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from uuid import uuid4

import httpx
import numpy as np
from qdrant_client import models

from .embeddings import DIMENSIONS, E5Embeddings, MODEL_DIR
from .evaluate import budget_at, configuration, environment, measured, timing
from .generations import GenerationStore
from .index import HNSW_EF, HNSW_M, local_client
from .sources import GitCorpus

IMAGE = "qdrant/qdrant:v1.18.0@sha256:b3063c673f3973877c038eeecc392bad5011f072ee7892b56c9a8e204a3bdea9"
SEED = 20261225
COUNT = 20_000
QUERIES = 100
CUTOFFS = (1, 5, 10, 20)
COLLECTION = "synthetic_ann"


def docker(*args):
    return subprocess.check_output(["docker", *args], text=True, timeout=60).strip()


@contextmanager
def disposable():
    name = "shira-eval-" + uuid4().hex
    container = docker("run", "--rm", "-d", "--pull=never", "--name", name,
                       "--label", "shira.rag.experiment=true", "--cpus", "4", "--memory", "2g",
                       "--tmpfs", "/qdrant/storage:size=1g", "--tmpfs", "/qdrant/snapshots:size=128m",
                       "--publish", "127.0.0.1::6333", "--env", "QDRANT__TELEMETRY_DISABLED=true", IMAGE)
    try:
        binding = docker("port", container, "6333/tcp")
        match = re.fullmatch(r"127\.0\.0\.1:([0-9]+)", binding)
        if not match or int(match[1]) == 6333:
            raise RuntimeError("Expected a separate loopback-only port")
        port = int(match[1])
        url = f"http://127.0.0.1:{port}"
        deadline = monotonic() + 45
        with httpx.Client(base_url=url, trust_env=False, timeout=5) as http:
            while monotonic() < deadline:
                try:
                    if http.get("/readyz").is_success:
                        break
                except httpx.ConnectError:
                    pass
                sleep(0.2)
            else:
                raise RuntimeError("Disposable Qdrant failed to start")
            client = local_client(port)
            try:
                if client.get_collections().collections:
                    raise RuntimeError("Expected empty disposable storage")
                yield client, http
            finally:
                client.close()
    finally:
        docker("rm", "-f", "-v", container)


def recall(exact, approximate):
    if len(exact) != len(approximate) or not exact:
        raise ValueError("Expected paired search results")
    for ranking in (*exact, *approximate):
        if len(ranking) != 20 or len(set(ranking)) != 20:
            raise ValueError("Expected 20 distinct neighbors per query")
    return {str(k): sum(len(set(a[:k]) & set(b[:k])) for a, b in zip(exact, approximate, strict=True))
            / (k * len(exact)) for k in CUTOFFS}


def normalized(rng, n):
    values = rng.standard_normal((n, DIMENSIONS), dtype=np.float32)
    values /= np.linalg.norm(values, axis=1, keepdims=True)
    if not np.isfinite(values).all() or not np.allclose(np.linalg.norm(values, axis=1), 1, atol=1e-6, rtol=0):
        raise ValueError("Invalid synthetic vectors")
    return values


def counters(http):
    response = http.get("/telemetry", params={"details_level": 4})
    response.raise_for_status()
    collections = response.json()["result"]["collections"]["collections"]
    [collection] = [c for c in collections if c["id"] == COLLECTION]
    searches = [s for shard in collection["shards"] for segment in shard["local"]["segments"]
                for s in segment.get("vector_index_searches", [])]
    return {key: sum(s.get(key, {}).get("count", 0) for s in searches)
            for key in ("unfiltered_plain", "unfiltered_hnsw", "unfiltered_exact")}


def build(client, vectors):
    client.create_collection(
        COLLECTION, vectors_config=models.VectorParams(size=DIMENSIONS, distance=models.Distance.COSINE),
        shard_number=1, hnsw_config=models.HnswConfigDiff(m=HNSW_M, ef_construct=HNSW_EF),
        optimizers_config=models.OptimizersConfigDiff(
            default_segment_number=1, max_optimization_threads=1, indexing_threshold=0,
        ),
    )
    for first in range(0, len(vectors), 256):
        batch = vectors[first:first + 256]
        client.upsert(COLLECTION, points=models.Batch(ids=list(range(first, first + len(batch))),
                                                      vectors=batch.tolist()), wait=True)
    # Avoid a small, unindexed tail when background optimization starts during upload.
    client.update_collection(COLLECTION, optimizers_config=models.OptimizersConfigDiff(indexing_threshold=10000))
    deadline = monotonic() + 300
    while monotonic() < deadline:
        info = client.get_collection(COLLECTION)
        if (info.points_count == info.indexed_vectors_count == len(vectors)
                and info.status == models.CollectionStatus.GREEN):
            return info
        sleep(0.25)
    raise RuntimeError(f"Index did not finish, indexed {info.indexed_vectors_count} of {len(vectors)}")


def ann(client, http):
    rng = np.random.default_rng(SEED)
    vectors, queries = normalized(rng, COUNT), normalized(rng, QUERIES)
    info, build_ms = measured(build, client, vectors)
    hnsw = info.config.hnsw_config
    if (hnsw.m, hnsw.ef_construct) != (HNSW_M, HNSW_EF):
        raise RuntimeError("Unexpected HNSW configuration")
    if info.indexed_vectors_count * DIMENSIONS * 4 / 1024 <= hnsw.full_scan_threshold:
        raise RuntimeError("Dataset below full-scan threshold")

    def search(vector, exact):
        result = client.query_points(
            COLLECTION, query=vector, limit=20, with_payload=False, with_vectors=False,
            search_params=models.SearchParams(exact=exact, hnsw_ef=HNSW_EF),
        )
        return [p.id for p in result.points]

    query_lists = queries.tolist()
    for vector in query_lists[:5]:
        search(vector, True)
        search(vector, False)
    before = counters(http)
    samples = []
    for i, vector in enumerate(query_lists):
        values = {}
        for exact in (True, False) if i % 2 == 0 else (False, True):
            name = "exact" if exact else "ann"
            values[name], values[name + "_ms"] = measured(search, vector, exact)
        samples.append(values)
    after = counters(http)
    delta = {k: after[k] - v for k, v in before.items()}
    if (delta["unfiltered_hnsw"] < QUERIES or delta["unfiltered_exact"] < QUERIES
            or delta["unfiltered_plain"] != 0):
        raise RuntimeError(f"Unconfirmed HNSW traversal: {delta}")
    return {"seed": SEED, "vectors": COUNT, "queries": QUERIES, "dimensions": DIMENSIONS,
            "indexed": info.indexed_vectors_count, "segments": info.segments_count, "distance": "Cosine",
            "hnsw": hnsw.model_dump(), "search_ef": HNSW_EF, "build_ms": build_ms,
            "upload_indexing_threshold": 0, "indexing_threshold": info.config.optimizer_config.indexing_threshold,
            "telemetry_delta": delta,
            "recall": recall([s["exact"] for s in samples], [s["ann"] for s in samples]),
            "latency_ms": {key: timing([s[key + "_ms"] for s in samples]) for key in ("exact", "ann")},
            "samples": samples}


def pin(root, client):
    """Build fresh vectors in temporary storage. No legacy collection or production pointer."""
    budget = budget_at(root)
    encoder = E5Embeddings(budget, root / MODEL_DIR)
    with TemporaryDirectory() as directory:
        store = GenerationStore(client, GitCorpus(root), budget)
        store.root = Path(directory) / "rag"
        built = store.update(encoder, rebuild=True)
        pinned = store.pin()
        config = configuration(budget)
        # The disposable generation has its own vector digest, independent of the legacy audit.
        del config["collection_fingerprint"]
        config["generation_vectors_sha256"] = pinned.manifest["vectors_sha256"]
        if pinned.dense.corpus_identity[1] != config["corpus"] or built["added"] != 125:
            raise ValueError("Unexpected pin fixture")
        samples = []
        for _ in range(10):
            fresh, elapsed = measured(store.pin)
            _, integrity = measured(fresh.dense.verified_vectors)
            _, sparse = measured(store.pin, sparse_only=True)
            samples.append({"pin": elapsed, "inventory": integrity, "sparse_pin": sparse})
        return {"config": config, "samples": samples,
                "latency_ms": {key: timing([s[key] for s in samples]) for key in samples[0]}}


def experiment(root, command):
    if command not in ("pin", "ann"):
        raise ValueError("Unknown experiment")
    with disposable() as (client, http):
        report = ann(client, http) if command == "ann" else pin(root, client)
        return {"environment": environment(), "image": IMAGE, "server": client.info().version, **report}
