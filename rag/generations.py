"""Local, single-writer publication of immutable dense and sparse generations."""

from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from uuid import UUID, uuid4

import numpy as np

from .bm25 import BM25Index
from .budget import TokenBudget, TokenLimits
from .corpus import IndexErrorState
from .embeddings import DIMENSIONS, PASSAGE_PREFIX, E5Embeddings
from .index import DenseIndex
from .policy import CorpusPolicy, ReviewedDocument, ReviewedSource
from .sources import GitCorpus

SCHEMA = 1
LEGACY_FINGERPRINT = "1194f3b7358ecc2d35cc85c49569874f2e44e60d6e9d49d127def6455ce94351"


def _json(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _digest(value) -> str:
    return sha256(_json(value)).hexdigest()


def _write(path: Path, value: dict) -> None:
    """The rename is the publication point. Never truncate an existing pointer."""
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(_json(value))
            handle.flush()
            os.fsync(handle.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def _read(path: Path) -> dict:
    try:
        if path.is_symlink() or not path.is_file():
            raise ValueError("Expected a regular generation file")
        raw = path.read_bytes()
        value = json.loads(raw)
        if not isinstance(value, dict) or type(value.get("schema")) is not int or value["schema"] != SCHEMA:
            raise ValueError("Unsupported manifest")
        if raw != _json(value):
            raise ValueError("Noncanonical generation record")
        return value
    except (OSError, ValueError, RecursionError) as error:
        raise IndexErrorState(f"Cannot read generation record {path.name}") from error


def _id(value: str) -> str:
    if not isinstance(value, str) or len(value) != 32 or UUID(value).hex != value:
        raise ValueError("Expected a generation UUID in lowercase hex")
    return value


def _valid_digest(value) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _audited_legacy_vectors(legacy: DenseIndex) -> dict:
    """Verify the exact audited Stage 4 inventory, including vector values."""
    vectors = legacy.verified_vectors()
    points = [(key, legacy.payloads[key], vectors[key]) for key in sorted(vectors)]
    if _digest(points) != LEGACY_FINGERPRINT:
        raise IndexErrorState("Legacy collection differs from the audited fingerprint")
    return vectors


def _contract(dense: DenseIndex, budget: TokenBudget) -> dict:
    return {
        "model": list(dense._model_identity), "dimensions": DIMENSIONS, "normalized": True,
        "passage_prefix": PASSAGE_PREFIX, "tokenizer": sha256(budget.e5.to_str().encode()).hexdigest(),
        "embedding_limit": budget.limits.embedding,
    }


def _chunks(dense: DenseIndex) -> dict:
    return {
        key: {
            "metadata": payload["metadata"],
            "input_sha256": sha256((PASSAGE_PREFIX + payload["text"]).encode()).hexdigest(),
        }
        for key, payload in dense.payloads.items()
    }


def _location(chunk: dict) -> tuple:
    meta = chunk["metadata"]
    return tuple(meta.get(field) for field in (
        "repo_id", "source_type", "path", "incident_id", "symbol", "heading",
        "line_start", "column_start", "old_line_start", "new_line_start",
    ))


def _changes(old: dict, new: dict) -> dict:
    """Pair exact UUIDs, then moved text, then logical locations, one to one."""
    counts = dict.fromkeys(("unchanged", "added", "modified", "metadata_only", "deleted", "moved"), 0)
    remaining = set(old)
    pending = set(new)
    for key in sorted(remaining & pending):
        if old[key] == new[key]:
            counts["unchanged"] += 1
        elif old[key]["input_sha256"] == new[key]["input_sha256"]:
            counts["metadata_only"] += 1
        else:
            counts["modified"] += 1
        remaining.remove(key)
        pending.remove(key)
    for match in (lambda chunk: chunk["input_sha256"], _location):
        candidates = {}
        for key in sorted(remaining, reverse=True):
            candidates.setdefault(match(old[key]), []).append(key)
        for key in sorted(pending):
            matches = candidates.get(match(new[key]))
            if matches:
                prior = matches.pop()
                remaining.remove(prior)
                pending.remove(key)
                if old[prior]["input_sha256"] != new[key]["input_sha256"]:
                    counts["modified"] += 1
                else:
                    counts["metadata_only"] += 1
                    if _location(old[prior]) != _location(new[key]):
                        counts["moved"] += 1
    counts.update(added=len(pending), deleted=len(remaining))
    return counts


@dataclass(frozen=True)
class Generation:
    dense: DenseIndex
    sparse: BM25Index
    manifest: dict


class GenerationStore:
    """One trusted local directory per repository and Qdrant instance."""

    def __init__(self, client, corpus: GitCorpus, budget: TokenBudget, *, _test_only=False):
        self.client = client
        self.corpus = corpus
        self.budget = budget
        self.root = corpus.root / "data/rag"
        self._test_only = _test_only

    @contextmanager
    def _writer(self):
        self._check_root()
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        lock_path = self.root / "writer.lock"
        if lock_path.is_symlink():
            raise IndexErrorState("Invalid writer lock path")
        with lock_path.open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise IndexErrorState("Another generation writer is active") from error
            yield

    def _check_root(self):
        if self.root.is_symlink() or self.root.parent.is_symlink():
            raise IndexErrorState("Generation directory must be local and free of symlinks")

    def _publish(self, pointer: dict) -> None:
        _write(self.root / "active.json", {**pointer, "checksum": _digest(pointer)})

    def _pointer(self) -> dict:
        self._check_root()
        path = self.root / "active.json"
        if not path.exists() and not path.is_symlink():
            if any(self.root.glob("generation-*.json")):
                raise IndexErrorState("Missing active pointer for existing generation records")
            return {"schema": SCHEMA, "active": None, "published": {}}
        pointer = _read(path)
        if pointer.pop("checksum", None) != _digest(pointer):
            raise IndexErrorState("Invalid active generation pointer checksum")
        published = pointer.get("published")
        active = pointer.get("active")
        if (not isinstance(published, dict) or "active" not in pointer
                or (published and (not isinstance(active, str) or active not in published))
                or (not published and active is not None)):
            raise IndexErrorState("Invalid active generation pointer")
        for key, digest in published.items():
            _id(key)
            if not _valid_digest(digest):
                raise IndexErrorState("Invalid published manifest digest")
        return pointer

    def _path(self, generation: str) -> Path:
        return self.root / f"generation-{_id(generation)}.json"

    def _manifest(self, pointer: dict, generation: str) -> dict:
        if generation not in pointer["published"]:
            raise IndexErrorState("Generation has not been published")
        record = _read(self._path(generation))
        if (record.get("generation") != generation or _digest(record) != pointer["published"][generation]
                or not _valid_digest(record.get("vectors_sha256"))):
            raise IndexErrorState("Invalid published generation manifest")
        return record

    def _indexes(self, corpus, generation, *, budget=None, k1=1.5, b=0.75) -> Generation:
        budget = budget or self.budget
        dense = DenseIndex(self.client, corpus, budget, _generation=generation, _test_only=self._test_only)
        sparse = BM25Index._from_dense(dense, k1=k1, b=b)
        if (dense.corpus_identity != sparse.corpus_identity or len(sparse) != len(dense.payloads)
                or sparse.generation != dense.generation):
            raise IndexErrorState("Dense and sparse generation mismatch")
        policy = asdict(corpus.policy)
        policy.pop("held_out_terms")
        manifest = {
            "schema": SCHEMA, "generation": generation, "collection": dense._collection,
            "identity": dense._identity, "count": len(sparse), "chunks": _chunks(dense),
            "approval": policy, "exclusions_sha256": _digest(corpus.policy.held_out_terms),
            "embedding": _contract(dense, budget), "limits": asdict(budget.limits),
            "chunker_schema": 1, "lexical": {"schema": 1, "k1": 1.5, "b": 0.75},
        }
        return Generation(dense, sparse, manifest)

    def _restore(self, record: dict, *, k1=1.5, b=0.75) -> Generation:
        # Re-read the original reviewed Git objects. Never ingest manifest text.
        try:
            approval = record["approval"]
            policy = CorpusPolicy(
                snapshot=approval["snapshot"], history=tuple(approval["history"]),
                sources=tuple(ReviewedSource(**source) for source in approval["sources"]),
                documents=tuple(ReviewedDocument(**doc) for doc in approval["documents"]),
                held_out_terms=self.corpus.policy.held_out_terms,
            )
            budget = replace(self.budget, limits=TokenLimits(**record["limits"]))
        except (KeyError, TypeError, ValueError, AttributeError) as error:
            raise IndexErrorState("Invalid generation policy or token limits") from error
        pinned = self._indexes(GitCorpus(self.corpus.root, policy), record["generation"], budget=budget, k1=k1, b=b)
        expected = {key: value for key, value in record.items() if key != "vectors_sha256"}
        if _digest(pinned.manifest) != _digest(expected):
            raise IndexErrorState("Generation differs from approved sources or configuration")
        pinned.manifest["vectors_sha256"] = record.get("vectors_sha256")
        return pinned

    def _verified(self, pinned: Generation) -> dict:
        return pinned.dense.verified_vectors(expected_digest=pinned.manifest["vectors_sha256"])

    def pin(self, *, k1=1.5, b=0.75, sparse_only=False) -> Generation | None:
        pointer = self._pointer()
        return self._pin(pointer, k1=k1, b=b, sparse_only=sparse_only)

    def _pin(self, pointer, *, k1=1.5, b=0.75, sparse_only=False):
        if pointer["active"] is None:
            return None
        pinned = self._restore(self._manifest(pointer, pointer["active"]), k1=k1, b=b)
        if not sparse_only:
            self._verified(pinned)
        return pinned

    def status(self) -> dict:
        pointer = self._pointer()
        pinned = self._pin(pointer)
        abandoned = sorted(
            path.stem.removeprefix("generation-") for path in self.root.glob("generation-*.json")
            if path.stem.removeprefix("generation-") not in pointer["published"]
        )
        return {
            "active": pointer["active"], "published": sorted(pointer["published"]), "abandoned": abandoned,
            "collection": pinned.dense._collection if pinned else None,
            "count": len(pinned.sparse) if pinned else 0,
            "corpus_identity": pinned.dense.corpus_identity if pinned else None,
            "embedding": pinned.manifest["embedding"] if pinned else None,
            "vectors_sha256": pinned.manifest["vectors_sha256"] if pinned else None,
            "limits": pinned.manifest["limits"] if pinned else None,
            "complete": pinned is not None,
        }

    def update(self, embeddings: E5Embeddings, *, rebuild=False, adopt=False) -> dict:
        with self._writer():
            pointer = self._pointer()
            active = pointer["active"]
            if adopt and (active or rebuild):
                raise ValueError("Adoption requires an empty generation store and incremental update")
            current = self._indexes(self.corpus, uuid4().hex)
            current.dense.require_model(embeddings)
            record = current.manifest
            old = self._manifest(pointer, active) if active else None
            stats = _changes(old["chunks"] if old else {}, record["chunks"])
            vectors = {}
            if adopt:
                legacy = DenseIndex(self.client, self.corpus, self.budget, _test_only=self._test_only)
                vectors = legacy.verified_vectors() if self._test_only else _audited_legacy_vectors(legacy)
                old = {**record, "chunks": _chunks(legacy)}
                stats = _changes(old["chunks"], record["chunks"])
            elif (old and not rebuild and old["embedding"] == record["embedding"]
                  and old["exclusions_sha256"] == record["exclusions_sha256"]):
                previous = self._restore(old)
                vectors = self._verified(previous)
                if (previous.dense.corpus_identity == current.dense.corpus_identity
                        and old["limits"] == record["limits"]
                        and _digest(old["approval"]) == _digest(record["approval"])):
                    return {**stats, "generation": active, "published": False,
                            "reused": len(vectors), "embedded": 0}
            cache = {old["chunks"][key]["input_sha256"]: vector for key, vector in vectors.items()}
            missing = {}
            for key, chunk in record["chunks"].items():
                digest = chunk["input_sha256"]
                if digest not in cache:
                    missing[digest] = current.dense.payloads[key]["text"]
            if missing:
                encoded = embeddings.embed_documents(list(missing.values()))
                cache.update(zip(missing, encoded, strict=True))
            points = {key: cache[chunk["input_sha256"]] for key, chunk in record["chunks"].items()}
            generation = record["generation"]
            path = self._path(generation)
            if path.exists() or path.is_symlink() or self.client.collection_exists(record["collection"]):
                raise IndexErrorState("Generation already exists")
            if not (self.root / "active.json").exists():
                self._publish(pointer)
            _write(path, record)
            stored = current.dense._populate_generation(points)
            if any(not np.allclose(stored[key], vector, atol=1e-6, rtol=0) for key, vector in points.items()):
                raise IndexErrorState("Stored generation vectors differ from submitted vectors")
            record["vectors_sha256"] = _digest(stored)
            _write(path, record)
            if _digest(_read(path)) != _digest(record):
                raise IndexErrorState("Generation manifest verification failed")
            pointer["published"][generation] = _digest(record)
            pointer["active"] = generation
            self._publish(pointer)
            return {**stats, "generation": generation, "published": True,
                    "reused": len(points) - len(missing), "embedded": len(missing)}

    def rollback(self, generation: str) -> dict:
        with self._writer():
            pointer = self._pointer()
            pinned = self._restore(self._manifest(pointer, _id(generation)))
            self._verified(pinned)
            pointer["active"] = generation
            self._publish(pointer)
            return {"active": generation, "count": len(pinned.sparse)}

    def cleanup(self, generation: str) -> dict:
        """Only unpublished collections are eligible. Retain all possible reader pins."""
        with self._writer():
            if _id(generation) in self._pointer()["published"]:
                raise IndexErrorState("Cannot clean up a published generation")
            path = self._path(generation)
            record = _read(path)
            if record.get("generation") != generation:
                raise IndexErrorState("Staging identity mismatch")
            pinned = self._restore(record)
            if pinned.dense._info() is not None:
                pinned.dense._existing_ids(check_vectors=False)
                self.client.delete_collection(pinned.dense._collection)
            path.unlink()
            return {"cleaned": generation}
