"""Dense Qdrant index for one immutable, approved Shira corpus."""

from dataclasses import dataclass
from hashlib import sha256
import json
from time import monotonic
from uuid import UUID

from langchain_core.documents import Document
from qdrant_client import QdrantClient, models

from .budget import TokenBudget
from .corpus import (
    FILTER_FIELDS, IndexErrorState, approved_documents, approved_payloads, corpus_fingerprint, validate_search,
)
from .embeddings import DIMENSIONS, MODEL, REVISION, TEST_IDENTITY, E5Embeddings, validate_vector
from .sources import GitCorpus

COLLECTION = "shira_dense_v1"
HNSW_M = 16
HNSW_EF = 100
VECTOR_CHECK_SECONDS = 30


def local_client(port: int = 6333) -> QdrantClient:
    if not 1 <= port <= 65535:
        raise ValueError("Invalid Qdrant port")
    return QdrantClient(
        host="127.0.0.1", port=port, timeout=10, trust_env=False, check_compatibility=False,
    )


@dataclass
class Inventory:
    present: set[str]
    invalid: set[str]


class DenseIndex:
    """Only create or fill the matching collection. No deletion or replacement path."""

    def __init__(self, client: QdrantClient, corpus: GitCorpus, budget: TokenBudget, *,
                 _test_only=False, _generation=None):
        if _test_only and isinstance(client, QdrantClient):
            raise ValueError("Synthetic indexing requires a database double")
        self.client = client
        self._collection = "shira_dense_test" if _test_only else COLLECTION
        self.generation = _generation
        self._model_identity = TEST_IDENTITY if _test_only else (MODEL, REVISION)
        self._limits = budget.limits
        self._verified_at: float | None = None
        self._vector_digest: str | None = None
        self.payloads = approved_payloads(approved_documents(corpus, budget))
        self._identity = {
            "owner": "shira-test" if _test_only else "shira", "schema": 1,
            "snapshot": corpus.policy.snapshot,
            "model": self._model_identity[0], "model_revision": self._model_identity[1],
            "corpus_sha256": corpus_fingerprint(self.payloads),
        }
        if _generation is not None:
            if UUID(_generation).hex != _generation:
                raise ValueError("Invalid generation ID")
            self._collection = f"shira_gen_{_generation}"
            self._identity.update(schema=2, generation=_generation)

    @property
    def corpus_identity(self) -> tuple[str, str]:
        return self._identity["snapshot"], self._identity["corpus_sha256"]

    @classmethod
    def for_testing(cls, client, corpus: GitCorpus, budget: TokenBudget):
        """Keep synthetic model and collection identities separate from production."""
        return cls(client, corpus, budget, _test_only=True)

    def require_model(self, embeddings: E5Embeddings) -> None:
        if (type(embeddings) is not E5Embeddings or embeddings.identity != self._model_identity
                or embeddings.budget.limits != self._limits):
            raise ValueError("Expected the approved embedding model, revision and tokenizer limits")

    def _info(self):
        if not self.client.collection_exists(self._collection):
            return None
        info = self.client.get_collection(self._collection)
        config = info.config
        vectors = config.params.vectors
        if (
            config.metadata != self._identity
            or not isinstance(vectors, models.VectorParams)
            or vectors.size != DIMENSIONS or vectors.distance != models.Distance.COSINE
            or config.hnsw_config.m != HNSW_M or config.hnsw_config.ef_construct != HNSW_EF
        ):
            raise IndexErrorState("Existing collection has incompatible ownership, corpus or vector settings")
        return info

    def _existing_ids(self, *, check_vectors: bool = True, vectors=None) -> Inventory:
        inventory = Inventory(set(), set())
        if check_vectors and self._vector_digest is not None and vectors is None:
            vectors = {}
        offset = None
        while True:
            records, offset = self.client.scroll(
                self._collection, offset=offset, limit=128, with_payload=True, with_vectors=check_vectors,
            )
            for record in records:
                if (record.id in inventory.present or record.id not in self.payloads
                        or self.payloads[record.id] != record.payload):
                    raise IndexErrorState("Unexpected point or payload in the Shira collection")
                inventory.present.add(record.id)
                if check_vectors:
                    try:
                        validate_vector(getattr(record, "vector", None))
                    except (ValueError, TypeError, OverflowError):
                        inventory.invalid.add(record.id)
                    else:
                        if vectors is not None:
                            vectors[record.id] = record.vector
            if offset is None:
                if check_vectors and self._vector_digest is not None and self._complete(inventory):
                    encoded = json.dumps(vectors, sort_keys=True, separators=(",", ":"), allow_nan=False)
                    if sha256(encoded.encode()).hexdigest() != self._vector_digest:
                        raise IndexErrorState("Generation vector fingerprint mismatch")
                return inventory

    def _complete(self, inventory: Inventory) -> bool:
        return not inventory.invalid and inventory.present == self.payloads.keys()

    def status(self) -> dict:
        self._verified_at = None
        info = self._info()
        inventory = self._existing_ids() if info else Inventory(set(), set())
        complete = self._complete(inventory)
        if complete:
            self._verified_at = monotonic()
        return {
            "collection": self._collection, "exists": info is not None,
            "expected_points": len(self.payloads), "points": len(inventory.present),
            "invalid_points": sorted(inventory.invalid),
            "missing_points": len(self.payloads) - len(inventory.present),
            "complete": complete, "identity": self._identity.copy(),
            "dimensions": DIMENSIONS, "distance": "Cosine",
            "hnsw": info.config.hnsw_config.model_dump() if info else None,
            "indexed_vectors_count": info.indexed_vectors_count if info else None,
        }

    def verified_vectors(self, *, expected_digest=None) -> dict[str, list[float]]:
        """Return vectors only after verifying ownership and the complete inventory."""
        self._verified_at = None
        if expected_digest is not None:
            if self.generation is None or self._vector_digest not in (None, expected_digest):
                raise IndexErrorState("Invalid generation vector identity")
            self._vector_digest = expected_digest
        vectors = {}
        if self._info() is None or not self._complete(self._existing_ids(vectors=vectors)):
            raise IndexErrorState("Incomplete or invalid collection")
        self._verified_at = monotonic()
        return vectors

    def _create(self) -> None:
        self.client.create_collection(
            self._collection, vectors_config=models.VectorParams(size=DIMENSIONS, distance=models.Distance.COSINE),
            hnsw_config=models.HnswConfigDiff(m=HNSW_M, ef_construct=HNSW_EF),
            metadata=self._identity.copy(),
        )
        if self._info() is None:
            raise IndexErrorState("Qdrant did not create the collection")

    def _insert(self, keys, by_id) -> None:
        points = [
            models.PointStruct(id=key, vector=by_id[key], payload=self.payloads[key])
            for key in keys
        ]
        self.client.upsert(
            self._collection, points=points, wait=True, update_mode=models.UpdateMode.INSERT_ONLY,
        )

    def _populate_generation(self, vectors: dict) -> dict:
        if self.generation is None or self._info() is not None:
            raise IndexErrorState("Expected a fresh generation collection")
        if vectors.keys() != self.payloads.keys():
            raise IndexErrorState("Generation vector IDs do not match the approved corpus")
        for vector in vectors.values():
            validate_vector(vector)
        self._create()
        if self._existing_ids().present:
            raise IndexErrorState("New collection is not empty")
        self._insert(self.payloads, vectors)
        return self.verified_vectors()

    def build(self, embeddings: E5Embeddings, *, repair_invalid: bool = False) -> dict:
        if self.generation is not None:
            raise IndexErrorState("Generation collections are immutable")
        self.require_model(embeddings)
        self._verified_at = None
        if self._info() is None:
            self._create()
        inventory = self._existing_ids()
        if inventory.invalid and not repair_invalid:
            raise IndexErrorState("Invalid stored vectors. Inspect status and explicitly request --repair-invalid.")
        missing = [key for key in self.payloads if key not in inventory.present]
        repairs = sorted(inventory.invalid)
        if missing or repairs:
            keys = missing + repairs
            vectors = embeddings.embed_documents([self.payloads[key]["text"] for key in keys])
            by_id = dict(zip(keys, vectors, strict=True))
            for vector in by_id.values():
                validate_vector(vector)
            # Reject changes during inference before performing any writes.
            if self._info() is None or self._existing_ids() != inventory:
                raise IndexErrorState("Collection changed during inference. Inspect status before retrying.")
            if missing:
                self._insert(missing, by_id)
            for key in repairs:
                # A conditional vector-only update never replaces a payload.
                self.client.update_vectors(
                    self._collection, points=[models.PointVectors(id=key, vector=by_id[key])], wait=True,
                    update_filter=models.Filter(must=[
                        models.FieldCondition(key="chunk_id", match=models.MatchValue(value=key)),
                        models.FieldCondition(
                            key="metadata.content_sha256",
                            match=models.MatchValue(value=self.payloads[key]["metadata"]["content_sha256"]),
                        ),
                    ]),
                )
        result = self.status()
        if not result["complete"]:
            raise IndexErrorState("Index build incomplete. Inspect status before retrying.")
        return {**result, "added": len(missing), "repaired": len(repairs),
                "reused": len(inventory.present) - len(repairs)}

    def _check_search_ready(self) -> None:
        verified_at = self._verified_at
        self._verified_at = None
        if self._info() is None:
            raise IndexErrorState("Missing Shira collection. Run the build command first.")
        fresh = verified_at is not None and monotonic() - verified_at < VECTOR_CHECK_SECONDS
        inventory = self._existing_ids(check_vectors=not fresh)
        if not self._complete(inventory):
            raise IndexErrorState("Incomplete or invalid Shira collection. Inspect status before searching.")
        self._verified_at = verified_at if fresh else monotonic()

    def search(
        self, query: str, *, embeddings: E5Embeddings, top_k: int, filters: dict[str, str],
    ) -> list[Document]:
        self.require_model(embeddings)
        validate_search(top_k, filters)
        vector = embeddings.embed_query(query)
        validate_vector(vector)
        self._check_search_ready()
        conditions = [
            models.FieldCondition(key=f"metadata.{key}", match=models.MatchValue(value=value))
            for key, value in filters.items()
        ]
        result = self.client.query_points(
            self._collection, query=vector, limit=top_k, with_payload=True, with_vectors=True,
            query_filter=models.Filter(must=conditions) if conditions else None,
        )
        documents = []
        for point in result.points:
            payload = self.payloads.get(point.id)
            if not payload or point.payload != payload:
                self._verified_at = None
                raise IndexErrorState("Retrieved point does not match an approved Stage 1 chunk")
            try:
                validate_vector(getattr(point, "vector", None))
            except (ValueError, TypeError, OverflowError) as error:
                self._verified_at = None
                raise IndexErrorState("Retrieved point contains an invalid dense vector") from error
            documents.append(Document(
                id=point.id, page_content=payload["text"],
                metadata={**payload["metadata"], "score": point.score},
            ))
        return documents
