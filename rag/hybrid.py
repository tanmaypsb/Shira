"""Rank fusion and optional cross-encoder reranking over one approved corpus."""

from fractions import Fraction
from math import isfinite
from typing import NamedTuple

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langsmith import tracing_context
from pydantic import ConfigDict, Field

from .bm25 import BM25Index
from .corpus import IndexErrorState, validate_search
from .embeddings import E5Embeddings
from .index import DenseIndex
from .reranker import MiniLMReranker
from .retriever import BM25Retriever, DenseRetriever, LocalRetriever


def _score(value: object) -> float:
    if type(value) not in (float, int):
        raise ValueError("Expected a finite retrieval score")
    try:
        score = float(value)
    except OverflowError as error:
        raise ValueError("Expected a finite retrieval score") from error
    if not isfinite(score):
        raise ValueError("Expected a finite retrieval score")
    return score


def fuse(dense: list[Document], sparse: list[Document], *, k: int = 60) -> list[Document]:
    """Merge one-based ranks, retaining component scores only for diagnostics."""
    if type(k) is not int or not 1 <= k <= 2**53 - 1:
        raise ValueError("RRF k must be a positive integer below 2^53")
    originals: dict[str, tuple[str, dict]] = {}
    components: dict[str, dict] = {}
    exact_scores: dict[str, Fraction] = {}
    for branch, documents in (("dense", dense), ("bm25", sparse)):
        seen = set()
        for rank, doc in enumerate(documents, start=1):
            if not doc.id or doc.id in seen:
                raise ValueError("Missing or duplicate chunk ID in a retrieval branch")
            seen.add(doc.id)
            metadata = doc.metadata.copy()
            score = _score(metadata.pop("score", None))
            original = (doc.page_content, metadata)
            if originals.setdefault(doc.id, original) != original:
                raise IndexErrorState("Conflicting text or citation metadata for the same chunk ID")
            values = components.setdefault(doc.id, {
                "dense_rank": None, "dense_score": None, "bm25_rank": None, "bm25_score": None,
                "rrf_score": 0.0,
            })
            values[f"{branch}_rank"] = rank
            values[f"{branch}_score"] = score
            # Preserve the original JSON score while ordering by the exact sum.
            values["rrf_score"] += 1 / (k + rank)
            exact_scores[doc.id] = exact_scores.get(doc.id, Fraction(0)) + Fraction(1, k + rank)
    ordered = sorted(components, key=lambda key: (-exact_scores[key], key))
    ranked = []
    for rank, key in enumerate(ordered, start=1):
        text, metadata = originals[key]
        values = components[key]
        ranked.append(Document(
            id=key, page_content=text,
            metadata={**metadata, **values, "rrf_rank": rank, "score": values["rrf_score"]},
        ))
    return ranked


class HybridResults(NamedTuple):
    """Diagnostics from a single completed search, never an input to selection."""

    query: str
    corpus_identity: tuple[str, str]
    dense: list[Document]
    sparse: list[Document]
    fused: list[Document]
    results: list[Document]


class HybridRetriever(LocalRetriever):
    model_config = ConfigDict(frozen=True)
    dense_index: DenseIndex
    sparse_index: BM25Index
    embeddings: E5Embeddings
    reranker: MiniLMReranker | None = None
    candidate_k: int = Field(default=20, gt=0, strict=True)
    rrf_k: int = Field(default=60, gt=0, lt=2**53, strict=True)
    rerank_k: int = Field(default=30, gt=0, strict=True)
    top_k: int = Field(default=5, gt=0, strict=True)

    def model_post_init(self, context) -> None:
        super().model_post_init(context)
        self._validate()

    def _validate(self) -> tuple[str, str]:
        # model_copy(update=...) bypasses Pydantic field validation.
        validate_search(self.candidate_k, self.filters)
        validate_search(self.top_k, self.filters)
        if type(self.rrf_k) is not int or not 1 <= self.rrf_k < 2**53:
            raise ValueError("RRF k must be a positive integer below 2^53")
        if type(self.rerank_k) is not int or self.rerank_k < 1:
            raise ValueError("Reranking limit must be a positive integer")
        if self.top_k > 2 * self.candidate_k:
            raise ValueError("Final Top-K exceeds the maximum candidate union")
        identity = self.dense_index.corpus_identity
        if (identity != self.sparse_index.corpus_identity
                or getattr(self.dense_index, "generation", None) != getattr(self.sparse_index, "generation", None)):
            raise IndexErrorState("Dense and BM25 corpus identities differ")
        self.dense_index.require_model(self.embeddings)
        if self.reranker is not None:
            if not isinstance(self.reranker, MiniLMReranker):
                raise ValueError("Expected a MiniLM reranker")
            self.reranker.validate()
            if self.rerank_k < self.top_k:
                raise ValueError("Reranking candidate limit must cover the final Top-K")
            if self.reranker.budget.limits != self.embeddings.budget.limits:
                raise ValueError("Reranker token limits must match the approved corpus")
        return identity

    def compare(self, query: str) -> HybridResults:
        """Retrieve and select together, with no public input for a candidate pool."""
        with tracing_context(enabled=False, parent=False):
            identity = self._validate()
            generation = getattr(self.dense_index, "generation", None)
            options = {"top_k": self.candidate_k, "filters": self.filters.copy()}
            dense = DenseRetriever(index=self.dense_index, embeddings=self.embeddings, **options).invoke(query)
            sparse = BM25Retriever(index=self.sparse_index, **options).invoke(query)
            if self._validate() != identity or getattr(self.dense_index, "generation", None) != generation:
                raise IndexErrorState("Corpus identity changed during retrieval")
            fused = fuse(dense, sparse, k=self.rrf_k)
            results = self._select(query, fused)
            if self._validate() != identity or getattr(self.dense_index, "generation", None) != generation:
                raise IndexErrorState("Corpus identity changed during selection")
            return HybridResults(query, identity, dense, sparse, fused, results)

    def _select(self, query: str, fused: list[Document]) -> list[Document]:
        if self.reranker is None or not fused:
            return fused[:self.top_k]
        pool = fused[:self.rerank_k]
        scores = self.reranker.score(query, [doc.page_content for doc in pool])
        if len(scores) != len(pool):
            raise ValueError("Expected one reranking score per candidate")
        ranked = []
        for doc, raw in zip(pool, scores, strict=True):
            score = _score(raw)
            ranked.append(Document(
                id=doc.id, page_content=doc.page_content,
                metadata={**doc.metadata, "rerank_score": score, "score": score},
            ))
        ranked.sort(key=lambda doc: (-doc.metadata["score"], doc.id))
        return ranked[:self.top_k]

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun,
    ) -> list[Document]:
        return self.compare(query).results
