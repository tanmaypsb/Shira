"""An in-process BM25Okapi index over one approved Stage 1 snapshot."""

from math import isfinite
from sys import float_info

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from .budget import TokenBudget
from .corpus import approved_documents, approved_payloads, corpus_fingerprint, validate_search
from .lexical import tokenize
from .sources import GitCorpus

# BM25Okapi multiplies term frequency by k1 + 1. Keep both addends
# distinguishable in binary64, with ample headroom for the multiplication.
MIN_K1 = float_info.epsilon
MAX_K1 = (1 << float_info.mant_dig) - 1


def _document_tokens(payload: dict) -> list[str]:
    tokens = tokenize(payload["text"])
    # Include citation terms such as filenames even when absent from the body.
    present = set(tokens)
    for field in ("path", "service", "symbol", "heading"):
        for term in tokenize(payload["metadata"].get(field) or ""):
            if term not in present:
                tokens.append(term)
                present.add(term)
    return tokens


class BM25Index:
    def __init__(self, corpus: GitCorpus, budget: TokenBudget, *, k1: float = 1.5, b: float = 0.75):
        self.generation = None
        payloads = approved_payloads(approved_documents(corpus, budget))
        self._initialize(corpus.policy.snapshot, payloads, k1, b)

    @classmethod
    def _from_dense(cls, dense, *, k1=1.5, b=0.75):
        index = cls.__new__(cls)
        index.generation = dense.generation
        index._initialize(dense.corpus_identity[0], dense.payloads, k1, b)
        return index

    def _initialize(self, snapshot, payloads, k1, b):
        if type(k1) not in (int, float) or not MIN_K1 <= k1 <= MAX_K1:
            raise ValueError(f"BM25 k1 must be between {MIN_K1} and {MAX_K1} inclusive")
        if type(b) not in (int, float) or not 0 <= b <= 1:
            raise ValueError("BM25 b must be between 0 and 1")
        self.corpus_identity = (snapshot, corpus_fingerprint(payloads))
        self._documents = tuple(payloads[key] for key in sorted(payloads))
        terms = [_document_tokens(doc) for doc in self._documents]
        if not all(terms):
            raise ValueError("BM25 requires searchable tokens in every chunk")
        self._model = BM25Okapi(terms, k1=k1, b=b)

    def __len__(self) -> int:
        return len(self._documents)

    def search(
        self, query: str, *, top_k: int = 20, filters: dict[str, str] | None = None,
    ) -> list[Document]:
        filters = {} if filters is None else filters
        validate_search(top_k, filters)
        if not isinstance(query, str):
            raise ValueError("Expected a text query")
        terms = set(tokenize(query))
        if not terms:
            return []
        # Eligibility is lexical overlap, independent of the sign of the IDF.
        matches = [
            position for position, doc in enumerate(self._documents)
            if all(doc["metadata"].get(key) == value for key, value in filters.items())
            and not terms.isdisjoint(self._model.doc_freqs[position])
        ]
        if not matches:
            return []
        # Keep corpus-wide IDF and average length. Positions follow UUID order.
        scores = self._model.get_scores(sorted(terms))
        if not all(isfinite(score) for score in scores):
            raise ValueError("BM25 produced a non-finite score")
        matches.sort(key=lambda position: (-scores[position], position))
        results = []
        for position in matches[:top_k]:
            doc = self._documents[position]
            results.append(Document(
                id=doc["chunk_id"], page_content=doc["text"],
                metadata={**doc["metadata"], "score": float(scores[position])},
            ))
        return results
