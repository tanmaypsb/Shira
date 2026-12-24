"""Shared approved chunk identity and search constraints for local indexes."""

from hashlib import sha256
import json
from uuid import UUID

from langchain_core.documents import Document

from .budget import TokenBudget
from .chunking import chunk_source
from .sources import GitCorpus

FILTER_FIELDS = frozenset({"source_type", "service", "path", "revision", "symbol", "heading", "incident_id"})


class IndexErrorState(RuntimeError):
    """The index or its approved corpus is incomplete or incompatible."""


def approved_documents(corpus: GitCorpus, budget: TokenBudget) -> list[Document]:
    documents = [doc for source in corpus.sources() for doc in chunk_source(source, budget)]
    if corpus.exclusions or not documents:
        raise IndexErrorState("Incomplete approved corpus. Check Stage 1 ingestion and exclusions.")
    return documents


def approved_payloads(documents: list[Document]) -> dict[str, dict]:
    payloads = {}
    for doc in documents:
        if not doc.id or str(UUID(doc.id)) != doc.id:
            raise ValueError("Expected a canonical Stage 1 UUID")
        if doc.id in payloads:
            raise ValueError("Duplicate Stage 1 chunk IDs")
        if doc.metadata.get("content_sha256") != sha256(doc.page_content.encode()).hexdigest():
            raise ValueError("Stage 1 chunk content fingerprint mismatch")
        payloads[doc.id] = {"chunk_id": doc.id, "text": doc.page_content, "metadata": doc.metadata}
    return payloads


def corpus_fingerprint(payloads: dict[str, dict]) -> str:
    canonical = json.dumps(payloads, sort_keys=True, separators=(",", ":"))
    return sha256(canonical.encode()).hexdigest()


def validate_search(top_k: int, filters: dict[str, str]) -> None:
    if type(top_k) is not int or top_k < 1:
        raise ValueError("Top-K must be a positive integer")
    if not isinstance(filters, dict) or any(
        key not in FILTER_FIELDS or not isinstance(value, str) or not value.strip()
        for key, value in filters.items()
    ):
        raise ValueError("Invalid metadata filter")
