"""Read-only C2 adapter. One bounded exchange, no general search or index management API."""

from dataclasses import asdict
import json
from pathlib import Path
import sys

import httpx
from qdrant_client.http.exceptions import ResponseHandlingException

from agent.baseline.authorization import ReviewedRag
from agent.baseline.disclosure import _BLOCKED
from agent.operational_context import Hit, LISTING, Lookup
from rag.budget import TokenBudget
from rag.embeddings import E5Embeddings, MODEL_DIR, MODEL_FILES
from rag.generations import GenerationStore
from rag.hybrid import HybridRetriever
from rag.index import local_client
from rag.sources import GitCorpus

_RANKS = {"dense_rank", "dense_score", "bm25_rank", "bm25_score", "rrf_score", "rrf_rank", "score"}


def _select(lookup, payloads, documents, policy):
    """Reject the entire result if any hit disagrees with the reconstructed snapshot."""
    count = len(documents)
    if count > 5 or len({doc.id for doc in documents}) != count:
        return Hit(pin=lookup.pin, retrieved=0, status="invalid_metadata")
    found = False
    for doc in documents:
        meta = doc.metadata
        if meta.get("revision") != policy.snapshot:
            return Hit(pin=lookup.pin, retrieved=count, status="stale_revision")
        if (doc.id not in payloads or meta.get("service") != "orders" or meta.get("source_type") != "code"
                or meta.get("path") != "apps/orders/app/main.py"):
            return Hit(pin=lookup.pin, retrieved=count, status="unapproved_source")
        approved = payloads[doc.id]
        if (not policy.permits_text(doc.page_content) or _BLOCKED.search(doc.page_content)):
            return Hit(pin=lookup.pin, retrieved=count, status="unsafe_content")
        source = {key: value for key, value in meta.items() if key not in _RANKS}
        if (approved["text"] != doc.page_content or
                json.dumps(source, sort_keys=True, allow_nan=False) != json.dumps(approved["metadata"], sort_keys=True)):
            return Hit(pin=lookup.pin, retrieved=count, status="invalid_metadata")
        found |= doc.id == LISTING.chunk_id
    if found:
        return Hit(pin=lookup.pin, retrieved=count, status="accepted", summary=LISTING)
    return Hit(pin=lookup.pin, retrieved=count, status="no_summary" if count else "empty")


def search(store, lookup, embeddings=None):
    # Use a single pointer snapshot, including its independently supplied manifest digest.
    pointer = store._pointer()
    pin = lookup.pin
    if pointer["active"] != pin.generation or pointer["published"].get(pin.generation) != pin.manifest:
        return Hit(pin=pin, retrieved=0, status="invalid_generation")
    manifest = store._manifest(pointer, pin.generation)
    policy = store.corpus.policy
    approval = asdict(policy)
    approval.pop("held_out_terms")
    if manifest["approval"]["snapshot"] != policy.snapshot:
        return Hit(pin=pin, retrieved=0, status="stale_revision")
    if manifest["approval"] != json.loads(json.dumps(approval)):
        return Hit(pin=pin, retrieved=0, status="unapproved_source")
    if manifest["limits"] != asdict(store.budget.limits):
        return Hit(pin=pin, retrieved=0, status="invalid_generation")
    pinned = store._pin(pointer)
    payloads = pinned.dense.payloads
    if not ReviewedRag(payloads, (LISTING,)).permits("orders", LISTING):
        return Hit(pin=pin, retrieved=0, status="unapproved_source")
    if embeddings is None:
        directory = store.corpus.root / MODEL_DIR
        if not all((directory / name).is_file() for name in MODEL_FILES):
            return Hit(pin=pin, retrieved=0, status="model_unavailable")
        embeddings = E5Embeddings(store.budget, directory, device="cpu")
    retriever = HybridRetriever(dense_index=pinned.dense, sparse_index=pinned.sparse,
                                embeddings=embeddings, filters={"service": "orders", "source_type": "code"},
                                candidate_k=20, rrf_k=60, top_k=5)
    documents = retriever.invoke(lookup.query())
    # A pin verifies the inventory before search. Do not disclose even the
    # first hit if the backend changed stored vectors during the query.
    store._verified(pinned)
    return _select(lookup, payloads, documents, policy)


def retrieve(lookup):
    root = Path(__file__).resolve().parents[1]
    client = local_client()
    try:
        budget = TokenBudget.from_files(root / "rag/.tokenizers/e5.json", root / "rag/.tokenizers/minilm.json")
        store = GenerationStore(client, GitCorpus(root), budget)
        return search(store, lookup)
    except ResponseHandlingException as error:
        if isinstance(error.source, (httpx.ConnectError, httpx.TimeoutException)):
            return Hit(pin=lookup.pin, retrieved=0, status="unavailable")
        raise
    finally:
        client.close()


def main():
    lookup = Lookup.model_validate_json(sys.stdin.buffer.read(1025))
    try:
        result = retrieve(lookup)
    except Exception:
        # Never send raw backend errors, paths or data to the host.
        result = Hit(pin=lookup.pin, retrieved=0, status="invalid_generation")
    sys.stdout.write(result.model_dump_json())


if __name__ == "__main__":
    main()
