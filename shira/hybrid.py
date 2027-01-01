"""V2 application generations. Run only in the existing local RAG environment."""

from hashlib import sha256
import json
from pathlib import Path
import sys
from uuid import uuid4, UUID

from langchain_core.documents import Document

from agent.contracts import _unique
from rag.bm25 import BM25Index
from rag.budget import TokenBudget
from rag.corpus import approved_payloads, corpus_fingerprint
from rag.embeddings import E5Embeddings, MODEL_DIR
from rag.hybrid import fuse
from rag.index import DenseIndex, local_client
from rag.lexical import tokenize
from .contracts import Digest, Identifier, Record
from .projects import read, sources
from .registry import Registry, database, private_directory
from .retrieval import Approval, POLICY
from .reviewed import permitted

ROOT = Path(__file__).resolve().parents[1]


class Manifest(Record):
    binding: Digest
    service: str
    generation: Identifier
    approval: Approval
    corpus: Digest
    vectors: Digest
    model: tuple[str, str]


def vector_digest(vectors):
    return sha256(json.dumps(vectors, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


class ApplicationIndex(DenseIndex):
    """Use V1's exact inventory, model and payload checks with a distinct ownership domain."""

    def __init__(self, client, record, service, generation, payloads, encoder):
        self.client = client
        self.generation = generation
        self.payloads = payloads
        self._limits = encoder.budget.limits
        self._model_identity = encoder.identity
        self._verified_at = self._vector_digest = None
        self._collection = f"shira_v2_{record.id}_{generation}"
        self._identity = {"owner": "shira-v2", "schema": 1, "snapshot": record.digest(),
                          "service": service, "generation": generation, "model": encoder.identity[0],
                          "model_revision": encoder.identity[1], "corpus_sha256": corpus_fingerprint(payloads)}


def payloads(record, service, approval, budget):
    target = record.application.service(service)
    root = Path(record.application.root)
    allowed = set(sources(root, target))
    documents = []
    seen = set()
    for item in approval.files:
        path = item.path
        if path not in allowed or path in seen:
            raise ValueError("Unapproved project source")
        seen.add(path)
        data = read(root, permitted(root, target.directory, path))
        if sha256(data).hexdigest() != item.sha256:
            raise ValueError("Source changed")
        text = data.decode("utf-8")
        if not POLICY.permits_text(text) or "\0" in text:
            raise ValueError("Disallowed content")
        offset = 0
        while offset < len(text):
            end = min(len(text), offset + 800)
            while end > offset and not budget.fits(text[offset:end]):
                end = offset + (end - offset) // 2
            if end == offset:
                raise ValueError("Unencodable passage")
            chunk = text[offset:end]
            if tokenize(chunk):
                digest = sha256(chunk.encode()).hexdigest()
                identity = f"{record.digest()}:{service}:{path}:{offset}:{digest}"
                chunk_id = str(UUID(bytes=sha256(identity.encode()).digest()[:16]))
                documents.append(Document(id=chunk_id, page_content=chunk, metadata={
                    "path": path, "service": service, "offset": offset, "content_sha256": digest}))
                if len(documents) > 512:
                    raise ValueError("Too many chunks")
            offset = end
    if not documents:
        raise ValueError("No searchable sources")
    return approved_payloads(documents)


class Hybrid:
    def __init__(self, registry, client, encoder):
        self.registry = registry
        self.client = client
        self.encoder = encoder

    def _store(self, record, *, create=False):
        directory = self.registry.directory / "hybrid" / record.id
        if not create and not directory.is_dir():
            raise ValueError("Missing generation")
        private_directory(directory)
        return directory / f"{record.revision}.sqlite3"

    def _load(self, record, service, pin):
        with database(self._store(record)) as db:
            row = db.execute("SELECT manifest,payloads FROM generations WHERE service=?", (service,)).fetchone()
        if not row:
            raise ValueError("Missing generation")
        manifest = Manifest.model_validate_json(row[0])
        if (manifest.digest() != pin or manifest.binding != record.digest() or manifest.service != service
                or manifest.model != self.encoder.identity):
            raise ValueError("Invalid generation pin")
        docs = json.loads(row[1], object_pairs_hook=_unique)
        if corpus_fingerprint(docs) != manifest.corpus:
            raise ValueError("Corrupt payloads")
        index = ApplicationIndex(self.client, record, service, manifest.generation, docs, self.encoder)
        vectors = index.verified_vectors(expected_digest=manifest.vectors)
        return manifest, index, vectors

    def update(self, app_id, service, approval, previous=None):
        record = self.registry.get(app_id)
        docs = payloads(record, service, approval, self.encoder.budget)
        prior = {}
        if previous:
            _, _, prior = self._load(record, service, previous)
        elif self._store(record, create=True).exists():
            with database(self._store(record)) as db:
                if db.execute("SELECT 1 FROM generations WHERE service=?", (service,)).fetchone():
                    raise ValueError("Previous manifest pin required")
        generation = uuid4().hex
        index = ApplicationIndex(self.client, record, service, generation, docs, self.encoder)
        vectors = {key: prior[key] for key in docs if key in prior}
        missing = [key for key in docs if key not in vectors]
        vectors.update(zip(missing, self.encoder.embed_documents([docs[k]["text"] for k in missing]), strict=True))
        # Read back normalized server vectors before binding the immutable generation.
        stored = index._populate_generation(vectors)
        manifest = Manifest(binding=record.digest(), service=service, generation=generation,
                            approval=approval, corpus=corpus_fingerprint(docs), vectors=vector_digest(stored),
                            model=self.encoder.identity)
        index.verified_vectors(expected_digest=manifest.vectors)
        if self.registry.get(app_id) != record:
            raise ValueError("Stale registration")
        with database(self._store(record, create=True), write=True) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS generations(
                service TEXT PRIMARY KEY, manifest TEXT NOT NULL, payloads TEXT NOT NULL)""")
            old = db.execute("SELECT manifest FROM generations WHERE service=?", (service,)).fetchone()
            if (Manifest.model_validate_json(old[0]).digest() if old else None) != previous:
                raise ValueError("Generation changed")
            db.execute("INSERT OR REPLACE INTO generations VALUES (?,?,?)",
                       (service, manifest.model_dump_json(), json.dumps(docs)))
        return {"generation": generation, "pin": manifest.digest(), "embedded": len(missing),
                "reused": len(docs) - len(missing)}

    def search(self, app_id, service, pin, query):
        if not isinstance(query, str) or not 1 <= len(query) <= 200:
            raise ValueError("Invalid query")
        record = self.registry.get(app_id)
        manifest, index, _ = self._load(record, service, pin)
        if payloads(record, service, manifest.approval, self.encoder.budget) != index.payloads:
            raise ValueError("Stale sources")
        sparse = BM25Index._from_dense(index)
        dense = index.search(query, embeddings=self.encoder, top_k=20, filters={})
        lexical = sparse.search(query, top_k=20)
        ranked = fuse(dense, lexical)
        index.verified_vectors(expected_digest=manifest.vectors)
        if self.registry.get(app_id) != record:
            raise ValueError("Stale registration")
        result = []
        for doc in ranked:
            # Conservative abstention: lexical overlap and a minimum cosine score.
            if doc.metadata["bm25_rank"] is None or (doc.metadata["dense_score"] or 0) < 0.75:
                continue
            result.append({"citation": "ctx_" + sha256(f"{pin}:{doc.id}".encode()).hexdigest(),
                           "excerpt": doc.page_content})
            if len(result) == 2:
                break
        with database(self._store(record)) as db:
            row = db.execute("SELECT manifest FROM generations WHERE service=?", (service,)).fetchone()
        if not row or Manifest.model_validate_json(row[0]).digest() != pin:
            raise ValueError("Generation changed during search")
        return result


def main():
    """One private pipe per trusted caller. Only the operator CLI can write an index."""
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("state")
    parser.add_argument("app")
    parser.add_argument("service")
    parser.add_argument("--index", action="store_true")
    parser.add_argument("--pin")
    args = parser.parse_args()
    registry = Registry(args.state)
    registry.get(args.app).application.service(args.service)
    directory = ROOT / MODEL_DIR
    tokenizer = directory / "tokenizer.json"
    encoder = E5Embeddings(TokenBudget.from_files(tokenizer, tokenizer), directory)
    hybrid = Hybrid(registry, local_client(), encoder)
    if args.index:
        raw = sys.stdin.buffer.read(131073)
        if len(raw) > 131072:
            raise ValueError("Oversized approval")
        json.loads(raw, object_pairs_hook=_unique)
        print(json.dumps(hybrid.update(args.app, args.service, Approval.model_validate_json(raw), args.pin)))
        return
    while line := sys.stdin.buffer.readline(1024):
        if not line.endswith(b"\n"):
            raise ValueError("Invalid request")
        query = json.loads(line)
        print(json.dumps(hybrid.search(args.app, args.service, args.pin, query)), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        sys.exit("Hybrid operation rejected or unavailable")
