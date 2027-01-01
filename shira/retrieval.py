"""Operator-only lexical storage for approved project sources, separate from V1."""

from hashlib import sha256
from pathlib import Path
import re

from pydantic import Field

from rag.lexical import tokenize
from rag.policy import CorpusPolicy
from .contracts import Digest, Record, relative
from .projects import read, sources
from .registry import database, private_directory

POLICY = CorpusPolicy(history=(), sources=())


class ApprovedFile(Record):
    path: str
    sha256: Digest


class Approval(Record):
    files: tuple[ApprovedFile, ...] = Field(min_length=1, max_length=16)


def _storage(registry, record, *, create=False):
    directory = registry.directory / "rag" / record.id
    if not create and not directory.is_dir():
        raise ValueError("Index not initialized")
    private_directory(directory)
    return directory / f"{record.revision}.sqlite3"


def index(registry, app_id, service, approval: Approval):
    from .reviewed import permitted
    record = registry.get(app_id)
    target = record.application.service(service)
    root = Path(record.application.root)
    allowed = set(sources(root, target))
    rows = []
    seen = set()
    for file in Approval.model_validate(approval).files:
        path = relative(file.path)
        if path not in allowed or path in seen:
            raise ValueError("Source outside approval scope")
        seen.add(path)
        data = read(root, permitted(root, target.directory, path))
        if sha256(data).hexdigest() != file.sha256:
            raise ValueError("Source changed")
        text = data.decode()
        if not POLICY.permits_text(text) or "\0" in text:
            raise ValueError("Source rejected")
        for offset in range(0, len(text), 1200):
            chunk = text[offset:offset + 1200]
            terms = " ".join(tokenize(chunk))
            citation = sha256(f"{record.digest()}:{service}:{path}:{file.sha256}:{offset}".encode()).hexdigest()
            rows.append((record.digest(), service, "ctx_" + citation, terms, chunk))
    if not rows or registry.get(app_id) != record:
        raise ValueError("Invalid index scope")
    with database(_storage(registry, record, create=True), write=True) as db:
        db.execute("""CREATE VIRTUAL TABLE IF NOT EXISTS chunks USING fts5(
            binding UNINDEXED, service UNINDEXED, citation UNINDEXED, terms, excerpt UNINDEXED)""")
        db.execute("DELETE FROM chunks WHERE binding=? AND service=?", (record.digest(), service))
        db.executemany("INSERT INTO chunks VALUES (?,?,?,?,?)", rows)
    return len(rows)


def search(registry, app_id, service, query):
    record = registry.get(app_id)
    record.application.service(service)
    if not 1 <= len(query) <= 200:
        raise ValueError("Invalid query")
    words = re.findall(r"[a-zA-Z0-9_]+", " ".join(tokenize(query)))[:12]
    if not words:
        raise ValueError("Missing terms")
    expression = " OR ".join(f'"{word}"' for word in words)
    with database(_storage(registry, record)) as db:
        rows = db.execute("""SELECT citation, excerpt FROM chunks
            WHERE chunks MATCH ? AND binding=? AND service=? ORDER BY rank,citation LIMIT 5""",
                          (expression, record.digest(), service)).fetchall()
    if registry.get(app_id) != record:
        raise ValueError("Registration changed")
    return [{"citation": citation, "excerpt": excerpt} for citation, excerpt in rows]
