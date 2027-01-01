"""Local SQLite registry. A fresh lookup precedes every read, including MCP calls."""

from contextlib import closing, contextmanager
from functools import lru_cache
import os
from pathlib import Path
import sqlite3
import stat
from uuid import uuid4

from .contracts import Application, Registration
from .projects import project_root


def private_directory(path):
    if path.resolve() != path:
        raise ValueError("Expected canonical state directory")
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = path.lstat()
    if (path.resolve() != path or not stat.S_ISDIR(info.st_mode)
            or info.st_uid != os.getuid() or info.st_mode & 0o077):
        raise ValueError("Expected private owner directory")


@contextmanager
def database(path, *, write=False):
    if write and not path.exists():
        try:
            os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_WRONLY, 0o600))
        except FileExistsError:
            pass
    info = path.lstat()
    if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_uid != os.getuid()
            or info.st_mode & 0o077):
        raise ValueError("Unsafe database")
    mode = "rw" if write else "ro"
    with closing(sqlite3.connect(path.as_uri() + "?mode=" + mode, uri=True, timeout=2)) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        with db:
            if write:
                db.execute("BEGIN IMMEDIATE")
            else:
                db.execute("PRAGMA query_only=ON")
            yield db


@lru_cache(maxsize=32)
def _decode(record):
    if len(record) > 131072:
        raise ValueError("Oversized registration")
    return Registration.model_validate_json(record)


class Registry:
    def __init__(self, directory=None, *, create=False):
        self.directory = Path(directory or Path.home() / ".local/state/shira-v2")
        if not self.directory.is_absolute() or self.directory.resolve() != self.directory:
            raise ValueError("Absolute state directory required")
        self.path = self.directory / "applications.sqlite3"
        if not create:
            if not self.directory.is_dir() or not self.path.is_file():
                raise ValueError("Registry not initialized")
            private_directory(self.directory)
            return
        private_directory(self.directory)
        with database(self.path, write=True) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS applications (
                id TEXT PRIMARY KEY, name TEXT UNIQUE NOT NULL, root TEXT UNIQUE NOT NULL,
                record TEXT NOT NULL)""")

    def get(self, app_id):
        if self.directory.resolve() != self.directory:
            raise ValueError("State directory changed")
        with database(self.path) as db:
            row = db.execute("SELECT record FROM applications WHERE id=?", (app_id,)).fetchone()
        if row is None:
            raise ValueError("Unknown application")
        record = _decode(row[0])
        info = project_root(record.application.root)
        if record.id != app_id or (info.st_dev, info.st_ino) != (record.device, record.inode):
            raise ValueError("Application identity changed")
        return record

    def list(self):
        with database(self.path) as db:
            return db.execute("SELECT id,name FROM applications ORDER BY name LIMIT 256").fetchall()

    def save(self, app: Application, *, previous=None):
        info = project_root(app.root)
        root = Path(app.root)
        if root.is_relative_to(self.directory) or self.directory.is_relative_to(root):
            raise ValueError("Project and private state must be separate")
        record = Registration(id=previous.id if previous else uuid4().hex,
                              revision=previous.revision + 1 if previous else 1,
                              application=app, device=info.st_dev, inode=info.st_ino)
        raw = record.model_dump_json()
        if len(raw) > 131072:
            raise ValueError("Oversized registration")
        with database(self.path, write=True) as db:
            for (other,) in db.execute("SELECT root FROM applications WHERE id<>?", (record.id,)):
                if root.is_relative_to(other) or Path(other).is_relative_to(root):
                    raise ValueError("Overlapping application roots")
            if previous:
                if (previous.application.root != app.root
                        or (info.st_dev, info.st_ino) != (previous.device, previous.inode)):
                    raise ValueError("Register a new application for a new project")
                cursor = db.execute("UPDATE applications SET name=?,record=? WHERE id=? AND record=?",
                                    (app.name, raw, record.id, previous.model_dump_json()))
                if cursor.rowcount != 1:
                    raise ValueError("Stale registration")
            else:
                db.execute("INSERT INTO applications VALUES (?,?,?,?)",
                           (record.id, app.name, app.root, raw))
        return record
