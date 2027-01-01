"""Local owner-only, append-only storage. No automatic repair or claim removal."""

from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import stat
from uuid import uuid4

from agent.baseline.contracts import BoundaryError
from agent.contracts import _unique
from .evidence import Lab, canonical, digest, require

LIMIT = 65536


def _private(path, *, directory=False):
    info = path.lstat()
    kind = stat.S_ISDIR if directory else stat.S_ISREG
    require(kind(info.st_mode) and info.st_uid == os.getuid()
            and stat.S_IMODE(info.st_mode) == (0o700 if directory else 0o600)
            and (directory or info.st_nlink == 1) and path.resolve() == path)


def _read(path):
    _private(path)
    with path.open("rb") as data:
        raw = data.read(LIMIT + 1)
    require(len(raw) <= LIMIT)
    return raw


def _sync(directory):
    fd = os.open(directory, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write(path, record):
    """Publish only complete records. A stranded staging file blocks the session."""
    _publish(path, canonical(record))


def _publish(path, data):
    require(len(data) <= LIMIT)
    pending = path.with_name(f".pending-{path.name}-{uuid4().hex}")
    fd = os.open(pending, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    os.link(pending, path, follow_symlinks=False)
    pending.unlink()
    _sync(path.parent)


def _record(path, cls):
    raw = _read(path)
    try:
        json.loads(raw, object_pairs_hook=_unique)
        value = cls.model_validate_json(raw, strict=True)
        require(canonical(value) == raw)
        return value
    except (ValueError, TypeError, RecursionError, OverflowError):
        raise BoundaryError("Invalid C4 private record") from None


class Ledger:
    """One trusted local filesystem. The owner provisions and pins the session separately."""

    def __init__(self, root: Path, pins: Path, session: str):
        self.root, self.pins = root, pins
        for path in (root, pins):
            _private(path, directory=True)
        require(not root.is_relative_to(pins) and not pins.is_relative_to(root))
        require(len(session) == 32 and all(c in "0123456789abcdef" for c in session))
        self.path = root / session
        _private(self.path, directory=True)
        self.lab = _record(self.path / "lab.json", Lab)
        require(self.lab.session == session)
        self.pin("lab", digest(self.lab))

    @classmethod
    def local(cls, session):
        return cls(*roots(), session)

    def pin(self, name, expected):
        require(name in ("lab", "report", "approval"))
        require(not any(self.pins.glob(f".pending-{self.lab.session}-*")))
        actual = _read(self.pins / f"{self.lab.session}-{name}.sha256")
        require(actual == (expected + "\n").encode())

    @contextmanager
    def lock(self):
        _private(self.root, directory=True)
        fd = os.open(self.root, os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            require(not any(self.root.glob(".pending-*")))
            _private(self.path, directory=True)
            _private(self.pins, directory=True)
            require(_record(self.path / "lab.json", Lab) == self.lab)
            self.pin("lab", digest(self.lab))
            yield
        finally:
            os.close(fd)

    def read(self, name, cls):
        return _record(self.path / name, cls)

    def write(self, name, record):
        _write(self.path / name, record)

    @property
    def claim(self):
        return self.root / ("claim-" + self.lab.orders.container + ".json")

    def reserve(self, entry):
        _write(self.claim, entry)


def roots():
    state = Path.home() / ".local/state"
    return state / "shira-c4", state / "shira-c4-owner-pins"
