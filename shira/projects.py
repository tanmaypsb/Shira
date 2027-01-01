"""Bounded discovery and project-relative file access. Never import project code."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import stat
import tomllib

from agent.contracts import _unique
from .contracts import relative

SKIP = {"node_modules", "dist", "build", "venv", "__pycache__", "vendor", "coverage"}
FLAGS = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC


@contextmanager
def opened(root, path=".", *, directory=True):
    """Walk from a directory descriptor so intermediate links cannot escape the scope."""
    relative(path)
    fd = os.open(root, FLAGS | os.O_DIRECTORY)
    try:
        parts = Path(path).parts
        for index, part in enumerate(parts):
            flags = FLAGS | (os.O_DIRECTORY if directory or index != len(parts) - 1 else 0)
            child = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        info = os.fstat(fd)
        if not directory and (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1):
            raise ValueError("Expected regular file")
        yield fd
    finally:
        os.close(fd)


def read(root, path, limit=65536, *, tail=False):
    with opened(root, path, directory=False) as fd:
        size = os.fstat(fd).st_size
        if size > limit:
            if not tail:
                raise ValueError("File too large")
            os.lseek(fd, size - limit, os.SEEK_SET)
        data = os.read(fd, limit + 1)
        if len(data) > limit:
            raise ValueError("File too large")
        if tail and size > limit:
            data = data.partition(b"\n")[2]
        return data


def project_root(root):
    path = Path(root)
    if not path.is_absolute() or path.resolve(strict=True) != path or path == Path("/"):
        raise ValueError("Expected canonical project directory")
    with opened(path) as fd:
        return os.fstat(fd)


def walk(root, directory="."):
    """Yield visible entries within a fixed depth and entry budget."""
    pending = [(directory, 0)]
    remaining = 2000
    while pending:
        folder, depth = pending.pop()
        with opened(root, folder) as fd, os.scandir(fd) as entries:
            for entry in entries:
                remaining -= 1
                if remaining < 0:
                    raise ValueError("Discovery limit exceeded")
                if entry.name.startswith(".") or entry.name in SKIP:
                    continue
                path = str(Path(folder) / entry.name)
                if entry.is_dir(follow_symlinks=False) and depth < 4:
                    pending.append((path, depth + 1))
                elif entry.is_file(follow_symlinks=False):
                    yield path


def discover(root):
    project_root(root)
    projects = {}
    for path in walk(root):
        file = Path(path)
        if file.name == "package.json":
            if not isinstance(json.loads(read(root, path), object_pairs_hook=_unique), dict):
                raise ValueError("Invalid package manifest")
            language = "node"
        elif file.name in ("pyproject.toml", "requirements.txt", "setup.py", "setup.cfg"):
            if file.name == "pyproject.toml":
                tomllib.loads(read(root, path).decode())
            language = "python"
        else:
            continue
        projects.setdefault(str(file.parent), set()).add(language)
    return [{"directory": folder, "languages": sorted(languages)}
            for folder, languages in sorted(projects.items())]


def sources(root, service):
    suffixes = (".py", ".pyi") if service.language == "python" else (
        ".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs")
    return sorted(str(Path(path).relative_to(service.directory))
                  for path in walk(root, service.directory) if path.endswith(suffixes))
