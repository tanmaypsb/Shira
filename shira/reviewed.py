"""Read only explicitly approved lines and immutable Git blobs."""

import asyncio
from difflib import unified_diff
from hashlib import sha256
from pathlib import Path
import re

from .contracts import Excerpt, relative
from .projects import opened, read
from .retrieval import POLICY

ROOT = Path(__file__).resolve().parents[1]
BLOCKED = re.compile(r"(^|[/_.-])(eval(?:uation)?|benchmarks?|ground_truth|judgments?|fixtures?|"
                     r"tests?|answers?|held[_-]out|gold|labels?|secrets?|credentials?|tokens?|"
                     r"private|data|node_modules|vendor)([/_.-]|$)", re.I)
SUFFIXES = {".py", ".pyi", ".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs", ".yaml", ".yml", ".toml", ".json"}


def permitted(root, directory, path):
    relative(path)
    full = Path(directory) / path
    if (root == ROOT or root.is_relative_to(ROOT) or ROOT.is_relative_to(root)
            or BLOCKED.search(str(full)) or any(part.startswith(".") for part in full.parts)
            or full.suffix not in SUFFIXES):
        raise ValueError("Unapproved source")
    return str(full)


def checked(data, digest):
    if sha256(data).hexdigest() != digest:
        raise ValueError("Source changed")
    text = data.decode()
    if not POLICY.permits_text(text) or "\0" in text:
        raise ValueError("Rejected source")
    return text


def excerpt(scope, approval, text):
    if not POLICY.permits_text(text):
        raise ValueError("Rejected excerpt")
    return Excerpt(citation="ctx_" + sha256(
        f"{scope.incident.application}:{scope.incident.revision}:{scope.service.name}:{approval.digest()}".encode()
    ).hexdigest(), text=text)


def lines(scope, ranges):
    output = []
    for item in ranges:
        path = permitted(scope.root, scope.service.directory, item.path)
        text = checked(read(scope.root, path), item.sha256).splitlines()
        if item.last > len(text):
            raise ValueError("Missing source lines")
        output.append(excerpt(scope, item, "\n".join(text[item.first - 1:item.last])))
    return tuple(output)


async def blob(root, commit, path):
    # Fixed plumbing command, no hooks, external diff, text conversion or lazy fetch.
    with opened(root, ".git"):
        pass
    proc = await asyncio.create_subprocess_exec(
        "/usr/bin/git", "--no-lazy-fetch", "--no-replace-objects", "--git-dir=.git",
        "cat-file", "blob", f"{commit}:{path}", cwd=root,
        env={"PATH": "/usr/bin:/bin", "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": "/dev/null",
             "GIT_TERMINAL_PROMPT": "0", "GIT_OPTIONAL_LOCKS": "0"},
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL, limit=65537)
    try:
        await proc.stdout.readexactly(65537)
        raise ValueError("Oversized Git blob")
    except asyncio.IncompleteReadError as end:
        if await proc.wait():
            raise ValueError("Missing Git blob")
        return end.partial
    finally:
        if proc.returncode is None:
            proc.kill()
            await proc.wait()


async def diff(scope, item):
    path = permitted(scope.root, scope.service.directory, item.path)
    before = checked(await blob(scope.root, item.before, path), item.before_sha256)
    after = checked(await blob(scope.root, item.after, path), item.after_sha256)
    if max(before.count("\n"), after.count("\n")) > 500:
        raise ValueError("Git diff line limit")
    change = "\n".join(unified_diff(before.splitlines(), after.splitlines(), "before", "after", n=1, lineterm=""))
    return (excerpt(scope, item, change),)
