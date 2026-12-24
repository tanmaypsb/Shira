"""Load reviewed UTF-8 Git objects and retain provenance for each source line."""

from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
import re
import subprocess
from typing import Iterator

from .policy import CorpusPolicy, ReviewedSource
from .python_source import symbol_ranges

MAX_BLOB_BYTES = 512 * 1024


@dataclass(frozen=True)
class Source:
    text: str
    kind: str
    revision: str
    path: str | None = None
    service: str | None = None
    details: dict = field(default_factory=dict)
    diff_lines: tuple[tuple[int | None, int | None], ...] = ()
    line_offset: int = 0
    symbol_prefix: str | None = None


@dataclass(frozen=True)
class Exclusion:
    revision: str
    path: str | None
    reason: str


def source_lines(text: str) -> list[str]:
    """Keep Git's LF-based line numbering, including original CRLF bytes."""
    lines = text.split("\n")
    return [line + "\n" for line in lines[:-1]] + ([lines[-1]] if lines[-1] else [])


def service_for(path: str) -> str | None:
    return path.split("/")[1] if path.startswith("apps/") else None


class GitCorpus:
    def __init__(self, root: Path, policy: CorpusPolicy = CorpusPolicy()):
        self.root = root.resolve()
        self.policy = policy
        self.exclusions: list[Exclusion] = []
        if not self.root.is_dir():
            raise ValueError("Repository path must be an existing directory")
        try:
            self.root = Path(self._git("rev-parse", "--show-toplevel").decode().removesuffix("\n"))
        except ValueError as error:
            raise ValueError("Repository path must be inside a Git worktree") from error

    def _git(self, *args: str) -> bytes:
        result = subprocess.run(
            ["git", "--no-replace-objects", "--literal-pathspecs", "-C", str(self.root), *args],
            capture_output=True,
            timeout=20,
        )
        if result.returncode:
            raise ValueError(f"Git corpus operation failed ({args[0]})")
        return result.stdout

    def _exclude(self, revision: str, path: str | None, reason: str) -> None:
        self.exclusions.append(Exclusion(revision, path, reason))

    def _blob(self, revision: str, path: str, expected_id: str | None = None) -> str | None:
        entry = self._git("ls-tree", "--full-tree", "-z", revision, "--", path)
        if not entry:
            if expected_id is not None:
                self._exclude(revision, path, "missing_path")
            return ""
        info, _, _ = entry.partition(b"\t")
        mode, kind, oid = info.decode("ascii").split()
        if mode not in {"100644", "100755"} or kind != "blob":
            self._exclude(revision, path, "non_regular_file")
            return None
        if expected_id is not None and oid != expected_id:
            self._exclude(revision, path, "unapproved_blob")
            return None
        if int(self._git("cat-file", "-s", oid)) > MAX_BLOB_BYTES:
            self._exclude(revision, path, "size_limit")
            return None
        try:
            text = self._git("cat-file", "blob", oid).decode("utf-8")
        except UnicodeDecodeError:
            self._exclude(revision, path, "invalid_utf8")
            return None
        reason = "binary_content" if "\0" in text else self.policy.exclusion_reason(text)
        if reason:
            self._exclude(revision, path, reason)
            return None
        if not text.strip() and expected_id is not None:
            self._exclude(revision, path, "empty_content")
            return None
        return text

    def _approved_sources(self, approved: ReviewedSource) -> Iterator[Source]:
        revision = self.policy.snapshot
        path = approved.path
        text = self._blob(revision, path, approved.blob_id)
        if not text:
            return
        kind = "code" if path.endswith(".py") else "config"
        service = service_for(path)
        details = {"blob_id": approved.blob_id}
        if not approved.ranges and not approved.symbols:
            yield Source(text, kind, revision, path, service, details)
            return

        lines = source_lines(text)
        try:
            ranges = (
                symbol_ranges(text, approved.symbols) if approved.symbols
                else [(start, end, "") for start, end in approved.ranges]
            )
        except ValueError:
            self._exclude(revision, path, "invalid_symbol_selection")
            return
        if any(end > len(lines) for _, end, _ in ranges):
            self._exclude(revision, path, "range_out_of_bounds")
            return
        selections = []
        for start, end, symbol in ranges:
            excerpt = "".join(lines[start - 1:end])
            if service == "orders" and re.search(r"\bfault|__faults|\binject", excerpt, re.IGNORECASE):
                self._exclude(revision, path, "fault_control_marker")
                return
            if not excerpt.strip():
                self._exclude(revision, path, "empty_selection")
                return
            selections.append(Source(
                excerpt, kind, revision, path, service, details,
                line_offset=start - 1, symbol_prefix=symbol.rpartition(".")[0] or None,
            ))
        yield from selections

    def sources(self) -> Iterator[Source]:
        self.exclusions.clear()
        revision = self.policy.snapshot
        if self._git("cat-file", "-t", revision).strip() != b"commit":
            raise ValueError("Corpus snapshot must identify a commit")
        history_paths = []
        for approved in self.policy.sources:
            for source in self._approved_sources(approved):
                if not approved.ranges and not approved.symbols:
                    history_paths.append(approved.path)
                yield source

        for approved in self.policy.documents:
            text = self._blob(revision, approved.path, approved.blob_id)
            if text:
                kind = "incident" if approved.incident_id else "runbook"
                details = {"blob_id": approved.blob_id}
                if approved.incident_id:
                    details["incident_id"] = approved.incident_id
                yield Source(text, kind, revision, approved.path, approved.service, details)

        for commit in self.policy.history:
            yield from self._history(commit, history_paths)

    def _history(self, commit: str, history_paths: list[str]) -> Iterator[Source]:
        ancestry = self._git("rev-list", "--ancestry-path", f"{commit}..{self.policy.snapshot}")
        if commit != self.policy.snapshot and self.policy.snapshot.encode() not in ancestry.splitlines():
            raise ValueError("Approved history must be an ancestor of the snapshot")
        parents, timestamp, message = self._git(
            "show", "-s", "--no-notes", "--no-show-signature", "--format=format:%P%x00%cI%x00%B", commit
        ).decode("utf-8").split("\0", 2)
        parent_ids = parents.split()
        if len(parent_ids) > 1:
            raise ValueError("Approve individual non-merge commits for Git ingestion")
        parent = parent_ids[0] if parent_ids else None
        details = {"parent_revision": parent, "committed_at": timestamp}
        reason = self.policy.exclusion_reason(message)
        if reason:
            self._exclude(commit, None, reason)
            return
        if message.strip():
            yield Source(message, "git_commit", commit, details=details)

        # Read each side of approved paths independently. A cross-policy rename
        # is represented only by the approved side, without disclosing the other path.
        for path in history_paths:
            before = self._blob(parent, path) if parent else ""
            after = self._blob(commit, path)
            if before is None or after is None or before == after:
                continue
            old, new = source_lines(before), source_lines(after)
            matcher = SequenceMatcher(None, old, new)
            for group in matcher.get_grouped_opcodes(n=2):
                rows = []
                references = []
                for operation, a, b, c, d in group:
                    if operation == "equal":
                        for left, right in zip(range(a, b), range(c, d), strict=True):
                            rows.append(" " + old[left].removesuffix("\n") + "\n")
                            references.append((left + 1, right + 1))
                    if operation in {"replace", "delete"}:
                        for left in range(a, b):
                            rows.append("-" + old[left].removesuffix("\n") + "\n")
                            references.append((left + 1, None))
                    if operation in {"replace", "insert"}:
                        for right in range(c, d):
                            rows.append("+" + new[right].removesuffix("\n") + "\n")
                            references.append((None, right + 1))
                if rows:
                    yield Source(
                        "".join(rows), "git_diff", commit, path, service_for(path),
                        details, tuple(references),
                    )
