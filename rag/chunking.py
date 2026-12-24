"""Convert approved sources into LangChain Documents with exact citations."""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from collections.abc import Iterator
from hashlib import sha256
import json
import re
from uuid import NAMESPACE_URL, uuid5

from langchain_core.documents import Document
from tree_sitter import Node

from .budget import TokenBudget
from .python_source import definitions, line_bounds, parse_python
from .sources import Source, source_lines

MAX_PROBE_CHARS = 4096
HEADING = re.compile(r"^ {0,3}#{1,6}\s+(.+?)\s*#*\s*$")
FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
CONFIG_BOUNDARY = re.compile(r"^(?:[\w.-]+:\s*(?:#.*)?$|\w[^#]*\{\s*$)")


@dataclass(frozen=True)
class Region:
    start: int
    end: int
    symbol: str | None = None
    heading: str | None = None


def _python_regions(source: Source, lines: list[str], budget: TokenBudget) -> Iterator[Region]:
    root = parse_python(source.text)

    def walk(container: Node, start: int, end: int, symbol: str | None):
        cursor = start
        for local, node, definition in definitions(container):
            first, last = line_bounds(node)
            first -= 1
            if first > cursor:
                yield Region(cursor, first, symbol=symbol)
            qualified = f"{symbol}.{local}" if symbol else local
            body = definition.child_by_field_name("body")
            if any(definitions(body)):
                yield from walk(body, first, last, qualified)
            elif sum(map(len, lines[first:last])) > MAX_PROBE_CHARS or not budget.fits(
                "".join(lines[first:last])
            ):
                cursor = first
                for statement in body.named_children:
                    row = statement.start_point.row
                    if row > cursor:
                        yield Region(cursor, row, symbol=qualified)
                    cursor = row
                if last > cursor:
                    yield Region(cursor, last, symbol=qualified)
            else:
                yield Region(first, last, symbol=qualified)
            cursor = last
        if end > cursor:
            yield Region(cursor, end, symbol=symbol)

    yield from walk(root, 0, len(lines), source.symbol_prefix)


def _text_regions(lines: list[str], kind: str) -> Iterator[Region]:
    start = 0
    heading = None
    fence = None
    for index, raw in enumerate(lines):
        line = raw.rstrip("\r\n")
        delimiter = FENCE.match(line) if kind in {"runbook", "incident"} else None
        if delimiter:
            marker, rest = delimiter.groups()
            if fence is None:
                fence = marker
            elif marker[0] == fence[0] and len(marker) >= len(fence) and not rest.strip():
                fence = None
            continue
        if fence is not None:
            continue
        match = HEADING.match(line) if kind in {"runbook", "incident"} else None
        if match or (kind == "config" and CONFIG_BOUNDARY.match(line)):
            if index > start:
                yield Region(start, index, heading=heading)
            start = index
            heading = match.group(1) if match else line.strip()
        elif not line.strip() and kind in {"runbook", "incident", "git_commit"}:
            yield Region(start, index + 1, heading=heading)
            start = index + 1
    if len(lines) > start:
        yield Region(start, len(lines), heading=heading)


def _bounded_spans(text: str, offsets: list[int], start: int, end: int, budget: TokenBudget):
    """Split oversized text at lines when possible and retain partial-line offsets."""
    while start < end:
        index = bisect_right(offsets, start)
        limit = min(start + MAX_PROBE_CHARS, end)
        stop = min(offsets[index], limit)
        if budget.fits(text[start:stop]):
            while stop < limit and stop == offsets[index]:
                candidate = min(offsets[index + 1], end)
                if candidate > limit:
                    break
                if not budget.fits(text[start:candidate]):
                    break
                index += 1
                stop = candidate
        else:
            while stop - start > 1 and not budget.fits(text[start:stop]):
                stop = start + (stop - start) // 2
            if not budget.fits(text[start:stop]):
                raise ValueError("Token budget cannot fit one source character")
        if text[start:stop].strip():
            yield start, stop
        start = stop


def chunk_source(source: Source, budget: TokenBudget, *, repo_id: str = "shira") -> Iterator[Document]:
    lines = source_lines(source.text)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    regions = (
        _python_regions(source, lines, budget)
        if source.kind == "code"
        else _text_regions(lines, source.kind)
    )
    for region in regions:
        for start, end in _bounded_spans(source.text, offsets, offsets[region.start], offsets[region.end], budget):
            first, last = bisect_right(offsets, start) - 1, bisect_left(offsets, end) - 1
            body = source.text[start:end]
            metadata = {
                "repo_id": repo_id, "source_type": source.kind, "revision": source.revision,
                "path": source.path, "service": source.service, **source.details,
            }
            identity = [repo_id, source.kind, source.path, source.revision]
            if source.diff_lines:
                metadata.update(old_revision=source.details["parent_revision"], new_revision=source.revision)
                for side, offset in (("old", 0), ("new", 1)):
                    numbers = [row[offset] for row in source.diff_lines[first:last + 1] if row[offset] is not None]
                    metadata[f"{side}_path"] = source.path if numbers else None
                    metadata[f"{side}_line_start"] = numbers[0] if numbers else None
                    metadata[f"{side}_line_end"] = numbers[-1] if numbers else None
                identity.extend([source.diff_lines[first], source.diff_lines[last]])
            else:
                first_line = first + 1 + source.line_offset
                last_line = last + 1 + source.line_offset
                metadata.update(line_start=first_line, line_end=last_line)
                identity.extend([first_line, last_line])
            columns = (start - offsets[first] + 1, end - offsets[last])
            if not source.diff_lines:
                metadata.update(column_start=columns[0], column_end=columns[1])
            if region.symbol:
                metadata["symbol"] = region.symbol
            if region.heading:
                metadata["heading"] = region.heading
            metadata["content_sha256"] = sha256(body.encode("utf-8")).hexdigest()
            identifier = uuid5(NAMESPACE_URL, json.dumps([*identity, *columns]))
            yield Document(id=str(identifier), page_content=body, metadata=metadata)
