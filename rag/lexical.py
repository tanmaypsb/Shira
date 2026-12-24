"""Bounded lexical expansion shared by BM25 documents and queries."""

import re

# A path can contain route parameters, dotted filenames and hyphenated segments.
_SEGMENT = r"(?:[\w]+(?:[.-][\w]+)*|\{[\w]+\})"
_LEXEME = re.compile(rf"(?<!\w)/{_SEGMENT}(?:/{_SEGMENT})*|{_SEGMENT}(?:/{_SEGMENT})*")
_PART = re.compile(r"[^/._{}-]+")
_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_ERROR_NUMBER = re.compile(r"\d{3,}")
_MAX_FORMS = 16


def _forms(lexeme: str):
    yield lexeme
    for segment in lexeme.split("/"):
        if not segment:
            continue
        yield segment
        if segment.startswith("{"):
            yield segment[1:-1]
        for part in _PART.findall(segment):
            yield part
            yield from _CAMEL.split(part)
            yield from _ERROR_NUMBER.findall(part)


def tokenize(text: str) -> list[str]:
    """Keep repeated occurrences, but count each form only once per lexeme."""
    tokens = []
    for match in _LEXEME.finditer(text):
        seen = set()
        for form in _forms(match.group()):
            term = form.casefold()
            if term not in seen:
                tokens.append(term)
                seen.add(term)
                if len(seen) == _MAX_FORMS:
                    break
    return tokens
