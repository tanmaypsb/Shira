"""Reviewed corpus paths and revisions. A path outside this policy is never loaded."""

from dataclasses import dataclass
from pathlib import PurePosixPath
import re

SNAPSHOT = "b9309538517c066fc47f463ba5e78e4de9874d9a"
HISTORY = (
    "891be562a68f2970c0793480083ac35895dc1a3a",
    "b81bcadb660dca9fe7353e9127a0bc07e2cfd521",
    "ff98e9ac050c2870942256fc25b173c7395c9b1f",
    "57a613f927eaeb49efbf1264045c9c68e911654e",
)
CODE_PATHS = (
    "apps/gateway/app/main.py",
    "apps/inventory/app/main.py",
    "apps/payments/app/main.py",
)
CONFIG_PATHS = (
    "docker-compose.yml",
    "infrastructure/alloy/config.alloy",
    "infrastructure/loki/loki-config.yaml",
    "infrastructure/prometheus/prometheus.yml",
    "infrastructure/tempo/tempo.yaml",
)
OBJECT_ID = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")

SENSITIVE_TEXT = re.compile(
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----"
    r"|\b(?:gh[pousr]_[a-z0-9]{20,}|github_pat_[a-z0-9_]{20,}|sk-[a-z0-9_-]{16,}|(?:AKIA|ASIA)[A-Z0-9]{16})\b"
    r"|\bBearer[ \t]+[a-z0-9._~+/-]{8,}",
    re.IGNORECASE,
)
CONNECTION_PASSWORD = re.compile(r"://[^/@\s:]+:(?P<value>[^/@\s]+)@")
SECRET_ASSIGNMENT = re.compile(
    r"""\b[a-z0-9_-]*(?:password|passwd|api[_-]?key|token|secret)["']?\s*[:=]\s*"""
    r"""(?P<value>"[^"\n]*"|'[^'\n]*'|\$\{[^}\n]*\}|[^\s,}\]]+)""",
    re.IGNORECASE,
)
SECRET_REFERENCE = re.compile(
    r"\$\{[A-Z_][A-Z0-9_]*\}|\$[A-Z_][A-Z0-9_]*|None|null"
)
EVALUATION_TEXT = re.compile(
    r"synthetic test fixture|held[-_ ]out benchmark|benchmark[_ -]answer"
    r"""|\b(?:correct_fix|expected_symptoms|ground_truth|root_cause_hypothesis)["']?\s*[:=]""",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ReviewedSource:
    """Approve a complete blob or only specified Python definitions or inclusive lines."""

    path: str
    blob_id: str
    ranges: tuple[tuple[int, int], ...] = ()
    symbols: tuple[str, ...] = ()

    def __post_init__(self):
        if self.path not in (*CODE_PATHS, *CONFIG_PATHS, "apps/orders/app/main.py"):
            raise ValueError("Source path is outside the approved application and configuration roots")
        if not OBJECT_ID.fullmatch(self.blob_id):
            raise ValueError("Source approval requires a full Git blob ID")
        if self.path.startswith("apps/orders/") and not (self.ranges or self.symbols):
            raise ValueError("Orders requires specific reviewed spans or symbols")
        if self.ranges and self.symbols:
            raise ValueError("Use either line ranges or symbols for a source")
        if self.symbols and not self.path.endswith(".py"):
            raise ValueError("Symbol approvals require Python source")
        if len(set(self.symbols)) != len(self.symbols) or any(
            not all(part.isidentifier() for part in name.split(".")) for name in self.symbols
        ):
            raise ValueError("Expected unique qualified Python symbols")
        previous = 0
        for start, end in self.ranges:
            if type(start) is not int or type(end) is not int or not previous < start <= end:
                raise ValueError("Use ordered, disjoint, 1-based inclusive line ranges")
            previous = end


DEFAULT_SOURCES = (
    ReviewedSource(CODE_PATHS[0], "235df2a152e8105f77eafba88e308217e4c2f534"),
    ReviewedSource(CODE_PATHS[1], "9c102837ecf9d2a92e3d37be917183d492d2e9e1"),
    ReviewedSource(CODE_PATHS[2], "f7993f28229ebbcb4ba2ea4dac663a093e43ce12"),
    ReviewedSource(
        "apps/orders/app/main.py",
        "147450b7eab6ebc04815e20fd3ad9058d4b9df96",
        ranges=((1, 22), (27, 104), (146, 146), (149, 235)),
    ),
    ReviewedSource(CONFIG_PATHS[0], "6b1eb43c053ce0dc99ad2c3b68553d4fba07b946"),
    ReviewedSource(CONFIG_PATHS[1], "e7e52e07ee9ab1da309081360eb82e20cc171570"),
    ReviewedSource(CONFIG_PATHS[2], "c3b8052335d9530ad51600cca27a14979fcb0af0"),
    ReviewedSource(CONFIG_PATHS[3], "78925bbc0f724248549a44d57d92834abbaed89f"),
    ReviewedSource(CONFIG_PATHS[4], "2e5229d583f5c47721b85ca1fe8e670a7f16c157"),
)


@dataclass(frozen=True)
class ReviewedDocument:
    path: str
    blob_id: str
    service: str | None = None
    incident_id: str | None = None

    def __post_init__(self):
        path = PurePosixPath(self.path)
        if (
            path.as_posix() != self.path
            or path.parts[:2] not in {("docs", "runbooks"), ("docs", "incidents")}
            or len(path.parts) < 3
            or path.suffix not in {".md", ".txt"}
            or any(part.startswith(".") for part in path.parts)
            or any(part.lower() in {"data", "fixtures", "tests", "evaluation"} for part in path.parts)
            or not OBJECT_ID.fullmatch(self.blob_id)
        ):
            raise ValueError("Document approval requires an exact path and Git blob ID")
        if (path.parts[1] == "incidents") != bool(self.incident_id):
            raise ValueError("Only incident reports require an incident ID")
        if self.service is not None and self.service not in {"gateway", "orders", "payments", "inventory"}:
            raise ValueError("Unknown Shira service")


@dataclass(frozen=True)
class CorpusPolicy:
    snapshot: str = SNAPSHOT
    history: tuple[str, ...] = HISTORY
    documents: tuple[ReviewedDocument, ...] = ()
    held_out_terms: tuple[str, ...] = ()
    sources: tuple[ReviewedSource, ...] = DEFAULT_SOURCES

    def __post_init__(self):
        if any(not OBJECT_ID.fullmatch(oid) for oid in (self.snapshot, *self.history)):
            raise ValueError("Corpus revisions must be full Git object IDs")
        if len(set(self.history)) != len(self.history):
            raise ValueError("Duplicate history approval")
        if len({source.path for source in self.sources}) != len(self.sources):
            raise ValueError("Duplicate source approval")
        if len({document.path for document in self.documents}) != len(self.documents):
            raise ValueError("Duplicate document approval")
        if any(not term.strip() for term in self.held_out_terms):
            raise ValueError("Held-out markers cannot be empty")

    def exclusion_reason(self, text: str) -> str | None:
        for pattern in (SECRET_ASSIGNMENT, CONNECTION_PASSWORD):
            for match in pattern.finditer(text):
                value = match["value"].strip("\"'")
                if value and not SECRET_REFERENCE.fullmatch(value):
                    return "credential_marker"
        if SENSITIVE_TEXT.search(text):
            return "credential_marker"
        if EVALUATION_TEXT.search(text):
            return "evaluation_marker"
        if any(term.casefold() in text.casefold() for term in self.held_out_terms):
            return "held_out_marker"
        return None

    def permits_text(self, text: str) -> bool:
        return self.exclusion_reason(text) is None
