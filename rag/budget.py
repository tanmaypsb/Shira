"""Measure Stage 1 chunks using the two local model tokenizer files."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from tokenizers import Tokenizer

# The two reviewed model revisions ship byte-identical BERT tokenizers.
TOKENIZER_FILE_SHA256 = "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66"
TOKENIZER_CONFIG_SHA256 = "9114256b104cca80e04367526f03f46aa3c443c2ed174904142a73bbf13b9fbb"


def _load_tokenizer(path: Path) -> Tokenizer:
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != TOKENIZER_FILE_SHA256:
        raise ValueError("Tokenizer file does not match the approved model revision")
    return Tokenizer.from_str(raw.decode("utf-8"))


def _validate_tokenizer(tokenizer: Tokenizer) -> None:
    if tokenizer.truncation is not None or tokenizer.padding is not None:
        raise ValueError("Token counting requires unpadded, untruncated tokenizers")
    cls, sep = tokenizer.token_to_id("[CLS]"), tokenizer.token_to_id("[SEP]")
    single = tokenizer.encode("x")
    pair = tokenizer.encode("x", "y")
    if (
        cls is None or sep is None or cls == sep
        or single.ids != [cls, *tokenizer.encode("x", add_special_tokens=False).ids, sep]
        or pair.ids != [cls, *single.ids[1:], *tokenizer.encode("y", add_special_tokens=False).ids, sep]
        or single.special_tokens_mask != [1, 0, 1]
        or pair.special_tokens_mask != [1, 0, 1, 0, 1]
        or pair.type_ids != [0, 0, 0, 1, 1]
        or tokenizer.num_special_tokens_to_add(True) != 3
    ):
        raise ValueError("Expected BERT single and paired special tokens")
    if sha256(tokenizer.to_str().encode()).hexdigest() != TOKENIZER_CONFIG_SHA256:
        raise ValueError("Unapproved tokenizer configuration")


@dataclass(frozen=True)
class TokenLimits:
    chunk: int = 320
    embedding: int = 512
    pair: int = 512
    query: int = 128

    def __post_init__(self):
        if not all(type(value) is int for value in (self.chunk, self.embedding, self.pair, self.query)):
            raise ValueError("Token limits must be integers")
        if not (0 < self.chunk <= 512 and 0 < self.embedding <= 512 and 0 < self.query < self.pair <= 512):
            raise ValueError("Invalid E5/MiniLM token limits")


@dataclass(frozen=True)
class TokenBudget:
    e5: Tokenizer
    minilm: Tokenizer
    limits: TokenLimits = TokenLimits()

    @classmethod
    def from_files(cls, e5: Path, minilm: Path, limits: TokenLimits = TokenLimits()):
        return cls(_load_tokenizer(e5), _load_tokenizer(minilm), limits)

    def __post_init__(self):
        for tokenizer in (self.e5, self.minilm):
            _validate_tokenizer(tokenizer)
        if len(self.e5.encode("passage: ").ids) >= min(self.limits.embedding, self.limits.chunk):
            raise ValueError("E5 budget leaves no room beyond the prefix")
        if self.limits.query + self.minilm.num_special_tokens_to_add(True) >= self.limits.pair:
            raise ValueError("MiniLM budget leaves no room for a passage")
        if not self.fits("x"):
            raise ValueError("Token budget cannot fit a minimal passage")

    def fits(self, passage: str) -> bool:
        embedding_tokens = len(self.e5.encode("passage: " + passage).ids)
        passage_tokens = len(self.minilm.encode(passage, add_special_tokens=False).ids)
        return (
            embedding_tokens <= min(self.limits.embedding, self.limits.chunk)
            and passage_tokens <= self.limits.chunk
            and passage_tokens + self.limits.query + self.minilm.num_special_tokens_to_add(True)
            <= self.limits.pair
        )

    def fits_pair(self, query: str, passage: str) -> bool:
        return (
            len(self.minilm.encode(query, add_special_tokens=False).ids) <= self.limits.query
            and len(self.minilm.encode(query, passage).ids) <= self.limits.pair
        )
