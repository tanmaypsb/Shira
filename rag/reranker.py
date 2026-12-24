"""Local MiniLM cross-encoder using the approved Stage 1 pair tokenizer."""

from functools import lru_cache
from hashlib import file_digest
from math import isfinite
from pathlib import Path
from threading import Lock
from weakref import WeakValueDictionary

from .budget import TokenBudget

MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
MODEL_DIR = Path("rag/.models/ms-marco-MiniLM-L6-v2") / REVISION
MODEL_FILES = {
    "config.json": "380e02c93f431831be65d99a4e7e5f67c133985bf2e77d9d4eba46847190bacc",
    "model.safetensors": "821d1aa69520101d6e0737f78a042ae25b19e5cb9160701909d10434f4aeb0ae",
}


_locks_guard = Lock()
_directory_locks = WeakValueDictionary()


def _load_model(directory: Path):
    # lru_cache alone permits concurrent misses. Keep the directory lock alive
    # while callers hold or wait for it and release it after the last caller.
    directory = directory.resolve()
    with _locks_guard:
        lock = _directory_locks.setdefault(directory, Lock())
    with lock:
        return _cached_model(directory)


@lru_cache(maxsize=4)
def _cached_model(directory: Path):
    return _initialize_model(directory)


def _initialize_model(directory: Path):
    for name, expected in MODEL_FILES.items():
        try:
            with (directory / name).open("rb") as handle:
                actual = file_digest(handle, "sha256").hexdigest()
        except OSError as error:
            raise ValueError(f"Missing or unreadable local MiniLM asset {name}") from error
        if actual != expected:
            raise ValueError(f"MiniLM asset {name} does not match the pinned revision")
    from transformers import BertForSequenceClassification

    try:
        model = BertForSequenceClassification.from_pretrained(
            directory, local_files_only=True, use_safetensors=True,
        )
        return model.eval()
    except Exception as error:
        raise RuntimeError("Failed to initialize the local MiniLM cross-encoder") from error


class MiniLMReranker:
    def __init__(self, budget: TokenBudget, directory: Path = MODEL_DIR, *, batch_size: int = 8):
        self.budget = budget
        self.directory = directory.resolve()
        self.batch_size = batch_size
        self.validate()

    def validate(self) -> None:
        if type(self.batch_size) is not int or self.batch_size < 1:
            raise ValueError("Reranker batch size must be a positive integer")
        if not isinstance(self.directory, Path):
            raise ValueError("Expected a local MiniLM model directory")

    def score(self, query: str, passages: list[str]) -> list[float]:
        self.validate()
        if not passages:
            return []
        if not query.strip() or any(not self.budget.fits_pair(query, text) for text in passages):
            raise ValueError("Empty query or query-document pair exceeds the MiniLM token budget")
        model = _load_model(self.directory)
        import torch

        scores = []
        tokenizer = self.budget.minilm
        with torch.inference_mode():
            for start in range(0, len(passages), self.batch_size):
                batch = passages[start:start + self.batch_size]
                pairs = tokenizer.encode_batch([(query, text) for text in batch])
                width = max(len(pair.ids) for pair in pairs)
                for pair in pairs:
                    pair.pad(width, pad_id=0, pad_token="[PAD]")
                try:
                    logits = model(
                        input_ids=torch.tensor([pair.ids for pair in pairs]),
                        attention_mask=torch.tensor([pair.attention_mask for pair in pairs]),
                        token_type_ids=torch.tensor([pair.type_ids for pair in pairs]),
                    ).logits
                except Exception as error:
                    raise RuntimeError("Local MiniLM reranking inference failed") from error
                if logits.shape != (len(batch), 1):
                    raise ValueError("Expected one MiniLM logit per query-document pair")
                scores.extend(logits[:, 0].tolist())
        if not all(isfinite(score) for score in scores):
            raise ValueError("MiniLM produced a non-finite score")
        return scores
