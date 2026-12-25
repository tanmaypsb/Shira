"""Local E5 inference for the approved Stage 1 tokenizer and corpus."""

from hashlib import file_digest
from pathlib import Path
import re

from langchain_core.embeddings import Embeddings
import numpy as np

from .budget import TOKENIZER_FILE_SHA256, TokenBudget

MODEL = "intfloat/e5-base-v2"
REVISION = "f52bf8ec8c7124536f0efb74aca902b2995e5bcd"
DIMENSIONS = 768
PASSAGE_PREFIX = "passage: "
NORM_TOLERANCE = 1e-5
TEST_IDENTITY = ("synthetic-test-encoder", "test-only")
MODEL_DIR = Path("rag/.models/e5-base-v2") / REVISION
# Verified against the Git blobs and safetensors LFS digest of the pinned revision.
MODEL_FILES = {
    "config.json": "01cc39aa39538a8179aa131c8a16adc03b506c92009f091502e4eb0c702f5f78",
    "modules.json": "c6e29747481e8b5dd2b58401966aeac910de39092f90cda9a704b1545f902b04",
    "1_Pooling/config.json": "f586ab6c734af7b8d14d898bfa7faa886f23b46f86dd1730514309893af13d75",
    "sentence_bert_config.json": "948201d8329907aae938fa62f9ceeed53f5694dacc2b87b9f3b78b37ee986529",
    "special_tokens_map.json": "b6d346be366a7d1d48332dbc9fdf3bf8960b5d879522b7799ddba59e76237ee3",
    "tokenizer.json": TOKENIZER_FILE_SHA256,
    "tokenizer_config.json": "ae83fa6ca0333117ff12606020af925d648667ef70d92ff7f27d781ba0ca4544",
    "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
    "model.safetensors": "d0d559c47d5f71b1d280b13b62a2657f3e3bc70c0786f9ab91a36545e6a8f693",
}


def _verify_model(directory: Path) -> None:
    for name, expected in MODEL_FILES.items():
        try:
            with (directory / name).open("rb") as handle:
                digest = file_digest(handle, "sha256").hexdigest()
        except OSError as error:
            raise ValueError(f"Missing or unreadable local E5 asset {name}") from error
        if digest != expected:
            raise ValueError(f"E5 asset {name} does not match the pinned revision")


def _load_model(directory: Path, device: str):
    _verify_model(directory)
    if device != "cpu":
        import torch

        index = int(device.partition(":")[2] or 0)
        if not torch.cuda.is_available() or index >= torch.cuda.device_count():
            raise ValueError(f"CUDA device {device} is unavailable")
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(
        str(directory.resolve()), device=device, local_files_only=True,
        trust_remote_code=False, model_kwargs={"use_safetensors": True},
    )


def validate_vector(vector: object) -> None:
    """Accept float32 rounding in a unit norm, with an absolute tolerance of 1e-5."""
    if not isinstance(vector, (list, np.ndarray)):
        raise ValueError("Missing or invalid dense vector")
    values = np.asarray(vector)
    if values.shape != (DIMENSIONS,) or values.dtype.kind not in "fiu":
        raise ValueError("Expected a numeric 768-dimensional vector")
    if not np.isfinite(values).all() or not np.isclose(
        np.linalg.norm(values.astype(np.float64)), 1.0, rtol=0, atol=NORM_TOLERANCE,
    ):
        raise ValueError("Expected a finite, normalized dense vector")


class E5Embeddings(Embeddings):
    def __init__(
        self, budget: TokenBudget, directory: Path = MODEL_DIR, *,
        device: str = "cpu", batch_size: int = 8,
    ):
        if not re.fullmatch(r"cpu|cuda(?::[0-9]+)?", device):
            raise ValueError("Device must be cpu, cuda or cuda:N")
        self._configure(budget, _load_model(directory, device), batch_size, (MODEL, REVISION))

    @classmethod
    def for_testing(cls, budget: TokenBudget, model, *, batch_size: int = 8):
        """Inject a synthetic encoder with an identity that cannot match production."""
        instance = cls.__new__(cls)
        instance._configure(budget, model, batch_size, TEST_IDENTITY)
        return instance

    def _configure(self, budget: TokenBudget, model, batch_size: int, identity: tuple[str, str]):
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("Batch size must be a positive integer")
        self.budget = budget
        self.batch_size = batch_size
        self._model = model
        self._identity = identity
        if self._model.get_embedding_dimension() != DIMENSIONS or self._model.max_seq_length != 512:
            raise ValueError("Expected a 768-dimensional E5 model with a 512-token limit")

    @property
    def identity(self) -> tuple[str, str]:
        return self._identity

    def _encode(self, inputs: list[str]) -> list[list[float]]:
        if not inputs:
            return []
        vectors = np.asarray(self._model.encode(
            inputs, batch_size=self.batch_size, normalize_embeddings=True,
            convert_to_numpy=True, show_progress_bar=False,
        ), dtype=np.float32)
        if vectors.shape != (len(inputs), DIMENSIONS):
            raise ValueError("Unexpected E5 embedding dimensions")
        for vector in vectors:
            validate_vector(vector)
        return vectors.tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if any(not text.strip() or not self.budget.fits(text) for text in texts):
            raise ValueError("Passage is empty or exceeds the Stage 1 token budget")
        return self._encode([PASSAGE_PREFIX + text for text in texts])

    def embed_query(self, text: str) -> list[float]:
        if not text.strip():
            raise ValueError("Search query cannot be empty")
        query = "query: " + text
        if (len(self.budget.e5.encode(query).ids) > self.budget.limits.embedding
                or len(self.budget.minilm.encode(text, add_special_tokens=False).ids) > self.budget.limits.query):
            raise ValueError("Query exceeds the Stage 1 token budget")
        return self._encode([query])[0]
