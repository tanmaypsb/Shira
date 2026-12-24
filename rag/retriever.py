"""LangChain dense retrieval with exact metadata constraints and cosine scores."""

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnableConfig
from langsmith import tracing_context
from pydantic import Field

from .embeddings import E5Embeddings
from .index import DenseIndex


class DenseRetriever(BaseRetriever):
    index: DenseIndex
    embeddings: E5Embeddings
    top_k: int = Field(default=20, gt=0, strict=True)
    filters: dict[str, str] = Field(default_factory=dict)

    def model_post_init(self, context) -> None:
        self.index.require_model(self.embeddings)

    # BaseRetriever initializes callbacks before calling _get_relevant_documents.
    # Suppress automatic tracing around the full invocation, including that setup.
    def invoke(self, input: str, config: RunnableConfig | None = None, **kwargs) -> list[Document]:
        with tracing_context(enabled=False, parent=False):
            return super().invoke(input, config, **kwargs)

    async def ainvoke(self, input: str, config: RunnableConfig | None = None, **kwargs) -> list[Document]:
        with tracing_context(enabled=False, parent=False):
            return await super().ainvoke(input, config, **kwargs)

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun,
    ) -> list[Document]:
        return self.index.search(query, embeddings=self.embeddings, top_k=self.top_k, filters=self.filters)
