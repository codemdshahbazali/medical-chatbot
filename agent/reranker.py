from collections.abc import Sequence
from pathlib import Path

from flashrank import Ranker
from langchain_community.document_compressors.flashrank_rerank import FlashrankRerank
from langchain_core.documents import Document


class CrossEncoderReranker:
    """Orders documents by cross-encoder relevance to a question."""

    def __init__(self, model_name: str, cache_dir: Path):
        # Loading the model is slow (and downloads it on first use): create once and reuse
        cache_dir.mkdir(parents=True, exist_ok=True)
        client = Ranker(model_name=model_name, cache_dir=str(cache_dir))
        self._model_name = model_name
        self._client = client

    def rerank(
        self, question: str, documents: Sequence[Document], top_n: int
    ) -> list[Document]:
        if not documents:
            return []

        compressor = FlashrankRerank(
            client=self._client, model=self._model_name, top_n=top_n
        )
        reranked = list(compressor.compress_documents(documents, question))

        # FlashRank returns NumPy floats, which FastAPI cannot serialise to JSON
        for doc in reranked:
            doc.metadata["relevance_score"] = float(doc.metadata["relevance_score"])

        return reranked
