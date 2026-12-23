"""Query transformation -> hybrid search -> deduplication -> re-ranking."""

import logging
import os
from collections.abc import Callable
from functools import lru_cache
from typing import Protocol

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from agent.config import PROJECT_ROOT, RetrievalSettings
from agent.query_transformation import transform_query
from agent.reranker import CrossEncoderReranker
from agent.retrieval import get_hybrid_retriever, open_vector_store
from pydantic_models.initial_pydantic_models import MedicalQueryPlan

# Questions and document text are deliberately never logged (they may be sensitive)
logger = logging.getLogger(__name__)


class Reranker(Protocol):
    def rerank(
        self, question: str, documents: list[Document], top_n: int
    ) -> list[Document]: ...


class ContextRetriever:
    """Dependencies are passed in, so each stage can be replaced or faked in tests."""

    def __init__(
        self,
        transform: Callable[[str], MedicalQueryPlan],
        retriever: BaseRetriever,
        reranker: Reranker,
        top_n: int = 6,
        max_concurrency: int = 5,
    ):
        self._transform = transform
        self._retriever = retriever
        self._reranker = reranker
        self._top_n = top_n
        self._max_concurrency = max_concurrency

    def retrieve(self, question: str, top_n: int | None = None) -> list[Document]:
        top_n = top_n or self._top_n

        # A. Transform the query
        queries = self._expand_query(question)

        # B. Run hybrid search across all queries in parallel
        batch_results = self._retriever.batch(
            queries, config={"max_concurrency": self._max_concurrency}
        )

        # C. Deduplicate candidate chunks
        unique_docs: dict[str, Document] = {}
        for doc_list in batch_results:
            for doc in doc_list:
                unique_docs.setdefault(doc.page_content, doc)
        candidates = list(unique_docs.values())

        # D. Re-rank strictly against the ORIGINAL user question
        try:
            return self._reranker.rerank(question, candidates, top_n)
        except Exception as error:
            logger.warning(
                "Re-ranking failed (%s); returning search order", type(error).__name__
            )
            return candidates[:top_n]

    def _expand_query(self, question: str) -> list[str]:
        try:
            plan = self._transform(question)
        except Exception as error:
            logger.warning(
                "Query transformation failed (%s); using the original question",
                type(error).__name__,
            )
            return [question]

        queries = [question, *plan.clinical_variations, plan.step_back_query]
        # Drop blanks and repeats while keeping the order
        return list(dict.fromkeys(q for q in queries if q.strip()))


@lru_cache(maxsize=1)
def get_context_retriever() -> ContextRetriever:
    """Build once per process. Call cache_clear() after re-ingesting documents."""
    load_dotenv(PROJECT_ROOT / ".env")
    settings = RetrievalSettings()
    return ContextRetriever(
        transform=transform_query,
        retriever=get_hybrid_retriever(open_vector_store()),
        reranker=CrossEncoderReranker(
            model_name=settings.reranker_model,
            base_url=settings.reranker_base_url,
            api_key=os.environ["OPENAI_API_KEY"],
            timeout=settings.reranker_timeout,
        ),
        top_n=settings.reranker_top_n,
        max_concurrency=settings.max_query_concurrency,
    )
