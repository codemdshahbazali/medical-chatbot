"""Query transformation -> hybrid search -> deduplication -> re-ranking."""

import logging
import os
from collections.abc import Callable, Iterable
from functools import lru_cache, partial

import httpx
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda

from agent.config import PROJECT_ROOT, RetrievalSettings
from agent.query_transformation import (
    build_query_chain,
    create_query_model,
    transform_query,
)
from agent.reranker import rerank_documents
from agent.retrieval import get_hybrid_retriever, open_vector_store
from pydantic_models.initial_pydantic_models import MedicalQueryPlan

# Questions and document text are deliberately never logged (they may be sensitive)
logger = logging.getLogger(__name__)

Transform = Callable[[str], MedicalQueryPlan]
Search = Callable[[str], list[Document]]
Rerank = Callable[[str, list[Document], int], list[Document]]


def expand_query(question: str, *, transform: Transform) -> list[str]:
    try:
        plan = transform(question)
    except Exception as error:
        logger.warning(
            "Query transformation failed (%s); using the original question",
            type(error).__name__,
        )
        return [question]

    queries = [question, *plan.clinical_variations, plan.step_back_query]
    # Drop blanks and repeats while keeping the order
    return list(dict.fromkeys(q for q in queries if q.strip()))


def deduplicate(batches: Iterable[list[Document]]) -> list[Document]:
    """Keeps the first document for each text, in search order."""
    unique: dict[str, Document] = {}
    for batch in batches:
        for doc in batch:
            unique.setdefault(doc.page_content, doc)
    return list(unique.values())


def retrieve_context(
    question: str,
    top_n: int | None = None,
    *,
    transform: Transform,
    search: Search,
    rerank: Rerank,
    default_top_n: int = 6,
    max_concurrency: int = 5,
) -> list[Document]:
    limit = top_n or default_top_n
    queries = expand_query(question, transform=transform)
    batches = RunnableLambda(search).batch(
        queries, config={"max_concurrency": max_concurrency}
    )
    candidates = deduplicate(batches)

    # Rank against the original question, because the extra queries can drift from it
    try:
        return rerank(question, candidates, limit)
    except Exception as error:
        logger.warning(
            "Re-ranking failed (%s); returning search order", type(error).__name__
        )
        return candidates[:limit]


@lru_cache(maxsize=1)
def get_retrieve() -> Callable[..., list[Document]]:
    """Build once per process. Call cache_clear() after re-ingesting documents."""
    load_dotenv(PROJECT_ROOT / ".env")
    settings = RetrievalSettings()
    client = httpx.Client(
        base_url=settings.reranker_base_url,
        headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"},
        timeout=settings.reranker_timeout,
    )
    return partial(
        retrieve_context,
        transform=partial(
            transform_query, chain=build_query_chain(create_query_model())
        ),
        search=get_hybrid_retriever(open_vector_store()).invoke,
        rerank=partial(
            rerank_documents, client=client, model_name=settings.reranker_model
        ),
        default_top_n=settings.reranker_top_n,
        max_concurrency=settings.max_query_concurrency,
    )
