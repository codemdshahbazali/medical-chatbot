"""Query transformation -> hybrid search -> deduplication -> re-ranking."""

import logging
from collections.abc import Callable, Iterable

from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda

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
