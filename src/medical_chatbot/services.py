"""Wires settings, models and indexes into the functions the app calls."""

from collections.abc import Callable, Iterator
from functools import partial

import httpx
from langchain_core.documents import Document
from pydantic import BaseModel, ConfigDict

from medical_chatbot import models
from medical_chatbot.answering.pipeline import (
    answer_question,
    build_answer_chain,
    stream_answer,
)
from medical_chatbot.answering.schemas import AnswerResponse, Passage
from medical_chatbot.config import Settings
from medical_chatbot.indexing.keyword_index import load_chunks
from medical_chatbot.indexing.vector_index import has_vectors, open_vector_store
from medical_chatbot.retrieval.hybrid_search import get_hybrid_retriever
from medical_chatbot.retrieval.pipeline import retrieve_context
from medical_chatbot.retrieval.query_transformation import (
    build_query_chain,
    transform_query,
)
from medical_chatbot.retrieval.reranker import rerank_documents


class Services(BaseModel):
    model_config = ConfigDict(frozen=True)

    retrieve: Callable[..., list[Document]]
    answer: Callable[[str], AnswerResponse]
    stream_answer: Callable[[str],
                            Iterator[list[Passage] | str | AnswerResponse]]
    has_vectors: Callable[[], bool]


def build_services(settings: Settings, http_client: httpx.Client) -> Services:
    retrieval = settings.retrieval
    # First, so a missing index fails before Chroma creates an empty one
    chunks = load_chunks(settings.chunks_file)
    vector_store = open_vector_store(
        settings.vector_dir, models.create_embeddings(settings)
    )
    retrieve = partial(
        retrieve_context,
        transform=partial(
            transform_query,
            chain=build_query_chain(models.create_query_model(settings)),
        ),
        search=get_hybrid_retriever(vector_store, chunks).invoke,
        rerank=partial(
            rerank_documents,
            client=http_client,
            base_url=retrieval.reranker_base_url,
            api_key=settings.openai_api_key,
            model_name=retrieval.reranker_model,
            timeout=retrieval.reranker_timeout,
        ),
        default_top_n=retrieval.reranker_top_n,
        max_concurrency=retrieval.max_query_concurrency,
    )
    chain = build_answer_chain(models.create_answer_model(settings))
    return Services(
        retrieve=retrieve,
        answer=partial(answer_question, retrieve=retrieve, chain=chain),
        stream_answer=partial(stream_answer, retrieve=retrieve, chain=chain),
        has_vectors=partial(has_vectors, vector_store),
    )
