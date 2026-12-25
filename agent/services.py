"""Wires settings, models and indexes into the functions the app calls."""

from collections.abc import Callable, Iterator
from functools import partial

import httpx
from langchain_core.documents import Document
from pydantic import BaseModel, ConfigDict

from agent import models
from agent.answer_generation import answer_question, build_answer_chain, stream_answer
from agent.config import Settings
from agent.context_retrieval import retrieve_context
from agent.query_transformation import build_query_chain, transform_query
from agent.reranker import rerank_documents
from agent.retrieval import get_hybrid_retriever, open_vector_store
from pydantic_models.initial_pydantic_models import AnswerResponse, Passage


class Services(BaseModel):
    model_config = ConfigDict(frozen=True)

    retrieve: Callable[..., list[Document]]
    answer: Callable[[str], AnswerResponse]
    stream_answer: Callable[[str], Iterator[list[Passage] | str | AnswerResponse]]


def build_services(settings: Settings, http_client: httpx.Client) -> Services:
    retrieval = settings.retrieval
    vector_store = open_vector_store(
        settings.vector_dir, models.create_embeddings(settings)
    )
    retrieve = partial(
        retrieve_context,
        transform=partial(
            transform_query,
            chain=build_query_chain(models.create_query_model(settings)),
        ),
        search=get_hybrid_retriever(vector_store, settings.chunks_file).invoke,
        rerank=partial(
            rerank_documents,
            client=http_client,
            base_url=retrieval.reranker_base_url,
            api_key=settings.api_key,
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
    )
