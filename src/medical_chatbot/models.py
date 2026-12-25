"""Clients for the hosted models."""

from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from medical_chatbot.config import Settings


def create_embeddings(settings: Settings) -> OpenAIEmbeddings:
    return OpenAIEmbeddings(
        model=settings.retrieval.embedding_model,
        openai_api_base=settings.retrieval.embedding_base_url,
        openai_api_key=settings.openai_api_key,
    )


def create_query_model(settings: Settings) -> ChatOpenAI:
    return ChatOpenAI(
        model=settings.retrieval.query_model,
        base_url=settings.retrieval.query_base_url,
        api_key=settings.openai_api_key,
        temperature=0,
        timeout=settings.retrieval.query_timeout,
    )


def create_answer_model(settings: Settings) -> ChatOpenAI:
    return ChatOpenAI(
        model=settings.generation.model,
        base_url=settings.generation.base_url,
        api_key=settings.openai_api_key,
        temperature=0,
        timeout=settings.generation.timeout,
        max_retries=settings.generation.max_retries,
    )
