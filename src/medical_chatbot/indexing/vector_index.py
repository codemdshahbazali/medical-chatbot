"""Chroma vector index."""

import hashlib
import logging
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

COLLECTION_NAME = "medical_knowledge"

logger = logging.getLogger(__name__)


def chunk_ids(chunks: list[Document]) -> list[str]:
    return [
        hashlib.sha256(
            f"{doc.metadata.get('source', '')}|"
            f"{doc.metadata.get('page', '')}|"
            f"{index}|{doc.page_content}".encode()
        ).hexdigest()
        for index, doc in enumerate(chunks)
    ]


def open_vector_store(directory: Path, embeddings: Embeddings) -> Chroma:
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(directory),
    )


def index_vectors(
    chunks: list[Document], directory: Path, embeddings: Embeddings
) -> None:
    Chroma.from_documents(
        collection_name=COLLECTION_NAME,
        documents=chunks,
        embedding=embeddings,
        ids=chunk_ids(chunks),
        persist_directory=str(directory),
    )
    logger.info("Vector index updated")
