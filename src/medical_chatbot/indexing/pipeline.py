"""Builds both indexes from the PDFs."""

import logging

from langchain_core.embeddings import Embeddings

from medical_chatbot.config import Settings
from medical_chatbot.indexing.documents import add_page_numbers, load_pages, split_pages
from medical_chatbot.indexing.keyword_index import save_chunks
from medical_chatbot.indexing.vector_index import index_vectors

logger = logging.getLogger(__name__)


def ingest_documents(settings: Settings, embeddings: Embeddings) -> int:
    """Builds both indexes and returns the number of chunks."""
    chunks = add_page_numbers(
        split_pages(load_pages(settings.data_dir, settings.app_home))
    )
    index_vectors(chunks, settings.vector_dir, embeddings)
    save_chunks(chunks, settings.chunks_file)
    logger.info("Ingestion complete")
    return len(chunks)
