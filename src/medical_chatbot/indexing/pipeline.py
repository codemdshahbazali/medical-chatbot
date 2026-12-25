"""Builds both indexes from the PDFs."""

import logging

from langchain_core.embeddings import Embeddings

from medical_chatbot.config import Settings
from medical_chatbot.indexing.documents import add_page_numbers, load_pages, split_pages
from medical_chatbot.indexing.keyword_index import save_chunks
from medical_chatbot.indexing.vector_index import (
    chunk_ids,
    delete_other_vectors,
    index_vectors,
)

logger = logging.getLogger(__name__)


def ingest_documents(settings: Settings, embeddings: Embeddings) -> int:
    """Returns the number of chunks. With none, the existing indexes are kept."""
    chunks = add_page_numbers(
        split_pages(load_pages(settings.data_dir, settings.app_home))
    )
    if not chunks:
        logger.warning("No text found, so the indexes were not changed")
        return 0

    index_vectors(chunks, settings.vector_dir, embeddings)
    save_chunks(chunks, settings.chunks_file)
    # Last, so a failure in any earlier step leaves the old index searchable
    delete_other_vectors(chunk_ids(chunks), settings.vector_dir, embeddings)
    logger.info("Ingestion complete")
    return len(chunks)
