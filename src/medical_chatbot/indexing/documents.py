"""PDF pages to numbered chunks."""

import logging
import os
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)


def load_pages(data_dir: Path, home: Path) -> list[Document]:
    """Loads one document per PDF page."""
    pages = []
    for pdf_file in data_dir.glob("*.pdf"):
        # Relative source keeps chunk IDs stable and server paths out of responses
        source = os.path.relpath(pdf_file, home)
        loaded = PyPDFLoader(str(pdf_file)).load()
        pages += [
            page.model_copy(
                update={"metadata": {**page.metadata, "source": source}})
            for page in loaded
        ]
        logger.info("Loaded %d pages", len(loaded))
    return pages


def split_pages(pages: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(pages)
    logger.info("Split into %d chunks", len(chunks))
    return chunks


def add_page_numbers(chunks: list[Document]) -> list[Document]:
    """Adds the 1-indexed page number that citations use."""
    return [
        chunk.model_copy(
            update={
                "metadata": {
                    **chunk.metadata,
                    "page_number": chunk.metadata.get("page", 0) + 1,
                }
            }
        )
        for chunk in chunks
    ]
