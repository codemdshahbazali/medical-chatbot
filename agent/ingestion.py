import hashlib
import logging
import os
import re
from pathlib import Path

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from agent.config import Settings
from pydantic_models.initial_pydantic_models import StoredChunk

COLLECTION_NAME = "medical_knowledge"

logger = logging.getLogger(__name__)


def medical_tokenizer(text: str) -> list[str]:
    """Preserves exact drug dosages (e.g., 500mg) and hyphenated medical terms."""
    return re.findall(r'\b\w+(?:-\w+)*\b', text.lower())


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


def save_chunks(chunks: list[Document], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as file:
        for chunk in chunks:
            stored = StoredChunk(
                page_content=chunk.page_content, metadata=chunk.metadata
            )
            file.write(stored.model_dump_json() + "\n")
    # Replacing is atomic, so readers never see a half-written file
    os.replace(temporary, path)
    logger.info("Saved %d chunks for keyword search", len(chunks))


def load_chunks(path: Path) -> list[Document]:
    with path.open(encoding="utf-8", newline="\n") as file:
        stored = [StoredChunk.model_validate_json(line) for line in file]
    return [
        Document(page_content=chunk.page_content, metadata=chunk.metadata)
        for chunk in stored
    ]


def build_bm25_retriever(chunks: list[Document], top_n: int = 10) -> BM25Retriever:
    return BM25Retriever.from_documents(
        chunks, k=top_n, preprocess_func=medical_tokenizer
    )


def chunk_ids(chunks: list[Document]) -> list[str]:
    return [
        hashlib.sha256(
            f"{doc.metadata.get('source', '')}|"
            f"{doc.metadata.get('page', '')}|"
            f"{index}|{doc.page_content}".encode()
        ).hexdigest()
        for index, doc in enumerate(chunks)
    ]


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


def ingest_documents(settings: Settings, embeddings: Embeddings) -> int:
    """Builds both indexes and returns the number of chunks."""
    chunks = add_page_numbers(
        split_pages(load_pages(settings.data_dir, settings.home))
    )
    index_vectors(chunks, settings.vector_dir, embeddings)
    save_chunks(chunks, settings.chunks_file)
    logger.info("Ingestion complete")
    return len(chunks)
