"""BM25 keyword index, rebuilt in memory from chunks stored as JSON lines."""

import logging
import os
import re
from pathlib import Path
from typing import Any

from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from pydantic import BaseModel

logger = logging.getLogger(__name__)


class StoredChunk(BaseModel):
    page_content: str
    metadata: dict[str, Any]


def medical_tokenizer(text: str) -> list[str]:
    """Preserves exact drug dosages (e.g., 500mg) and hyphenated medical terms."""
    return re.findall(r'\b\w+(?:-\w+)*\b', text.lower())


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
