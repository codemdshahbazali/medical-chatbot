"""Ingestion pipeline: PDFs in data/ -> vectors in faiss_index/.

Run directly with `python store_index.py`, or through POST /store-index.
"""
import logging
import time
from pathlib import Path

from langchain_community.vectorstores import FAISS

from src.config import DATA_DIR, VECTOR_STORE_DIR
from src.helper import (
    download_hugging_face_embeddings,
    filter_to_minimal_docs,
    load_pdf_file,
    text_split,
)

logger = logging.getLogger(__name__)


def store_embeddings(
    data_directory: str | Path = DATA_DIR,
    vector_store_directory: str | Path = VECTOR_STORE_DIR,
) -> int:
    """Run the whole pipeline and return the number of chunks stored.

    The index is rebuilt from scratch every time, so running it twice does not
    create duplicate chunks.
    """
    started = time.perf_counter()

    data_path = Path(data_directory)
    if not data_path.is_dir():
        raise ValueError(f"Data directory does not exist: {data_path.name}")

    pages = load_pdf_file(data_path)
    if not pages:
        raise ValueError(f"No PDF files found in: {data_path.name}")
    logger.info("Extracted %d pages", len(pages))

    chunks = text_split(filter_to_minimal_docs(pages))
    if not chunks:
        raise ValueError("No text found in the PDF files (are they scanned images?)")
    logger.info("Created %d chunks, embedding them now", len(chunks))

    # from_documents embeds every chunk, then adds the vectors to the index
    vector_store = FAISS.from_documents(
        documents=chunks,
        embedding=download_hugging_face_embeddings(),
    )
    # Writes index.faiss (the vectors) and index.pkl (the text + metadata)
    vector_store.save_local(str(vector_store_directory))
    logger.info("Saved index in %.1fs", time.perf_counter() - started)

    return len(chunks)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    chunk_count = store_embeddings()
    print(f"Stored {chunk_count} chunks in '{VECTOR_STORE_DIR.name}'.")
