import hashlib
import logging
import os
import re
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from agent.config import PROJECT_ROOT
from pydantic_models.initial_pydantic_models import StoredChunk

DATA_DIR = str(PROJECT_ROOT / "data")
CHUNKS_PATH = PROJECT_ROOT / "DB" / "chunks.jsonl"
COLLECTION_NAME = "medical_knowledge"

logger = logging.getLogger(__name__)


def medical_tokenizer(text: str):
    """Preserves exact drug dosages (e.g., 500mg) and hyphenated medical terms."""
    return re.findall(r'\b\w+(?:-\w+)*\b', text.lower())

# laod data as documents


def load_data(dir_path: str) -> list[Document]:
    all_documents = []
    if Path(dir_path).exists():
        pdf_files = list(Path(dir_path).glob("*.pdf"))
        for pdf_file in pdf_files:
            loader = PyPDFLoader(str(pdf_file))
            docs = loader.load()
            # Relative source keeps chunk IDs stable and server paths out of responses
            for doc in docs:
                doc.metadata["source"] = os.path.relpath(
                    pdf_file, PROJECT_ROOT)
            all_documents.extend(docs)
            logger.info("Loaded %d pages", len(docs))

    else:
        logger.warning("No files found at %s", dir_path)

    return all_documents


def split_document(documents: list[Document]) -> list[Document]:
    chunks = []
    if documents:
        # it is suggested to use 1000 as chunk size and 200 as overlap as this is for medical related chatbot
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""]
        )

        chunks = splitter.split_documents(documents)

        logger.info("Split into %d chunks", len(chunks))
    else:
        logger.warning("No document to chunk")

    return chunks


def get_embeddings(model_name: str, base_url: str) -> OpenAIEmbeddings:
    load_dotenv()
    return OpenAIEmbeddings(
        model=model_name,
        base_url=base_url
    )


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


def create_vector_store(chunks: list[Document]) -> None:
    embeddings = get_embeddings(
        'qwen3-embedding-8b', 'https://api.siemens.com/llm/v1')

    Chroma.from_documents(
        collection_name=COLLECTION_NAME,
        documents=chunks,
        embedding=embeddings,
        ids=chunk_ids(chunks),
        persist_directory=str(
            Path(__file__).resolve().parent.parent / "DB" / "vectordb")
    )

    logger.info("ChromaDB vector store created")


if __name__ == "__main__":
    logging.basicConfig(format="%(message)s")
    logger.setLevel(logging.INFO)
    all_documents = load_data(DATA_DIR)
    chunks = split_document(all_documents)
    chunks = add_page_numbers(chunks)
    create_vector_store(chunks)
    save_chunks(chunks, CHUNKS_PATH)
    logger.info("Ingestion complete")
