"""Building blocks of RAG ingestion: load -> clean -> split -> embed."""
import re
from functools import lru_cache
from pathlib import Path
from typing import List

from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import CHUNK_OVERLAP, CHUNK_SIZE, EMBEDDING_MODEL


# Step 1: EXTRACT
def load_pdf_file(data) -> List[Document]:
    """Read every PDF in a folder. PyPDFLoader returns one Document per page."""
    loader = DirectoryLoader(str(data), glob="*.pdf", loader_cls=PyPDFLoader)
    return loader.load()


# Step 2: CLEAN
# Lines repeated on every page of this book. They hold no medical content, but
# they contain topic words ("Acne ... Page 26"), so they used to win searches.
# The line break goes too: a leftover blank line looks like a paragraph break to
# the splitter and would create tiny chunks.
PAGE_FOOTERS = re.compile(
    r"^(?:GALE ENCYCLOPEDIA OF MEDICINE|GEM - \d+ to \d+).*\n?", re.MULTILINE
)


def clean_text(text: str) -> str:
    """Remove page footers and repair words broken by PDF extraction."""
    text = PAGE_FOOTERS.sub("", text)
    # Words split across two printed lines: "danger-\nous" -> "dangerous"
    text = re.sub(r"(?<=[a-z])-\n(?=[a-z])", "", text)
    return text.strip()


def filter_to_minimal_docs(docs: List[Document]) -> List[Document]:
    """Clean each page, drop empty ones, and keep only source + page metadata.

    The page number is what lets the chatbot cite its answers later.
    """
    minimal_docs: List[Document] = []
    for doc in docs:
        text = clean_text(doc.page_content)
        if not text:
            continue  # cover/blank pages have nothing to embed
        minimal_docs.append(
            Document(
                page_content=text,
                metadata={
                    "source": Path(doc.metadata["source"]).name,
                    # pypdf counts from 0; PDF viewers count from 1
                    "page": doc.metadata["page"] + 1,
                },
            )
        )
    return minimal_docs


# Step 3: SPLIT (chunking)
def text_split(extracted_data: List[Document]) -> List[Document]:
    """Cut pages into overlapping chunks; metadata is copied to every chunk.

    "Recursive" means it tries to cut at paragraphs first, then lines, then
    words, and only cuts inside a word as a last resort.
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    return text_splitter.split_documents(extracted_data)


# Step 4: EMBED
@lru_cache(maxsize=1)
def download_hugging_face_embeddings() -> HuggingFaceEmbeddings:
    """Load the embedding model once and reuse it (loading takes seconds).

    Normalizing gives every vector length 1, so FAISS's default L2 distance
    ranks results in the same order as cosine similarity.
    """
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        encode_kwargs={"normalize_embeddings": True},
    )
