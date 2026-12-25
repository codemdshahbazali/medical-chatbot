from pathlib import Path

from langchain_chroma import Chroma
from langchain_classic.retrievers import EnsembleRetriever
from langchain_core.embeddings import Embeddings

from agent.ingestion import COLLECTION_NAME, build_bm25_retriever, load_chunks


def open_vector_store(directory: Path, embeddings: Embeddings) -> Chroma:
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(directory),
    )


def get_hybrid_retriever(
    vector_store: Chroma,
    chunks_file: Path,
    bm25_weight: float = 0.4,
    vector_weight: float = 0.6,
) -> EnsembleRetriever:
    return EnsembleRetriever(
        retrievers=[
            build_bm25_retriever(load_chunks(chunks_file)),
            vector_store.as_retriever(search_kwargs={"k": 10}),
        ],
        weights=[bm25_weight, vector_weight],
    )
