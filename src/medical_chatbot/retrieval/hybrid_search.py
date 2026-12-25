from pathlib import Path

from langchain_chroma import Chroma
from langchain_classic.retrievers import EnsembleRetriever

from medical_chatbot.indexing.keyword_index import build_bm25_retriever, load_chunks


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
