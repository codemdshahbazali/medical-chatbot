from langchain_chroma import Chroma
from langchain_classic.retrievers import EnsembleRetriever
from langchain_core.vectorstores import VectorStoreRetriever
from pathlib import Path
from agent.ingestion import get_embeddings
import pickle

BM25_PATH = "./bm25_medical_index.pkl"
COLLECTION_NAME = "medical_knowledge"


def open_vector_store() -> Chroma:
    embeddings = get_embeddings(
        'qwen3-embedding-8b', 'https://api.siemens.com/llm/v1')

    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(
            Path(__file__).resolve().parent.parent / "DB" / "vectordb"
        )
    )

    return vectorstore


def get_vector_retriever(vectorstore: Chroma, k: int = 10) -> VectorStoreRetriever:
    return vectorstore.as_retriever(search_kwargs={"k": k})


def get_hybrid_retriever(
    vectorstore: Chroma,
    bm25_weight: float = 0.4,
    vector_weight: float = 0.6
) -> EnsembleRetriever:
    vec_retriever = get_vector_retriever(vectorstore)

    # Unpickling can execute code: only load an index built by create_bm25_index
    with open(BM25_PATH, "rb") as f:
        bm25_retriever = pickle.load(f)

    return EnsembleRetriever(
        retrievers=[bm25_retriever, vec_retriever],
        weights=[bm25_weight, vector_weight]
    )


if __name__ == "__main__":
    vector_store = open_vector_store()
    results = vector_store.similarity_search(
        query="Tell me about Cancer",
        k=10
    )
    print(results)
