from langchain_chroma import Chroma
from pathlib import Path
from ingestion import get_embeddings


def open_vector_store() -> Chroma:
    embeddings = get_embeddings(
        'qwen3-embedding-8b', 'https://api.siemens.com/llm/v1')

    vectorstore = Chroma(
        collection_name="my_collection",
        embedding_function=embeddings,
        persist_directory=str(
            Path(__file__).resolve().parent.parent / "DB" / "vectordb"
        )
    )

    return vectorstore


if __name__ == "__main__":
    # all_documents = load_data("data")
    # chunks = split_document(all_documents)
    # vector_store = create_vectorstroe(chunks)
    vector_store = open_vector_store()
    results = vector_store.similarity_search(
        query="Tell me about Cancer",
        k=10
    )
    print(results)
