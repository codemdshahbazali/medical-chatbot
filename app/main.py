from fastapi import FastAPI
from agent import ingestion, retrieval

app = FastAPI()


@app.get("/")
def home():
    return {
        "message": "Welcome to RAG based Medical Chatbot"
    }


@app.get("/api/injest")
def inject_data():
    all_documents = ingestion.load_data("data")
    chunks = ingestion.split_document(all_documents)
    chunks = ingestion.add_page_numbers(chunks)
    ingestion.create_vectorstroe(chunks)
    ingestion.create_bm25_index(chunks)
    print("✅ Ingestion complete! Ready for querying.")

    return {
        "number_of_chunks": len(chunks),
        "message": f"{len(chunks)} chunks injested successfully."
    }


@app.get("/api/retrieve")
def retrieve_chunks(query: str, top_k: int):
    vector_store = retrieval.open_vector_store()
    results = vector_store.similarity_search(
        query=query,
        k=top_k
    )

    return results
