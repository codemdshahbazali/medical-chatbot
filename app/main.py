from fastapi import FastAPI, Query

from agent import ingestion
from agent.context_retrieval import get_context_retriever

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
    get_context_retriever.cache_clear()  # reload the new index on the next query
    print("✅ Ingestion complete! Ready for querying.")

    return {
        "number_of_chunks": len(chunks),
        "message": f"{len(chunks)} chunks injested successfully."
    }


@app.get("/api/retrieve")
def retrieve_chunks(
    query: str = Query(min_length=1, max_length=1000),
    top_k: int | None = Query(default=None, ge=1, le=20),
):
    return get_context_retriever().retrieve(query, top_n=top_k)
