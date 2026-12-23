import logging

from fastapi import FastAPI, HTTPException, Query

from agent import ingestion
from agent.answer_generation import get_answer_generator
from agent.context_retrieval import get_context_retriever
from pydantic_models.initial_pydantic_models import AnswerResponse, QuestionRequest

logger = logging.getLogger(__name__)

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
    # Reload the new index on the next request
    get_context_retriever.cache_clear()
    get_answer_generator.cache_clear()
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


# POST keeps medical questions out of URLs and access logs
@app.post("/api/ask")
def ask(request: QuestionRequest) -> AnswerResponse:
    try:
        return get_answer_generator().answer(request.question)
    except Exception as error:
        logger.error("Answering failed (%s)", type(error).__name__)
        raise HTTPException(
            status_code=503, detail="The answer service is currently unavailable."
        ) from error
