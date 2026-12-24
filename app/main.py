import logging

from fastapi import FastAPI, HTTPException

from agent import ingestion
from agent.answer_generation import get_answer_generator
from agent.context_retrieval import get_context_retriever
from pydantic_models.initial_pydantic_models import (
    AnswerResponse,
    QuestionRequest,
    RetrieveRequest,
)

# INFO for this project's loggers only, so libraries stay quiet
logging.basicConfig(format="%(levelname)s:%(name)s: %(message)s")
for package in ("agent", "app"):
    logging.getLogger(package).setLevel(logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI()


@app.get("/")
def home():
    return {
        "message": "Welcome to RAG based Medical Chatbot"
    }


# Liveness only: checks neither the indexes nor the paid model endpoint
@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/api/ingest")
def ingest_data():
    all_documents = ingestion.load_data(ingestion.DATA_DIR)
    chunks = ingestion.split_document(all_documents)
    chunks = ingestion.add_page_numbers(chunks)
    ingestion.create_vectorstroe(chunks)
    ingestion.create_bm25_index(chunks)
    # Reload the new index on the next request
    get_context_retriever.cache_clear()
    get_answer_generator.cache_clear()
    logger.info("Ingestion complete")

    return {
        "number_of_chunks": len(chunks),
        "message": f"{len(chunks)} chunks ingested successfully."
    }


# POST keeps medical questions out of URLs and access logs
@app.post("/api/retrieve")
def retrieve_chunks(request: RetrieveRequest):
    try:
        return get_context_retriever().retrieve(request.query, top_n=request.top_n)
    except Exception as error:
        logger.error("Retrieval failed (%s)", type(error).__name__)
        raise HTTPException(
            status_code=503, detail="The retrieval service is currently unavailable."
        ) from error


@app.post("/api/ask")
def ask(request: QuestionRequest) -> AnswerResponse:
    try:
        return get_answer_generator().answer(request.question)
    except Exception as error:
        logger.error("Answering failed (%s)", type(error).__name__)
        raise HTTPException(
            status_code=503, detail="The answer service is currently unavailable."
        ) from error
