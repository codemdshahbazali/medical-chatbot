import logging
from collections.abc import Iterable

from fastapi import FastAPI, HTTPException, Request
from fastapi.sse import EventSourceResponse, ServerSentEvent
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from agent import ingestion
from agent.answer_generation import get_answer_generator
from agent.config import PROJECT_ROOT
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
app.mount("/static", StaticFiles(directory=PROJECT_ROOT / "static"), name="static")
templates = Jinja2Templates(directory=PROJECT_ROOT / "templates")

# Framing is blocked so another site cannot trick a user into clicking Re-ingest
CHAT_CSP = (
    "default-src 'self'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
)


@app.get("/")
def home():
    return {
        "message": "Welcome to RAG based Medical Chatbot"
    }


@app.get("/chat", include_in_schema=False)
def chat(request: Request):
    return templates.TemplateResponse(
        request, "chat.html", headers={"Content-Security-Policy": CHAT_CSP}
    )


# Liveness only: checks neither the indexes nor the paid model endpoint
@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/ingest")
def ingest_data():
    all_documents = ingestion.load_data(ingestion.DATA_DIR)
    chunks = ingestion.split_document(all_documents)
    chunks = ingestion.add_page_numbers(chunks)
    ingestion.create_vectorstroe(chunks)
    ingestion.save_chunks(chunks, ingestion.CHUNKS_PATH)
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


@app.post("/api/ask/stream", response_class=EventSourceResponse)
def ask_stream(request: QuestionRequest) -> Iterable[ServerSentEvent]:
    yield ServerSentEvent(event="status", data="searching")
    try:
        for item in get_answer_generator().stream_answer(request.question):
            if isinstance(item, AnswerResponse):
                yield ServerSentEvent(event="done", data=item)
            elif isinstance(item, str):
                yield ServerSentEvent(event="token", data=item)
            else:
                yield ServerSentEvent(event="passages", data=item)
    except Exception as error:
        # The 200 status is already sent, so failures are reported as an event
        logger.error("Answering failed (%s)", type(error).__name__)
        yield ServerSentEvent(
            event="error",
            data={"detail": "The answer service is currently unavailable."},
        )
