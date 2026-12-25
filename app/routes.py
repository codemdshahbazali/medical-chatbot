import logging
from collections.abc import Iterable

from fastapi import APIRouter, HTTPException, Request
from fastapi.sse import EventSourceResponse, ServerSentEvent
from fastapi.templating import Jinja2Templates

from agent import models
from agent.config import PROJECT_ROOT
from agent.ingestion import ingest_documents
from app.dependencies import ServiceProvider, reload_services
from pydantic_models.initial_pydantic_models import (
    AnswerResponse,
    QuestionRequest,
    RetrieveRequest,
)

logger = logging.getLogger(__name__)

router = APIRouter()
templates = Jinja2Templates(directory=PROJECT_ROOT / "templates")

# Framing is blocked so another site cannot trick a user into clicking Re-ingest
CHAT_CSP = (
    "default-src 'self'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
)


@router.get("/")
def home():
    return {
        "message": "Welcome to RAG based Medical Chatbot"
    }


@router.get("/chat", include_in_schema=False)
def chat(request: Request):
    return templates.TemplateResponse(
        request, "chat.html", headers={"Content-Security-Policy": CHAT_CSP}
    )


# Liveness only: checks neither the indexes nor the paid model endpoint
@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@router.post("/api/ingest")
def ingest_data(request: Request):
    settings = request.app.state.load_settings()
    count = ingest_documents(settings, models.create_embeddings(settings))
    reload_services(request.app, settings)

    return {
        "number_of_chunks": count,
        "message": f"{count} chunks ingested successfully."
    }


# POST keeps medical questions out of URLs and access logs
@router.post("/api/retrieve")
def retrieve_chunks(request: RetrieveRequest, services: ServiceProvider):
    try:
        return services().retrieve(request.query, top_n=request.top_n)
    except Exception as error:
        logger.error("Retrieval failed (%s)", type(error).__name__)
        raise HTTPException(
            status_code=503, detail="The retrieval service is currently unavailable."
        ) from error


@router.post("/api/ask")
def ask(request: QuestionRequest, services: ServiceProvider) -> AnswerResponse:
    try:
        return services().answer(request.question)
    except Exception as error:
        logger.error("Answering failed (%s)", type(error).__name__)
        raise HTTPException(
            status_code=503, detail="The answer service is currently unavailable."
        ) from error


@router.post("/api/ask/stream", response_class=EventSourceResponse)
def ask_stream(
    request: QuestionRequest, services: ServiceProvider
) -> Iterable[ServerSentEvent]:
    yield ServerSentEvent(event="status", data="searching")
    try:
        for item in services().stream_answer(request.question):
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
