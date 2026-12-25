import logging
from collections.abc import Iterable

from fastapi import APIRouter, HTTPException
from fastapi.sse import EventSourceResponse, ServerSentEvent

from medical_chatbot.answering.schemas import AnswerResponse
from medical_chatbot.api.dependencies import ServiceProvider
from medical_chatbot.api.schemas import QuestionRequest, RetrieveRequest

logger = logging.getLogger(__name__)

router = APIRouter()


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
