import logging

from fastapi import APIRouter, HTTPException, Request

from medical_chatbot import models
from medical_chatbot.api.dependencies import reload_services
from medical_chatbot.indexing.pipeline import ingest_documents

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post(
    "/api/ingest",
    responses={409: {"description": "Another ingestion is already running"}},
)
def ingest_data(request: Request):
    lock = request.app.state.ingest_lock
    if not lock.acquire(blocking=False):
        raise HTTPException(
            status_code=409, detail="Ingestion is already running.")
    try:
        settings = request.app.state.load_settings()
        count = ingest_documents(settings, models.create_embeddings(settings))
        if count:
            reload_services(request.app, settings)
    except Exception as error:
        logger.error("Ingestion failed (%s)", type(error).__name__)
        raise HTTPException(
            status_code=500, detail="Ingestion failed. Check the server logs."
        ) from error
    finally:
        lock.release()

    if not count:
        raise HTTPException(
            status_code=500,
            detail="No text was found in the PDFs. The existing indexes were kept.",
        )

    return {
        "number_of_chunks": count,
        "message": f"{count} chunks ingested successfully."
    }
