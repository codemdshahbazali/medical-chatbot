from fastapi import APIRouter, Request

from medical_chatbot import models
from medical_chatbot.api.dependencies import reload_services
from medical_chatbot.indexing.pipeline import ingest_documents

router = APIRouter()


@router.post("/api/ingest")
def ingest_data(request: Request):
    settings = request.app.state.load_settings()
    count = ingest_documents(settings, models.create_embeddings(settings))
    reload_services(request.app, settings)

    return {
        "number_of_chunks": count,
        "message": f"{count} chunks ingested successfully."
    }
