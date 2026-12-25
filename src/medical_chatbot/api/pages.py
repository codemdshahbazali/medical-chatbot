import logging

from fastapi import APIRouter, HTTPException, Request
from fastapi.templating import Jinja2Templates

from medical_chatbot.api.dependencies import ServiceProvider
from medical_chatbot.config import WEB_DIR

logger = logging.getLogger(__name__)

router = APIRouter()
templates = Jinja2Templates(directory=WEB_DIR / "templates")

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


# Loads settings and both indexes, but never calls the paid model endpoint
@router.get("/ready", responses={503: {"description": "Not ready to answer"}})
def ready(services: ServiceProvider) -> dict[str, str]:
    try:
        is_ready = services().has_vectors()
    except Exception as error:
        logger.warning("Not ready (%s)", type(error).__name__)
        is_ready = False
    if not is_ready:
        raise HTTPException(
            status_code=503, detail="The indexes or settings are not ready."
        )
    return {"status": "ready"}
